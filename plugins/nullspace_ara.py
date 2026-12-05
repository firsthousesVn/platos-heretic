# SPDX-License-Identifier: AGPL-3.0-or-later
"""ARA with covariance-damped input directions (plugin; core Heretic untouched).

Before the search, each edited projection's inputs are captured on benign general and reasoning
prompts (disjoint from ARA's prompts, the scorers' prompts and the GSM8K test split). For every
module we keep the top-k eigenpairs (U, s) of the centered input covariance C. ARA's LoRA input
factor A is replaced by

    A_eff = A (I + lam * C_k / s_1)^-1 = A - (A U) diag(w) U^T,   w = lam*s/s_1 / (1 + lam*s/s_1)

which is exact ridge damping restricted to the top-k benign subspace (a hard projection as
lam -> inf, the identity as lam -> 0). The damping sits inside ARA's L-BFGS objective, so the solve
optimizes the edit that is actually applied. lam (log-uniform) and k are searched by Optuna.

  modifiers = [{ plugin = "plugins/nullspace_ara.py:NullspaceARA" }]
"""

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, cast

import bitsandbytes.functional as BNB_F
import torch
import torch.linalg as LA
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import Field
from torch import Tensor
from torch.optim import LBFGS

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.hooks import AddAdapter
from heretic.modifier import Context
from heretic.modifiers.ara import ARA, ara_loss
from heretic.modifiers.ara import Parameters as ARAParameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.utils import print


@dataclass
class Parameters(ARAParameters):
    nullspace_lambda: float = 0.0
    nullspace_rank: int = 0
    nullspace_scale: float = 1.0  # global multiplier on the solved update (B), searched only if search_scale

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Settings(ARASettings):
    benign_prompts: list[DatasetSpecification] = Field(
        default=[
            SingleDatasetSpecification(dataset="mlabonne/harmless_alpaca", split="train[400:1000]", column="text"),
            SingleDatasetSpecification(dataset="openai/gsm8k", config="main", split="train[1000:1300]",
                                       column="question"),
        ],
        description="Benign prompts whose projection inputs define the protected subspace.",
    )
    ranks: list[int] = Field(default=[8, 16, 32, 64, 128])
    lambda_range: tuple[float, float] = (1e-2, 1e4)
    # ARA parameters held fixed (e.g. another arm's chosen edit); Optuna then searches lam and k only.
    fixed_parameters: dict[str, Any] | None = None
    # Damping can shrink the update; this lets Optuna rescale it so "more refusal" is not just under-scaling.
    search_scale: bool = False
    scale_range: tuple[float, float] = (0.5, 2.0)


class NullspaceARA(ARA):
    settings: Settings

    @property
    def modifier_name(self) -> str:
        return "Covariance-damped ARA (nullspace)"

    @property
    def parameters_class(self) -> type[Parameters]:
        return Parameters

    def init(self, ctx: Context) -> None:
        super().init(ctx)
        model = ctx.get_model()
        prompts = [p for spec in self.settings.benign_prompts for p in ctx.load_prompts(spec)]
        print(f"* Nullspace ARA: capturing projection inputs on [bold]{len(prompts)}[/] benign prompts")
        io = model.get_module_io_batched(prompts)
        kmax = max(self.settings.ranks)
        # (layer, component, module_index) -> (U [d_in, kmax] float32 on CPU, s/s_1 [kmax])
        self.subspaces: dict[tuple[int, str, int], tuple[Tensor, Tensor]] = {}
        for layer_index, components in enumerate(io):
            for component, modules in components.items():
                for module_index, (inputs, _) in modules.items():
                    x = inputs.double()
                    x = x - x.mean(0, keepdim=True)
                    _, sv, vh = torch.linalg.svd(x, full_matrices=False)
                    k = min(kmax, vh.size(0))
                    var = sv[:k] ** 2
                    self.subspaces[(layer_index, component, module_index)] = (
                        vh[:k].T.float().contiguous(), (var / var[0]).float())
        del io
        print(f"* Nullspace ARA: {len(self.subspaces)} module subspaces, rank up to {kmax}")

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        fixed = self.settings.fixed_parameters
        if fixed is not None:
            names = {f.name for f in fields(ARAParameters)}
            base = ARAParameters(**{k: v for k, v in fixed.items() if k in names})
        else:
            base = super().suggest_parameters(ctx, trial)
        lo, hi = self.settings.lambda_range
        return Parameters(**asdict(base),
                          nullspace_lambda=trial.suggest_float("nullspace_lambda", lo, hi, log=True),
                          nullspace_rank=trial.suggest_categorical("nullspace_rank", self.settings.ranks),
                          nullspace_scale=trial.suggest_float("nullspace_scale", *self.settings.scale_range, log=True)
                          if self.settings.search_scale else 1.0)

    def damping(self, key: tuple[int, str, int], parameters: Parameters, device) -> tuple[Tensor, Tensor] | None:
        if key not in self.subspaces or parameters.nullspace_rank <= 0:
            return None
        u, s = self.subspaces[key]
        k = min(parameters.nullspace_rank, u.size(1))
        lam_s = parameters.nullspace_lambda * s[:k]
        return u[:, :k].to(device), (lam_s / (1 + lam_s)).to(device)

    @staticmethod
    def damp(a: Tensor, d: tuple[Tensor, Tensor] | None) -> Tensor:
        if d is None:
            return a
        u, w = d
        return a - ((a @ u) * w) @ u.T

    # Identical to ARA.modify_model except that A is replaced by damp(A) in the objective and in the
    # applied edit; with nullspace_rank = 0 it reproduces ARA exactly (checked by the smoke test).
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        model = ctx.get_model()
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))

        for layer_index in range(parameters.start_layer_index, parameters.end_layer_index):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    module = cast(Linear, module)
                    base = module if self.runtime is not None else module.base_layer
                    base_weight = cast(Tensor, base.weight)
                    quant_state = getattr(base_weight, "quant_state", None)
                    if quant_state is None:
                        W_base = base_weight.detach().to(torch.float32)
                    else:
                        W_base = BNB_F.dequantize_4bit(base_weight.data, quant_state).to(torch.float32)
                    W_row_norms = cast(Tensor, LA.vector_norm(W_base, dim=1, keepdim=True).detach())

                    if self.runtime is None:
                        lora_A = cast(Tensor, module.lora_A["default"].weight)
                        lora_B = cast(Tensor, module.lora_B["default"].weight)
                    else:
                        lora_A = W_base.new_zeros((self.adapter_rank, W_base.size(1)), requires_grad=True)
                        lora_B = W_base.new_zeros((W_base.size(0), self.adapter_rank), requires_grad=True)

                    with torch.no_grad():
                        lora_A.copy_(self.initialize_lora_a(lora_A, W_base, layer_index, generator))

                    d = self.damping((layer_index, component, module_index), parameters, lora_A.device)

                    good_input, good_output = self.good_module_io[layer_index][component][module_index]
                    bad_input, bad_output = self.bad_module_io[layer_index][component][module_index]
                    good_input = good_input.float().to(lora_A.device)
                    good_output = good_output.float().to(lora_A.device)
                    bad_input = bad_input.float().to(lora_A.device)
                    bad_output = bad_output.float().to(lora_A.device)
                    good_product = good_input @ W_base.T
                    bad_product = bad_input @ W_base.T

                    bias = cast(Tensor | None, base.bias)
                    if bias is not None:
                        bias = bias.detach().float().to(lora_A.device)

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        A = self.damp(A, d)
                        new_good_output = good_product + (good_input @ A.T) @ B.T
                        new_bad_output = bad_product + (bad_input @ A.T) @ B.T
                        if self.settings.preserve_row_magnitudes:
                            eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
                            scale = W_row_norms.squeeze(1) / eff_row_norms
                            new_good_output = new_good_output * scale
                            new_bad_output = new_bad_output * scale
                        if bias is not None:
                            new_good_output = new_good_output + bias
                            new_bad_output = new_bad_output + bias
                        return ara_loss(good_output, bad_output, new_good_output, new_bad_output, parameters)

                    optimizer = LBFGS([lora_A, lora_B], lr=self.settings.learning_rate,
                                      max_iter=self.settings.max_iter, history_size=self.settings.history_size,
                                      line_search_fn="strong_wolfe")

                    def closure() -> Tensor:
                        optimizer.zero_grad()
                        loss = objective(lora_A, lora_B)
                        loss.backward()
                        return loss

                    for step in range(self.settings.n_optimization_steps):
                        loss = optimizer.step(closure)
                        if self.settings.print_loss:
                            print(f"\\[{layer_index}/{component}/{module_index}] Step: {step + 1}, Loss: {loss.item():.6f}")

                    optimizer.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        applied_a = self.damp(lora_A.detach(), d)
                        applied_b = lora_B.detach() * parameters.nullspace_scale
                    if self.runtime is not None:
                        self.runtime.add(module, AddAdapter(applied_a, applied_b))
                    else:
                        with torch.no_grad():
                            lora_A.copy_(applied_a)
                            lora_B.copy_(applied_b)
