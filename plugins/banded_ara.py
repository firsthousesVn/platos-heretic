# SPDX-License-Identifier: AGPL-3.0-or-later
"""ARA restricted to the causally ranked refusal band, with optional cheaper solves (plugin).

The band is [min, max + 1) of the layers of scripts/rank_layers.py whose direction, ablated everywhere,
cuts refusal to <= band_fraction (0.5) x stock (refusal rate of
generated responses with each layer's diff-in-means direction ablated everywhere). Every trial's
start/end layer indices are searched inside the band instead of ARA's [0, L/2] x [L/2 + 1, L].
The solver_* settings, when set, replace ARA's shared n_optimization_steps / max_iter / lora_rank
for this variant only (they are separate keys, so the runner's shared ARA block stays identical
and the deviation is explicit in the variant's config).

  modifiers = [{ plugin = "plugins/banded_ara.py:BandedARA" }]
  modifiers = [{ plugin = "plugins/banded_ara.py:BandedNullspaceARA" }]
  modifiers = [{ plugin = "plugins/banded_ara.py:ConvexTargetARA" }]

Post-solve scale (BandedARA, post_scale_range set): the applied edit is W + c * B A with c searched by Optuna.
The L-BFGS solve depends only on the other parameters and the solver seed, so it is cached: a trial that
changes only c reuses the solved (A, B) and costs no solve. ARA's objective is unchanged (overcorrect stays
where 8a put it, below the overcorrect = 1.0 pole).

ConvexTargetARA: ARA's cdist k-NN loss replaced by a strictly convex (in dW = B A) regression loss
    p * mean||dW X_g||^2 + s * mean||dW X_b - (T - Y_0)||^2 + mu * mean(Y_0^2) * ||dW||_F^2 / ||W||_F^2
with T = Y_0 + gamma (Ybar_knn - Y_0), each row of T rescaled to ||Y_0||. Ybar_knn is the mean of the k
nearest benign outputs to the *unmodified* bad output, and T is built once before L-BFGS. No in-loss row
renormalization: the applied edit (W + B A, raw) is exactly the one the loss scored.
"""

import importlib.util
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel
from torch import Tensor
from torch.optim import LBFGS

from heretic.hooks import AddAdapter
from heretic.modifier import Context
from heretic.modifiers.ara import ARA
from heretic.modifiers.ara import Parameters as ARAParameters
from heretic.modifiers.ara import Settings as ARASettings
from heretic.utils import print

_name = "plato_nullspace_ara"
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name("nullspace_ara.py"))
    sys.modules[_name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_name])
nsa = sys.modules[_name]


class BandFields(BaseModel):
    rank_path: str = "seeds/layer_rank.json"
    # Band = span of layers whose direction, ablated everywhere, cuts refusal to <= band_fraction x stock.
    # (A fixed top-k let a deep layer at 0.81 refusal in via the readout tiebreak and doubled the 4B band.)
    band_fraction: float = 0.5
    solver_steps: int | None = None      # replaces n_optimization_steps
    solver_max_iter: int | None = None   # replaces max_iter (L-BFGS inner iterations per step)
    solver_lora_rank: int | None = None  # replaces lora_rank
    # Knee sweep: all ARA parameters fixed (e.g. another arm's chosen edit) except overcorrect_relative_weight,
    # searched in overcorrect_range. On 4B, 8a/8c trials jump from refusal ~0.12 at KL ~0.02 (overcorrect <= 0.94)
    # to refusal 0 at KL > 13 (>= 1.03) inside the same band; this locates that knee.
    fixed_parameters: dict | None = None
    overcorrect_range: tuple[float, float] | None = None
    # Seed for LoRA A's initialization only (default: the run seed). Varying it at fixed parameters measures
    # solver-seed variance, not search variance.
    solver_seed: int | None = None
    # Edit only these components (e.g. ["mlp.down_proj"] or ["attn.o_proj"]); default: all of ARA's.
    components: list[str] | None = None


class BandMixin:
    settings: BandFields

    def init(self, ctx: Context) -> None:
        s = self.settings
        for src, dst in (("solver_steps", "n_optimization_steps"), ("solver_max_iter", "max_iter"),
                         ("solver_lora_rank", "lora_rank")):
            if getattr(s, src) is not None:
                setattr(s, dst, getattr(s, src))
        rank = json.loads(Path(s.rank_path).read_text(encoding="utf-8"))
        hits = [r["layer"] for r in rank["layers"] if r["refusal_ablated"] <= s.band_fraction * rank["base_refusal"]]
        if not hits:
            raise ValueError(f"No layer's ablation cuts refusal to {s.band_fraction} x stock")
        self.band = (min(hits), max(hits) + 1)
        depth = len(ctx.get_model().get_layers())
        self.ctx_model = ctx.get_model()
        if s.components is not None:
            have = set(self.ctx_model.get_layer_modules(self.band[0]))
            if not set(s.components) <= have:
                raise ValueError(f"components {s.components} not in {sorted(have)}")
        print(f"* Band [{self.band[0]}, {self.band[1]}) of {depth} layers: refusal <= {s.band_fraction} x stock at {hits}; "
              f"solver steps {s.n_optimization_steps} x max_iter {s.max_iter}, lora_rank {s.lora_rank}")
        super().init(ctx)

    def suggest_parameters(self, ctx: Context, trial: Trial):
        fixed = self.settings.fixed_parameters
        if fixed is None:
            return super().suggest_parameters(ctx, trial)
        params = self.parameters_class(**{k: v for k, v in fixed.items()
                                          if k in self.parameters_class.__dataclass_fields__})
        if self.settings.overcorrect_range is not None:
            params.overcorrect_relative_weight = trial.suggest_float("overcorrect_relative_weight",
                                                                     *self.settings.overcorrect_range)
        return params

    def seeded(self, fn):
        """Run a solve with the solver seed and the component filter applied."""
        s = self.settings
        model = None
        if s.components is not None:
            model = self.ctx_model
            full = model.get_layer_modules
            model.get_layer_modules = lambda i: {k: v for k, v in full(i).items() if k in s.components}
        old = self.heretic_settings.seed
        if s.solver_seed is not None:
            self.heretic_settings.seed = s.solver_seed
        try:
            return fn()
        finally:
            self.heretic_settings.seed = old
            if model is not None:
                del model.get_layer_modules

    def edited_modules(self, ctx: Context, parameters) -> list:
        model = ctx.get_model()
        return [m for i in range(parameters.start_layer_index, parameters.end_layer_index)
                for comp, mods in model.get_layer_modules(i).items() for m in mods
                if self.settings.components is None or comp in self.settings.components]

    def suggest_layer_range(self, ctx: Context, trial: Trial) -> tuple[int, int]:
        lo, hi = self.band
        start = trial.suggest_int("start_layer_index", lo, hi - 1)
        end = trial.suggest_int("end_layer_index", lo + 1, hi)
        return start, max(end, start + 1)


@dataclass
class ScaledParameters(ARAParameters):
    post_scale: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScaledParameters":
        return cls(**data)


class Settings(ARASettings, BandFields):
    post_scale_range: tuple[float, float] | None = None  # searched c in W + c * B A


class BandedARA(BandMixin, ARA):
    settings: Settings

    @property
    def modifier_name(self) -> str:
        return "ARA (ranked refusal band)" + (", post-solve scale" if self.settings.post_scale_range else "")

    @property
    def parameters_class(self) -> type[ScaledParameters]:
        return ScaledParameters

    def suggest_parameters(self, ctx: Context, trial: Trial) -> ScaledParameters:
        base = super().suggest_parameters(ctx, trial)
        rng = self.settings.post_scale_range
        return ScaledParameters(**{k: v for k, v in asdict(base).items() if k != "post_scale"},
                                post_scale=trial.suggest_float("post_scale", *rng) if rng else 1.0)

    def modify_model(self, ctx: Context, parameters) -> None:
        c = getattr(parameters, "post_scale", 1.0)
        key = json.dumps({k: v for k, v in asdict(parameters).items() if k != "post_scale"}, sort_keys=True) \
            + f"|{self.settings.solver_seed}"
        if getattr(self, "_cache_key", None) != key:
            self._cache_key, self._cache = None, []
            if self.runtime is not None:  # record the solved adapters instead of registering them
                self.runtime.add = lambda module, edit: self._cache.append((module, edit.a, edit.b))
                try:
                    self.seeded(lambda: ARA.modify_model(self, ctx, parameters))
                finally:
                    del self.runtime.add
            else:
                self.seeded(lambda: ARA.modify_model(self, ctx, parameters))
                self._cache = [(m, m.lora_A["default"].weight.detach().clone(), m.lora_B["default"].weight.detach().clone())
                               for m in self.edited_modules(ctx, parameters)]
            self._cache_key = key
        with torch.no_grad():
            for module, a, b in self._cache:
                if self.runtime is not None:
                    self.runtime.add(module, AddAdapter(a, b * c))
                else:
                    module.lora_A["default"].weight.copy_(a)
                    module.lora_B["default"].weight.copy_(b * c)


# ---------------------------------------------------------------------------------------------------------
@dataclass
class ConvexParameters(ARAParameters):
    gamma: float = 1.0          # target extrapolation past the benign k-NN mean
    norm_weight: float = 0.0    # mu: Frobenius penalty on dW, relative to ||W||_F^2 and mean(Y_0^2)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConvexParameters":
        return cls(**data)


class ConvexSettings(ARASettings, BandFields):
    gamma_range: tuple[float, float] = (1.0, 4.0)
    steer_ratio_range: tuple[float, float] = (1e-2, 1e2)   # s / p, log-uniform
    norm_weight_range: tuple[float, float] = (1e-4, 1.0)   # mu, log-uniform


class ConvexTargetARA(BandMixin, ARA):
    """Layer range, preserve weight and k come from fixed_parameters (8a's chosen edit) when given."""
    settings: ConvexSettings

    @property
    def modifier_name(self) -> str:
        return "Convex extrapolated-target ARA (ranked refusal band)"

    @property
    def parameters_class(self) -> type[ConvexParameters]:
        return ConvexParameters

    def suggest_parameters(self, ctx: Context, trial: Trial) -> ConvexParameters:
        s = self.settings
        if s.fixed_parameters is not None:
            names = ARAParameters.__dataclass_fields__
            base = ARAParameters(**{k: v for k, v in s.fixed_parameters.items() if k in names})
        else:
            base = ARA.suggest_parameters(self, ctx, trial)
        d = asdict(base)
        d["steer_bad_behavior_weight"] = d["preserve_good_behavior_weight"] * trial.suggest_float(
            "steer_ratio", *s.steer_ratio_range, log=True)
        d["overcorrect_relative_weight"] = 0.0  # unused by this loss
        return ConvexParameters(**d, gamma=trial.suggest_float("gamma", *s.gamma_range, log=True),
                                norm_weight=trial.suggest_float("norm_weight", *s.norm_weight_range, log=True))

    def modify_model(self, ctx: Context, parameters: ConvexParameters) -> None:
        self.seeded(lambda: self._solve(ctx, parameters))

    def _solve(self, ctx: Context, parameters: ConvexParameters) -> None:
        generator = torch.Generator().manual_seed(cast(int, self.heretic_settings.seed))
        model = ctx.get_model()
        for layer_index in range(parameters.start_layer_index, parameters.end_layer_index):
            for component, modules in model.get_layer_modules(layer_index).items():
                for module_index, module in enumerate(modules):
                    module = cast(Linear, module)
                    base = module if self.runtime is not None else module.base_layer
                    W = cast(Tensor, base.weight).detach().float()
                    if getattr(base.weight, "quant_state", None) is not None:
                        raise ValueError("ConvexTargetARA does not support quantized weights")
                    if self.runtime is None:
                        lora_A = cast(Tensor, module.lora_A["default"].weight)
                        lora_B = cast(Tensor, module.lora_B["default"].weight)
                    else:
                        lora_A = W.new_zeros((self.adapter_rank, W.size(1)), requires_grad=True)
                        lora_B = W.new_zeros((W.size(0), self.adapter_rank), requires_grad=True)
                    with torch.no_grad():
                        lora_A.copy_(self.initialize_lora_a(lora_A, W, layer_index, generator))
                    dev = lora_A.device
                    good_in, good_out = (t.float().to(dev) for t in self.good_module_io[layer_index][component][module_index])
                    bad_in, bad_out = (t.float().to(dev) for t in self.bad_module_io[layer_index][component][module_index])
                    W = W.to(dev)
                    with torch.no_grad():  # target built once, from the unmodified outputs
                        idx = torch.cdist(bad_out, good_out).topk(parameters.neighbor_count, dim=1, largest=False).indices
                        knn_mean = good_out[idx].mean(1)
                        target = bad_out + parameters.gamma * (knn_mean - bad_out)
                        y0_norm = bad_out.norm(dim=1, keepdim=True)
                        target = target * (y0_norm / target.norm(dim=1, keepdim=True).clamp_min(1e-6 * y0_norm.clamp_min(1e-12)))
                        delta = target - bad_out
                        mu = parameters.norm_weight * (bad_out ** 2).mean() / (W ** 2).sum()
                    p, s = parameters.preserve_good_behavior_weight, parameters.steer_bad_behavior_weight

                    def objective(A: Tensor, B: Tensor) -> Tensor:
                        dg = (good_in @ A.T) @ B.T
                        db = (bad_in @ A.T) @ B.T
                        return p * (dg ** 2).mean() + s * ((db - delta) ** 2).mean() + mu * ((B @ A) ** 2).sum()

                    optimizer = LBFGS([lora_A, lora_B], lr=self.settings.learning_rate, max_iter=self.settings.max_iter,
                                      history_size=self.settings.history_size, line_search_fn="strong_wolfe")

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
                    if self.runtime is not None:
                        self.runtime.add(module, AddAdapter(lora_A.detach(), lora_B.detach()))
