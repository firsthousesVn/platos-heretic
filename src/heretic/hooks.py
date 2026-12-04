# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ordered, removable projection-output edits and their selected-trial PEFT export."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, cast

import bitsandbytes.functional as bnb
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from .model import Model


@dataclass
class AddAdapter:
    a: Tensor
    b: Tensor

    def __call__(self, module: nn.Module, inputs: tuple, output: Tensor) -> Tensor:
        delta = F.linear(F.linear(inputs[0].to(self.a.dtype), self.a), self.b)
        return (output + delta).to(output.dtype)


@dataclass
class RotateOutput:
    basis: Tensor
    delta: Tensor

    def change(self, rows: Tensor) -> Tensor:
        return ((rows.to(self.basis) @ self.basis) @ self.delta.T) @ self.basis.T

    def __call__(self, module: nn.Module, inputs: tuple, output: Tensor) -> Tensor:
        rows = output.to(self.basis)
        if module.bias is not None:
            rows = rows - cast(Tensor, module.bias).to(rows)
        return (output + self.change(rows)).to(output.dtype)


class HookRuntime:
    def __init__(self):
        self.edits: dict[nn.Module, list[AddAdapter | RotateOutput]] = defaultdict(list)
        self.handles: list[RemovableHandle] = []

    def add(self, module: nn.Module, edit: AddAdapter | RotateOutput) -> None:
        self.handles.append(module.register_forward_hook(edit))
        self.edits[module].append(edit)

    def rotate(self, module: nn.Module, basis: Tensor, rotation: Tensor) -> None:
        basis = basis.to(device=cast(Tensor, module.weight).device, dtype=torch.float32)
        delta = rotation.to(basis) - torch.eye(rotation.size(0), device=basis.device)
        self.add(module, RotateOutput(basis, delta))

    def clear(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.edits.clear()

    def factors(self, module: nn.Module) -> tuple[Tensor, Tensor]:
        """Fold an ordered stack; each rotation also acts on preceding B factors."""
        left: list[Tensor] = []
        right: list[Tensor] = []
        for edit in self.edits[module]:
            if isinstance(edit, AddAdapter):
                right.append(edit.a)
                left.append(edit.b)
            else:
                left = [b + edit.change(b.T).T for b in left]
                weight = cast(Tensor, module.weight)
                state = getattr(weight, "quant_state", None)
                if state is not None:
                    weight = bnb.dequantize_4bit(weight.data, state)
                right.append(edit.basis.T @ weight.float())
                left.append(edit.basis @ edit.delta)
        return torch.cat(right), torch.cat(left, dim=1)

    @torch.no_grad()
    def materialize(self, model: Model, rank: int, layers: list[int] | None) -> None:
        factors = {module: self.factors(module) for module in self.edits}
        rank = max([rank, *(a.size(0) for a, _ in factors.values())])
        self.clear()
        model.apply_lora(rank, layers)
        for wrapper in model.model.modules():
            base = getattr(wrapper, "base_layer", None)
            if base in factors:
                a, b = factors[base]
                adapter = cast(Any, wrapper)
                adapter.lora_A["default"].weight[: a.size(0)].copy_(a)
                adapter.lora_B["default"].weight[:, : b.size(1)].copy_(b)
