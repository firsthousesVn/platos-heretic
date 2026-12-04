# SPDX-License-Identifier: AGPL-3.0-or-later

import argparse
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, cast

import bitsandbytes.functional as bnb
import torch
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import BaseModel
from torch import Tensor

from heretic.config import InitOnlySettings
from heretic.modifier import Context, Modifier, rotation_adapter_factors
from heretic.modifiers.warm_start_modifier import (
    anchor_prompts,
    capture_activations,
    model_identity,
)
from heretic.system import empty_cache


def fit_rotation(source: Tensor, target: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Fit in the leading right singular directions of paired residual differences."""
    if source.ndim != 2 or source.shape != target.shape:
        raise ValueError("Paired residual matrices must have identical shape")
    if not 16 <= rank <= min(64, *source.shape):
        raise ValueError("Rank must be 16–64 and fit both activation dimensions")
    x, y = source.cpu().double(), target.cpu().double()
    _, _, vt = torch.linalg.svd(y - x, full_matrices=False)
    q = vt[:rank].T
    # Column-vector rotation for W' = R W. No translation or scale is folded.
    u, _, vh = torch.linalg.svd((y @ q).T @ (x @ q))
    if torch.linalg.det(u @ vh) < 0:
        u[:, -1].neg_()
    return q.float().contiguous(), (u @ vh).float()


class Settings(BaseModel):
    map_path: str = "seeds/local_rotation.pt"
    map_sha256: str | None = None


@dataclass
class Parameters:
    layer: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {"layer": str(self.layer)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)


class SubspaceRotation(Modifier[Parameters]):
    supports_hooks = True
    settings: Settings

    def init(self, ctx: Context) -> None:
        path = Path(self.settings.map_path).resolve()
        with path.open("rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
            if self.settings.map_sha256 and self.settings.map_sha256 != digest:
                raise ValueError("Local rotation map changed since calibration")
            stream.seek(0)
            artifact = torch.load(stream, map_location="cpu", weights_only=True)
        model = ctx.get_model()
        if artifact["version"] != 1 or artifact["source"] != model_identity(
            model.settings, model.model.config
        ):
            raise ValueError("Incompatible baseline or local rotation map version")
        self.settings.map_sha256 = digest
        self.settings.map_path = str(path)
        self.rotations = artifact["layers"]
        self.rank = artifact["rank"]
        if not self.rotations or not 16 <= self.rank <= 64:
            raise ValueError("Invalid layer selection or local rotation rank")
        for layer, (q, r) in self.rotations.items():
            modules = model.get_layer_modules(layer)
            if (
                not modules
                or q.shape != (artifact["source"]["width"], self.rank)
                or r.shape != (self.rank, self.rank)
            ):
                raise ValueError(f"Incompatible rotation at layer {layer}")
            for group in modules.values():
                for module in group:
                    if getattr(module, "out_features", None) != q.size(0):
                        raise ValueError(
                            f"Projection output width mismatch at layer {layer}"
                        )
        self.configure_adapter(model, self.rank, list(self.rotations))

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        return Parameters(
            trial.suggest_categorical("rotation_layer", list(self.rotations))
        )

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        q, r = self.rotations[parameters.layer]
        for modules in ctx.get_model().get_layer_modules(parameters.layer).values():
            for projection in modules:
                if self.runtime is not None:
                    self.runtime.rotate(projection, q, r)
                    continue
                module = cast(Linear, projection)
                weight = cast(Tensor, module.base_layer.weight)
                state = getattr(weight, "quant_state", None)
                if state is not None:
                    weight = bnb.dequantize_4bit(weight.data, state)
                a, b = rotation_adapter_factors(weight, q, r)
                cast(Tensor, module.lora_A["default"].weight).copy_(a)
                cast(Tensor, module.lora_B["default"].weight).copy_(b)

    def reset_model(self, ctx: Context) -> None:
        model = ctx.get_model()
        if not model.reset_model():
            model.apply_lora(self.rank, list(self.rotations))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fit baseline-to-repaired residual rotations."
    )
    parser.add_argument("baseline")
    parser.add_argument("repaired")
    parser.add_argument("--layers", nargs="+", required=True, type=int)
    parser.add_argument("--rank", type=int, default=32, choices=range(16, 65))
    parser.add_argument("--baseline-revision")
    parser.add_argument("--repaired-revision")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--anchors", type=Path, help="Paired calibration prompts, one per line"
    )
    parser.add_argument("--output", type=Path, default=Path("seeds/local_rotation.pt"))
    args = parser.parse_args()
    prompts = (
        anchor_prompts(800)
        if args.anchors is None
        else list(
            dict.fromkeys(
                line.strip()
                for line in args.anchors.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            )
        )
    )
    if (
        len(prompts) < args.rank
        or args.batch_size < 1
        or len(set(args.layers)) != len(args.layers)
    ):
        parser.error(
            "Supply distinct layers, positive batch size and at least rank distinct prompts"
        )

    def capture(name: str, revision: str | None):
        return capture_activations(
            InitOnlySettings(
                model=name,
                model_commit=revision,
                device_map=args.device_map,
                dtypes=["auto"],
                batch_size=args.batch_size,
            ),
            prompts,
            args.layers,
        )

    baseline, x = capture(args.baseline, args.baseline_revision)
    empty_cache()
    repaired, y = capture(args.repaired, args.repaired_revision)
    layers = {i: fit_rotation(x[i], y[i], args.rank) for i in args.layers}
    artifact = {
        "version": 1,
        "source": baseline,
        "repaired": repaired,
        "layers": layers,
        "rank": args.rank,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(artifact, tmp)
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Saved local rotations to {args.output}")


if __name__ == "__main__":
    main()
