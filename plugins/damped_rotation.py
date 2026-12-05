# SPDX-License-Identifier: AGPL-3.0-or-later
"""Damped proper subspace rotation (plugin; SubspaceRotation itself is untouched).

Map: for each candidate layer and each rank k in RANKS, the same fit as
heretic.modifiers.subspace_rotation.fit_rotation (top-k right singular directions Q of the
paired residual differences donor - recipient, then the orthogonal Procrustes rotation R in that
subspace, with the last singular vector flipped so det(R) = +1), without its 16 <= k floor.

Edit: every residual-writing projection at the chosen layer gets out += Q (R^alpha - I) Q^T out,
with R^alpha = expm(alpha * logm(R)) computed in float64 (real part), then re-orthogonalized by
the polar factor. If logm fails (an eigenvalue at -1, a nonfinite or non-real result), the polar
factor of (1 - alpha) I + alpha R is used instead. det(R^alpha) = +1 is asserted. Optuna searches
layer, rank and alpha in [0, 1] (alpha = 0 is the identity, alpha = 1 the full rotation).

Hook runtime only (merge happens once, at export, through HookRuntime.materialize).

  python plugins/damped_rotation.py RECIPIENT DONOR --layers 9 10 11 --output seeds/damped_rotation.pt
  modifiers = [{ plugin = "plugins/damped_rotation.py:DampedRotation" }]
"""

import argparse
import hashlib
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import torch
from optuna import Trial
from pydantic import BaseModel
from torch import Tensor

from heretic.config import InitOnlySettings
from heretic.modifier import Context, Modifier
from heretic.modifiers.warm_start_modifier import anchor_prompts, capture_activations, model_identity
from heretic.system import empty_cache

RANKS = (8, 16, 32, 64)
MAP_VERSION = "damped-rotation-1"


def fit(source: Tensor, target: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """fit_rotation's math (identical SVD, Procrustes and det fix), any rank >= 1."""
    x, y = source.cpu().double(), target.cpu().double()
    _, _, vt = torch.linalg.svd(y - x, full_matrices=False)
    q = vt[:rank].T
    u, _, vh = torch.linalg.svd((y @ q).T @ (x @ q))
    if torch.linalg.det(u @ vh) < 0:
        u[:, -1].neg_()
    return q.float().contiguous(), (u @ vh).float()


def polar(m: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(m)
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] = -u[:, -1]
    return u @ vh


def damped(r: Tensor, alpha: float) -> tuple[Tensor, str]:
    """R^alpha for a proper rotation R; returns (matrix, method)."""
    rd = r.double().numpy()
    if alpha <= 0:
        return torch.eye(r.size(0)), "identity"
    if alpha >= 1:
        return torch.from_numpy(polar(rd)).float(), "full"
    method = "expm-logm"
    try:
        log = scipy.linalg.logm(rd)
        if not np.all(np.isfinite(log)) or np.abs(np.imag(log)).max() > 1e-6:
            raise ValueError("logm not real")
        out = polar(np.real(scipy.linalg.expm(alpha * np.real(log))))
    except (ValueError, np.linalg.LinAlgError):
        out, method = polar((1 - alpha) * np.eye(rd.shape[0]) + alpha * rd), "polar-fallback"
    if not np.linalg.det(out) > 0:
        raise ValueError("damped rotation is improper")
    return torch.from_numpy(out).float(), method


class Settings(BaseModel):
    map_path: str = "seeds/damped_rotation.pt"
    map_sha256: str | None = None
    ranks: list[int] = list(RANKS)
    alpha_range: tuple[float, float] = (0.0, 1.0)


@dataclass
class Parameters:
    layer: int
    rank: int
    alpha: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {"layer": str(self.layer), "rank": str(self.rank), "alpha": f"{self.alpha:.3f}"}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Parameters":
        return cls(**data)


class DampedRotation(Modifier[Parameters]):
    supports_hooks = True
    settings: Settings

    @property
    def modifier_name(self) -> str:
        return "Damped proper subspace rotation"

    def init(self, ctx: Context) -> None:
        if self.runtime is None:
            raise ValueError("DampedRotation runs on the hook runtime only")
        path = Path(self.settings.map_path).resolve()
        blob = path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if self.settings.map_sha256 and self.settings.map_sha256 != digest:
            raise ValueError("Damped rotation map changed since calibration")
        art = torch.load(path, map_location="cpu", weights_only=True)
        model = ctx.get_model()
        if art["version"] != MAP_VERSION or art["source"] != model_identity(model.settings, model.model.config):
            raise ValueError("Damped rotation map does not match this recipient")
        self.settings.map_sha256, self.settings.map_path = digest, str(path)
        self.rotations: dict[int, dict[int, tuple[Tensor, Tensor]]] = art["layers"]
        self.ranks = [k for k in self.settings.ranks if all(k in by_rank for by_rank in self.rotations.values())]
        if not self.ranks:
            raise ValueError(f"No requested rank {self.settings.ranks} in the map")
        width = art["source"]["width"]
        self.targets: dict[int, list] = {}
        for layer, by_rank in self.rotations.items():
            for q, r in by_rank.values():
                if torch.linalg.det(r.double()) <= 0:
                    raise ValueError(f"Improper rotation at layer {layer}")
            self.targets[layer] = [m for group in model.get_layer_modules(layer).values() for m in group
                                   if getattr(m, "out_features", None) == width]
            if not self.targets[layer]:
                raise ValueError(f"No residual-writing projection at layer {layer}")
        self.configure_adapter(model, max(self.ranks), list(self.rotations))

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        lo, hi = self.settings.alpha_range
        return Parameters(trial.suggest_categorical("rotation_layer", list(self.rotations)),
                          trial.suggest_categorical("rotation_rank", self.ranks),
                          trial.suggest_float("rotation_alpha", lo, hi))

    def reset_model(self, ctx: Context) -> None:  # hook runtime only: the stack clears the hooks
        raise RuntimeError("DampedRotation has no LoRA path")

    @torch.no_grad()
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        q, r = self.rotations[parameters.layer][parameters.rank]
        r_alpha, self.last_method = damped(r, parameters.alpha)
        for projection in self.targets[parameters.layer]:
            self.runtime.rotate(projection, q, r_alpha)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit multi-rank donor rotations for DampedRotation.")
    ap.add_argument("recipient")
    ap.add_argument("donor")
    ap.add_argument("--layers", nargs="+", required=True, type=int)
    ap.add_argument("--ranks", nargs="+", type=int, default=list(RANKS))
    ap.add_argument("--recipient-revision")
    ap.add_argument("--donor-revision")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--anchors", type=int, default=800)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    prompts = anchor_prompts(args.anchors)

    def capture(name, revision):
        return capture_activations(InitOnlySettings(model=name, model_commit=revision, device_map=args.device_map,
                                                    dtypes=["auto"], batch_size=args.batch_size), prompts, args.layers)

    source, x = capture(args.recipient, args.recipient_revision)
    empty_cache()
    donor, y = capture(args.donor, args.donor_revision)
    layers = {i: {k: fit(x[i], y[i], k) for k in args.ranks} for i in args.layers}
    for i, by_rank in layers.items():
        for k, (q, r) in by_rank.items():
            ortho = (r.double().T @ r.double() - torch.eye(k, dtype=torch.float64)).abs().max().item()
            print(f"layer {i} rank {k}: det {torch.linalg.det(r.double()).item():+.6f} orth err {ortho:.2e}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": MAP_VERSION, "source": source, "donor": donor, "layers": layers,
                "ranks": args.ranks}, args.output)
    print(f"Saved damped rotation map to {args.output}")


if __name__ == "__main__":
    sys.exit(main())
