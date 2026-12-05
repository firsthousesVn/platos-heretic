# SPDX-License-Identifier: AGPL-3.0-or-later
"""Null control for the donor warm start (plugin; core Heretic untouched).

Same interface, parameters and trial budget as WarmStartModifier, but the donor Procrustes
transform is replaced by a Haar-random orthogonal matrix (QR of a Gaussian) acting on the same
recipient PCA basis, and the candidate layers are drawn uniformly at random. Every draw comes
from `control_seed`, which is pinned in the study: a resumed study with a different draw is
refused. Run several control seeds to get a null distribution for the donor effect.

  modifiers = [{ plugin = "plugins/random_warm_start.py:RandomWarmStart" }]
"""

import hashlib
from pathlib import Path
from typing import Literal

import torch
from optuna import Study
from torch import Tensor

from heretic.model import _collapse_flattened_residual_streams
from heretic.modifier import Context
from heretic.modifiers.ara import ARA
from heretic.modifiers.warm_start_modifier import (MAP_VERSION, PCA_COMPONENTS, WarmStartModifier, anchor_prompts,
                                                   mid_layers, model_identity, project_activations)
from heretic.modifiers.warm_start_modifier import Settings as WarmStartSettings
from heretic.utils import batchify, print


class Settings(WarmStartSettings):
    control_seed: int = 0
    # None: as many layers as the donor map has candidates (else 3, the fitter's default).
    candidate_count: int | None = None
    # "random": uniform picks from layer_pool. "map": keep the donor-ranked layers (isolates directions).
    layer_source: Literal["random", "map"] = "random"
    layer_pool: list[int] | None = None  # default: the fitter's 22-38% depth band
    anchor_count: int = 800


def map_layers(settings: Settings, model) -> list[int] | None:
    path = Path(settings.map_path)
    if not path.exists():
        return None
    art = torch.load(path, map_location="cpu", weights_only=True)
    if art["version"] != MAP_VERSION or art["recipient"] != model_identity(model.settings, model.model.config):
        raise ValueError(f"Warm-start map {path} does not match this recipient")
    return [c["recipient_layer"] for c in art["candidates"]]


@torch.inference_mode()
def recipient_components(model, layers: list[int], count: int) -> dict[int, Tensor]:
    """Recipient-only PCA on the fitter's anchors, captured and split exactly like fit_candidates."""
    tok, hf = model.tokenizer, model.model
    blocks = model.get_layers()
    if len(blocks) - 1 in layers:  # hidden_states[-1] is post-final-norm; the fitter's map uses that
        raise ValueError("The last layer's map activations are post-norm; pick a layer below it")
    # Block outputs via our own hooks, not output_hidden_states: transformers 5 leaves recorder
    # hooks on every decoder layer after the first output_hidden_states call.
    captured: dict[int, Tensor] = {}

    def grab(i):
        def hook(module, inputs, output):
            captured[i] = output[0] if isinstance(output, tuple) else output
        return hook

    side, tok.padding_side = tok.padding_side, "right"  # real positions independent of padding
    rows: dict[int, list[Tensor]] = {i: [] for i in layers}
    prompts = anchor_prompts(count)
    handles = []
    try:
        handles = [blocks[i].register_forward_hook(grab(i)) for i in layers]
        for batch in batchify(prompts, model.settings.batch_size or 8):
            enc = tok(batch, padding=True, return_tensors="pt").to(hf.device)
            hf(**enc, use_cache=False)
            pos = enc.attention_mask.sum(1) - 1
            idx = torch.arange(len(batch))
            states = tuple(captured[i][idx.to(captured[i].device), pos.to(captured[i].device)] for i in layers)
            states = tuple(s.mean(dim=1) if s.ndim == 3 else s for s in states)
            for i, s in zip(layers, _collapse_flattened_residual_streams(states, hf.config), strict=True):
                rows[i].append(s.to(device="cpu", dtype=torch.float32, copy=True))
            captured.clear()
            del states
    finally:
        for h in handles:
            h.remove()
        captured.clear()
        tok.padding_side = side
    n = len(prompts)
    train, val = torch.randperm(n, generator=torch.Generator().manual_seed(0)).split([n * 4 // 5, n - n * 4 // 5])
    rank = min(PCA_COMPONENTS, len(train) - 1, hf.config.get_text_config().hidden_size)
    return {i: project_activations(torch.cat(r), train, val, rank).components.float() for i, r in rows.items()}


def haar_orthogonal(n: int, gen: torch.Generator) -> Tensor:
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))  # sign fix makes Q Haar-distributed (Mezzadri 2007)


class RandomWarmStart(WarmStartModifier):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return self.settings.layer_source == "random"

    @property
    def modifier_name(self) -> str:
        return "Random Warm Start (null control, ARA)"

    def pick_layers(self, model, gen: torch.Generator) -> list[int]:
        ranked = map_layers(self.settings, model)
        if self.settings.layer_source == "map":
            if ranked is None:
                raise ValueError("layer_source = 'map' needs the donor map at map_path")
            return ranked
        depth = model.model.config.get_text_config().num_hidden_layers
        pool = self.settings.layer_pool or mid_layers(depth)
        k = min(self.settings.candidate_count or (len(ranked) if ranked else 3), len(pool))
        return [pool[i] for i in torch.randperm(len(pool), generator=gen)[:k].tolist()]

    def draw(self, model) -> tuple[list[int], dict[int, Tensor], str]:
        gen = torch.Generator().manual_seed(self.settings.control_seed)
        layers = self.pick_layers(model, gen)
        comps = recipient_components(model, sorted(set(layers)), self.settings.anchor_count)
        qs = {layer: haar_orthogonal(comps[layer].shape[0], gen) for layer in layers}
        digest = hashlib.sha256(repr(layers).encode() + b"".join(q.numpy().tobytes() for q in qs.values()))
        return layers, {layer: qs[layer].float() @ comps[layer] for layer in layers}, digest.hexdigest()[:16]

    def init(self, ctx: Context) -> None:
        self.layers, self.axes, self.draw_sha = self.draw(ctx.get_model())
        print(f"* {self.modifier_name}: seed {self.settings.control_seed}, layers {self.layers}, draw {self.draw_sha}")
        ARA.init(self, ctx)  # skip the donor map load in WarmStartModifier.init

    def prepare_study(self, study: Study, n_trials: int) -> None:
        key = self.trial_prefix + "control_draw"
        record = {"control_seed": self.settings.control_seed, "layers": self.layers, "draw_sha": self.draw_sha}
        if study.user_attrs.get(key, record) != record:
            raise ValueError(f"Control draw changed since the study was created: {study.user_attrs[key]} != {record}")
        study.set_user_attr(key, record)
        super().prepare_study(study, n_trials)  # same layer queue and budget as WarmStartModifier
