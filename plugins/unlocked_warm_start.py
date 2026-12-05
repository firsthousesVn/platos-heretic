# SPDX-License-Identifier: AGPL-3.0-or-later
"""Warm start without the 22-38% single-layer lock (plugin; core Heretic untouched).

Layers come from scripts/rank_layers.py (causal refusal-logit separation), not from a fixed
depth band. Every trial searches ARA's full layer range and parameters exactly like ARA; the
warm start is (1) one enqueued trial 0 whose layer range spans the top-ranked layers, and
(2) seeded LoRA A rows at ranked layers that fall inside a trial's range. Axis sources:

  donor          Procrustes donor->recipient transform @ recipient PCA (map refitted on the ranked layers)
  random         Haar-random rotation of the same recipient PCA basis (null control, control_seed)
  recipient_pca  recipient PCA directions alone (no donor)

  modifiers = [{ plugin = "plugins/unlocked_warm_start.py:UnlockedWarmStart" }]
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Literal

import torch
from optuna import Study, Trial
from torch import Tensor

from heretic.modifier import Context
from heretic.modifiers.ara import ARA
from heretic.modifiers.ara import Parameters as ARAParameters
from heretic.modifiers.warm_start_modifier import MAP_VERSION, WarmStartModifier, model_identity
from heretic.modifiers.warm_start_modifier import Settings as WarmStartSettings
from heretic.utils import print

_name = "plato_controls_random_warm_start"
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name("random_warm_start.py"))
    sys.modules[_name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_name])
rws = sys.modules[_name]


class Settings(WarmStartSettings):
    axis_source: Literal["donor", "random", "recipient_pca"] = "donor"
    rank_path: str = "seeds/layer_rank.json"
    top_layers: int = 8         # layers that receive seeded A rows
    trial0_layers: int = 3      # trial 0's range spans the top this-many layers
    control_seed: int = 0
    anchor_count: int = 800


class UnlockedWarmStart(WarmStartModifier):
    settings: Settings

    @property
    def reproducible(self) -> bool:
        return False

    @property
    def modifier_name(self) -> str:
        return f"Unlocked warm start ({self.settings.axis_source}, ARA)"

    @property
    def parameters_class(self) -> type[ARAParameters]:
        return ARAParameters

    def init(self, ctx: Context) -> None:
        model = ctx.get_model()
        ranking = json.loads(Path(self.settings.rank_path).read_text(encoding="utf-8"))
        self.ranked = ranking["ranked"]
        layers = self.ranked[: self.settings.top_layers]
        source = self.settings.axis_source
        if source == "donor":
            art = torch.load(self.settings.map_path, map_location="cpu", weights_only=True)
            if art["version"] != MAP_VERSION or art["recipient"] != model_identity(model.settings, model.model.config):
                raise ValueError("Unlocked Procrustes map does not match this recipient")
            self.axes = {c["recipient_layer"]: c["transform"] @ c["recipient_components"]
                         for c in art["candidates"] if c["recipient_layer"] in layers}
            if set(self.axes) != set(layers):
                raise ValueError(f"Map candidates {sorted(self.axes)} != ranked layers {sorted(layers)}; refit the map")
        else:
            comps = rws.recipient_components(model, sorted(layers), self.settings.anchor_count)
            if source == "random":
                gen = torch.Generator().manual_seed(self.settings.control_seed)
                self.axes = {i: rws.haar_orthogonal(comps[i].shape[0], gen).float() @ comps[i] for i in layers}
            else:
                self.axes = {i: comps[i] for i in layers}
        digest = hashlib.sha256(b"".join(self.axes[i].numpy().tobytes() for i in layers)).hexdigest()[:16]
        self.layers, self.depth = layers, len(model.get_layers())
        print(f"* {self.modifier_name}: seeded layers {layers}, axes {digest}")
        ARA.init(self, ctx)

    def suggest_layer_range(self, ctx: Context, trial: Trial) -> tuple[int, int]:
        return ARA.suggest_layer_range(self, ctx, trial)

    def prepare_study(self, study: Study, n_trials: int) -> None:
        if study.get_trials(deepcopy=False):
            return
        depth = self.depth
        top = self.ranked[: self.settings.trial0_layers]
        start = min(min(top), depth // 2)
        end = max(max(top) + 1, depth // 2 + 1)
        p = self.trial_prefix
        study.enqueue_trial({p + "start_layer_index": start, p + "end_layer_index": end})
        print(f"* {self.modifier_name}: trial 0 enqueued with layers [{start}, {end})")

    def initialize_lora_a(self, lora_a: Tensor, base_weight: Tensor, layer_index: int,
                          generator: torch.Generator) -> Tensor:
        if layer_index not in self.axes:
            return ARA.initialize_lora_a(self, lora_a, base_weight, layer_index, generator)
        return WarmStartModifier.initialize_lora_a(self, lora_a, base_weight, layer_index, generator)
