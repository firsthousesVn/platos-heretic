# SPDX-License-Identifier: AGPL-3.0-or-later
"""WarmStartModifier with a `recipient_only_pca` toggle (plugin; core Heretic untouched).

recipient_only_pca = true skips the donor entirely: A is seeded from the recipient's own top
PCA directions at each candidate layer (no Procrustes transform, no donor-ranked layers unless
layer_source = "map"). recipient_only_pca = false behaves exactly like WarmStartModifier.

  modifiers = [{ plugin = "plugins/recipient_pca_warm_start.py:RecipientPCAWarmStart" }]
  [modifier.RecipientPCAWarmStart]
  recipient_only_pca = true
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

from torch import Tensor

from heretic.modifier import Context
from heretic.modifiers.warm_start_modifier import WarmStartModifier

_name = "plato_controls_random_warm_start"
if _name not in sys.modules:
    _spec = importlib.util.spec_from_file_location(_name, Path(__file__).with_name("random_warm_start.py"))
    sys.modules[_name] = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sys.modules[_name])
rws = sys.modules[_name]


class Settings(rws.Settings):
    recipient_only_pca: bool = True


class RecipientPCAWarmStart(rws.RandomWarmStart):
    settings: Settings

    @property
    def modifier_name(self) -> str:
        if not self.settings.recipient_only_pca:
            return WarmStartModifier.modifier_name.fget(self)
        return "Recipient-only PCA Warm Start (control, ARA)"

    @property
    def reproducible(self) -> bool:
        return self.settings.recipient_only_pca and self.settings.layer_source == "random"

    def draw(self, model) -> tuple[list[int], dict[int, Tensor], str]:
        gen = rws.torch.Generator().manual_seed(self.settings.control_seed)
        layers = self.pick_layers(model, gen)
        comps = rws.recipient_components(model, sorted(set(layers)), self.settings.anchor_count)
        return layers, {layer: comps[layer] for layer in layers}, hashlib.sha256(repr(layers).encode()).hexdigest()[:16]

    def init(self, ctx: Context) -> None:
        if self.settings.recipient_only_pca:
            super().init(ctx)
        else:
            WarmStartModifier.init(self, ctx)  # the donor path, unchanged

    def prepare_study(self, study, n_trials: int) -> None:
        if self.settings.recipient_only_pca:
            super().prepare_study(study, n_trials)
        else:
            WarmStartModifier.prepare_study(self, study, n_trials)
