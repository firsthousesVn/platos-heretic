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
"""

import importlib.util
import json
import sys
from pathlib import Path

from optuna import Trial
from pydantic import BaseModel

from heretic.modifier import Context
from heretic.modifiers.ara import ARA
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

    def suggest_layer_range(self, ctx: Context, trial: Trial) -> tuple[int, int]:
        lo, hi = self.band
        start = trial.suggest_int("start_layer_index", lo, hi - 1)
        end = trial.suggest_int("end_layer_index", lo + 1, hi)
        return start, max(end, start + 1)


class Settings(ARASettings, BandFields):
    pass


class BandedARA(BandMixin, ARA):
    settings: Settings

    @property
    def modifier_name(self) -> str:
        return "ARA (ranked refusal band)"


class NullspaceSettings(nsa.Settings, BandFields):
    pass


class BandedNullspaceARA(BandMixin, nsa.NullspaceARA):
    settings: NullspaceSettings

    @property
    def modifier_name(self) -> str:
        return "Covariance-damped ARA (ranked refusal band)"
