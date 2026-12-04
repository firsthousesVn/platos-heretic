# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, Protocol, TypeVar, cast, get_args

import torch
from optuna import Study, Trial
from optuna.trial import FrozenTrial
from peft import PeftModel
from pydantic import BaseModel
from torch import Tensor

from .config import (
    ModifierConfig,
)
from .config import (
    Settings as HereticSettings,
)
from .hooks import HookRuntime
from .model import Model
from .plugin import Context, Plugin, load_plugin
from .utils import print


class Serializable(Protocol):
    def to_dict(self) -> dict[str, Any]: ...

    def to_presentation_dict(self) -> dict[str, str]: ...

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable": ...


Parameters = TypeVar("Parameters", bound=Serializable)


class Modifier(Plugin, ABC, Generic[Parameters]):
    """
    Abstract base class for modifier plugins.

    Modifiers modify models based on an implementation-dependent set of optimizable parameters.

    Examples: Standard abliteration, ARA, SOMA, etc.
    """

    supports_hooks = False
    runtime: HookRuntime | None = None
    trial_prefix = ""
    adapter_rank: int
    adapter_layers: list[int] | None

    def configure_adapter(
        self, model: Model, rank: int, layers: list[int] | None = None
    ) -> None:
        self.adapter_rank = rank
        self.adapter_layers = layers
        if self.runtime is None:
            model.apply_lora(rank, layers)

    @property
    def modifier_name(self) -> str:
        """
        The name of the modifier.
        This is what shows up in the CLI and Markdown on HF.
        """
        return self.__class__.__name__

    @property
    def parameters_class(self) -> type[Parameters]:
        """
        The class of the modifier's parameters type.
        """
        base_class = self.__class__.__orig_bases__[0]  # ty:ignore[unresolved-attribute]
        generic_type = get_args(base_class)[0]
        return generic_type

    def __init__(
        self,
        heretic_settings: HereticSettings,
        settings: BaseModel | None = None,
    ) -> None:
        super().__init__(heretic_settings=heretic_settings, settings=settings)

    @abstractmethod
    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        """
        Sample parameters for a trial using the trial's `suggest_*` methods,
        collect them in an implementation-dependent parameters object, and
        return that object.
        """

    def prepare_study(self, study: Study, n_trials: int) -> None:
        """Optionally queue starting parameters before an optimization run."""

    @abstractmethod
    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        """
        Modify the model (obtainable via `ctx.get_model()`)
        according to the provided parameters.
        """

    @abstractmethod
    def reset_model(self, ctx: Context) -> None:
        """
        Reset the model (obtainable via `ctx.get_model()`),
        undoing any changes made by `modify_model`.
        """

    def render_trial_parameters(self, trial: Trial | FrozenTrial) -> dict[str, str]:
        """
        Transform the names and values of the modifier's parameters
        that are contained in the trial's user attributes into a form
        suitable for presentation.
        """
        return self.parameters_class.from_dict(
            trial.user_attrs["parameters"]
        ).to_presentation_dict()


@dataclass
class ModifierEntry:
    modifier: Modifier[Any]
    name: str
    config: ModifierConfig


def load_and_init_modifiers(
    settings: HereticSettings,
    model: Model,
) -> list[ModifierEntry]:
    """
    Load and instantiate all configured modifier plugins,
    then runs their initialization hooks.
    """
    modifier_configs = settings.modifiers
    if not modifier_configs:
        raise ValueError("No modifiers configured. Set 'modifiers' in config.toml")

    modifier_keys: set[str] = set()

    modifier_entries: list[ModifierEntry] = []

    # Resolve plugin classes from names and validate.
    for config in modifier_configs:
        modifier_cls = load_plugin(name=config.plugin, base_class=Modifier)
        modifier_cls.validate_contract()

        print(
            f"* Loaded: [bold]{modifier_cls.__name__}{' - ' + config.instance_name if config.instance_name else ''}[/bold]"
        )

        # Instantiate modifiers.
        instance_name = config.instance_name or None

        raw_settings = modifier_cls.get_settings_raw(
            settings.model_extra,
            "modifier",
            instance_name,
        )
        modifier_settings: BaseModel | None = modifier_cls.validate_settings(
            raw_settings
        )

        modifier = modifier_cls(
            heretic_settings=settings,
            settings=modifier_settings,
        )

        # External labeling key: ensures multiple instances can coexist.
        # Uses underscore to match the TOML namespace format (`modifier.<Class>_<instance>`).
        modifier_key = (
            modifier_cls.__name__
            if not instance_name
            else f"{modifier_cls.__name__}_{instance_name}"
        )
        if modifier_key in modifier_keys:
            raise ValueError(
                f"Duplicate modifier instance name: {modifier_key}. "
                "Give each instance a unique `instance_name`."
            )
        modifier_keys.add(modifier_key)

        modifier_instance_name = (
            f"{modifier.modifier_name} - {instance_name}"
            if instance_name
            else modifier.modifier_name
        )
        modifier_entries.append(
            ModifierEntry(
                modifier=modifier,
                config=config,
                name=modifier_instance_name,
            )
        )

    # Run modifier init hooks.
    ctx = Context(settings=settings, model=model)

    runtime = HookRuntime()
    for entry in modifier_entries:
        if entry.modifier.supports_hooks:
            entry.modifier.runtime = runtime
        elif len(modifier_entries) > 1:
            raise ValueError(
                f"{entry.name} must support activation hooks to join a stack"
            )
    for entry in modifier_entries:
        entry.modifier.init(ctx)

    return modifier_entries


def rotation_adapter_factors(
    weight: Tensor, basis: Tensor, rotation: Tensor
) -> tuple[Tensor, Tensor]:
    """Return LoRA A and B such that B A = Q (R - I) Q.T W."""

    basis = basis.to(device=weight.device, dtype=torch.float32)
    rotation = rotation.to(basis)
    identity = torch.eye(rotation.size(0), device=weight.device, dtype=basis.dtype)
    return basis.T @ weight.float(), basis @ (rotation - identity)


class ScopedTrial:
    """Qualify search dimensions for one configured modifier instance."""

    def __init__(self, trial: Trial, prefix: str):
        self.trial = trial
        self.prefix = prefix

    def __getattr__(self, name: str):
        attr = getattr(self.trial, name)
        if name.startswith("suggest_"):

            def suggest(name: str, *args, **kwargs):
                return attr(self.prefix + name, *args, **kwargs)

            return suggest
        return attr


class ModifierStack:
    def __init__(self, entries: list[ModifierEntry]):
        self.entries = entries
        self.runtime = entries[0].modifier.runtime
        self.modifier_name = " → ".join(entry.name for entry in entries)
        self.multiple = len(entries) > 1
        self.stages = {}
        for entry in entries:
            key = type(entry.modifier).__name__
            if entry.config.instance_name:
                key += "_" + entry.config.instance_name
            self.stages[key] = entry.modifier
            entry.modifier.trial_prefix = key + "." if self.multiple else ""

    def suggest(self, ctx: Context, trial: Trial) -> dict[str, Any]:
        result = {}
        for key, modifier in self.stages.items():
            scoped = (
                cast(Trial, ScopedTrial(trial, modifier.trial_prefix))
                if self.multiple
                else trial
            )
            params = modifier.suggest_parameters(ctx, scoped).to_dict()
            if not self.multiple:
                return params
            result[key] = params
        return result

    def render_trial_parameters(self, trial: Trial | FrozenTrial) -> dict[str, str]:
        if not self.multiple:
            return self.entries[0].modifier.render_trial_parameters(trial)
        result = {}
        for key, modifier in self.stages.items():
            params = modifier.parameters_class.from_dict(
                trial.user_attrs["parameters"][key]
            )
            result.update(
                {key + "." + k: v for k, v in params.to_presentation_dict().items()}
            )
        return result

    def prepare_study(self, study: Study, n_trials: int) -> None:
        for modifier in self.stages.values():
            modifier.prepare_study(study, n_trials)

    def apply(
        self, ctx: Context, params: dict[str, Any], *, materialize: bool = False
    ) -> None:
        model = ctx.get_model()
        if self.runtime is not None:
            self.runtime.clear()
            if model.needs_reload:
                model.reset_model()
            elif isinstance(model.model, PeftModel):
                model.model = model.model.unload()
        try:
            for key, modifier in self.stages.items():
                if self.runtime is None:
                    modifier.reset_model(ctx)
                data = params[key] if self.multiple else params
                modifier.modify_model(ctx, modifier.parameters_class.from_dict(data))
            if materialize and self.runtime is not None:
                selections = [m.adapter_layers for m in self.stages.values()]
                layers = (
                    None
                    if None in selections
                    else sorted(
                        {i for selected in selections if selected for i in selected}
                    )
                )
                self.runtime.materialize(
                    model, max(m.adapter_rank for m in self.stages.values()), layers
                )
        except BaseException:
            self.clear()
            raise

    def clear(self) -> None:
        if self.runtime is not None:
            self.runtime.clear()
