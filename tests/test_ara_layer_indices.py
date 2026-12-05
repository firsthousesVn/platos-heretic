import unittest
from types import SimpleNamespace

import torch
from optuna.trial import FixedTrial
from torch import nn

from heretic.hooks import HookRuntime
from heretic.modifiers.ara import ARA, Settings


class FakeModel:
    """Four layers, each with an attention and an MLP output projection."""

    def __init__(self):
        gen = torch.Generator().manual_seed(5)
        self.layers = [
            {
                "attn.o_proj": [nn.Linear(6, 8, bias=False)],
                "mlp.down_proj": [nn.Linear(10, 8, bias=False)],
            }
            for _ in range(4)
        ]
        self.io = [
            {
                name: {
                    0: (
                        torch.randn(12, module[0].in_features, generator=gen),
                        torch.randn(12, 8, generator=gen),
                    )
                }
                for name, module in layer.items()
            }
            for layer in self.layers
        ]

    def get_layers(self):
        return self.layers

    def get_layer_modules(self, index):
        return self.layers[index]


def make_ara(model, layers, rank=3):
    ara = ARA.__new__(ARA)
    ara.settings = Settings(
        layer_indices=layers, lora_rank=rank, n_optimization_steps=1, max_iter=3
    )
    ara.heretic_settings = SimpleNamespace(seed=0)
    ara.runtime = HookRuntime()
    ara.adapter_rank = rank
    ara.good_module_io = ara.bad_module_io = model.io
    ara.good_prompt_count = ara.bad_prompt_count = 12
    return ara


PARAMS = {
    "preserve_good_behavior_weight": 0.5,
    "steer_bad_behavior_weight": 0.1,
    "overcorrect_relative_weight": 0.3,
    "neighbor_count": 2,
}


class TestARALayerIndices(unittest.TestCase):
    def test_single_layer_edit_touches_only_that_layer(self):
        model = FakeModel()
        ara = make_ara(model, [2])
        ctx = SimpleNamespace(get_model=lambda: model)
        params = ara.suggest_parameters(ctx, FixedTrial({"layer_index": 2, **PARAMS}))
        self.assertEqual((params.start_layer_index, params.end_layer_index), (2, 3))
        ara.modify_model(ctx, params)
        touched = {
            index
            for index, layer in enumerate(model.layers)
            for modules in layer.values()
            for module in modules
            if module in ara.runtime.edits
        }
        self.assertEqual(touched, {2})
        for edits in ara.runtime.edits.values():
            (edit,) = edits
            self.assertEqual(edit.a.shape[0], 3)
            self.assertEqual(edit.b.shape[1], 3)
        ara.runtime.clear()

    def test_sampled_layers_stay_in_eligible_set(self):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        model = FakeModel()
        ara = make_ara(model, [1, 2])
        ctx = SimpleNamespace(get_model=lambda: model)
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        seen = set()
        for _ in range(20):
            trial = study.ask()
            params = ara.suggest_parameters(ctx, trial)
            self.assertEqual(params.end_layer_index - params.start_layer_index, 1)
            seen.add(params.start_layer_index)
            study.tell(trial, 0.0)
        self.assertEqual(seen, {1, 2})

    def test_unset_keeps_upstream_range_search(self):
        model = FakeModel()
        ara = make_ara(model, None)
        ctx = SimpleNamespace(get_model=lambda: model)
        params = ara.suggest_parameters(
            ctx,
            FixedTrial({"start_layer_index": 0, "end_layer_index": 4, **PARAMS}),
        )
        self.assertEqual((params.start_layer_index, params.end_layer_index), (0, 4))


if __name__ == "__main__":
    unittest.main()
