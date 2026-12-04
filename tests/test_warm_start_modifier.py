# SPDX-License-Identifier: AGPL-3.0-or-later

import math
import unittest

import optuna
import torch
from optuna.trial import TrialState

from heretic.config import InitOnlySettings
from heretic.modifiers.warm_start_modifier import (
    Settings,
    WarmStartModifier,
    anchor_prompts,
    fit_candidates,
)


class WarmStartTests(unittest.TestCase):
    def test_fits_scaled_rotation_and_ranks_layer_pairs(self):
        rng = torch.Generator().manual_seed(19)
        latent = torch.randn(500, 256, generator=rng, dtype=torch.float64)
        rotation, _ = torch.linalg.qr(
            torch.randn(256, 256, generator=rng, dtype=torch.float64)
        )
        donor = torch.nn.functional.pad(latent, (0, 2)) + 7
        recipient = torch.nn.functional.pad(2.5 * (latent @ rotation), (0, 1)) - 3
        unrelated = torch.randn(500, 257, generator=rng, dtype=torch.float64)

        matches = fit_candidates({4: donor}, {9: unrelated, 10: recipient}, limit=2)

        best = matches[0]
        self.assertEqual(best["recipient_layer"], 10)
        self.assertEqual(best["donor_layer"], 4)
        self.assertEqual(best["transform"].shape, (256, 256))
        self.assertAlmostEqual(best["scale"], 2.5, places=8)
        self.assertLess(best["error"], 1e-8)
        self.assertGreater(matches[1]["error"], 0.5)
        prediction = (donor.float() - best["donor_mean"]) @ best[
            "donor_components"
        ].T @ best["transform"] @ best["recipient_components"] + best["recipient_mean"]
        torch.testing.assert_close(prediction, recipient.float(), rtol=1e-4, atol=1e-5)

    def test_enqueues_ranked_layers_within_budget_and_resumes(self):
        modifier = WarmStartModifier(InitOnlySettings(model="local-test"), Settings())
        modifier.layers = [8, 5, 7]
        study = optuna.create_study()

        def objective(trial: optuna.Trial) -> float:
            return float(trial.suggest_categorical("procrustes_layer", modifier.layers))

        modifier.prepare_study(study, 2)
        modifier.prepare_study(study, 2)
        self.assertEqual(len(study.get_trials(states=(TrialState.WAITING,))), 2)
        study.optimize(objective, n_trials=1)

        modifier.prepare_study(study, 4)
        study.optimize(objective, n_trials=3)

        completed = study.get_trials(states=(TrialState.COMPLETE,))
        self.assertEqual(
            [t.params["procrustes_layer"] for t in completed[:3]], [8, 5, 7]
        )
        self.assertIn(completed[3].params["procrustes_layer"], modifier.layers)

    def test_default_anchors_are_distinct_and_repeatable(self):
        for count in (500, 800, 2000):
            prompts = anchor_prompts(count)
            self.assertEqual(len(set(prompts)), count)
            self.assertEqual(prompts, anchor_prompts(count))

    def test_uses_mapped_output_axes_to_initialize_lora_inputs(self):
        modifier = WarmStartModifier(InitOnlySettings(model="local-test"), Settings())
        modifier.axes = {4: torch.tensor([[0.0, 2.0]])}
        base_weight = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
        lora_a = torch.empty(2, 3)
        generator = torch.Generator().manual_seed(123)

        seeded = modifier.initialize_lora_a(lora_a, base_weight, 4, generator)

        torch.testing.assert_close(
            seeded[0], torch.tensor([0.0, 0.0, 1 / math.sqrt(3)])
        )
        random_a = torch.nn.init.kaiming_uniform_(
            torch.empty_like(lora_a),
            a=math.sqrt(5),
            generator=generator.manual_seed(123),
        )
        torch.testing.assert_close(seeded[1], random_a[1], rtol=0, atol=0)
