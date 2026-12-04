import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import optuna
import torch
from optuna.trial import TrialState

from heretic.evaluator import Evaluator
from heretic.scorer import GatedMultiToken, GatedScore, GatedSettings, Score


class GatedTests(unittest.TestCase):
    def evaluate(self, agreement, lost, refusal):
        gate = Mock(spec=GatedMultiToken)
        gate.settings = GatedSettings()
        gate.agreement.return_value = agreement
        gate.get_score.return_value = GatedScore(0.2, "", "", 2, 3, 3, lost, 8)
        rate = Mock()
        rate.get_score.return_value = Score(refusal, "", "")
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.settings = Mock()
        evaluator.model = Mock()
        evaluator._scorer_entries = [
            SimpleNamespace(name="Refusals", scorer=rate),
            SimpleNamespace(name="Sequence KL", scorer=gate),
        ]
        evaluator.gates = evaluator._scorer_entries[1:]
        evaluator.baseline_scores = [
            ("Refusals", Score(0, "", "")),
            ("Sequence KL", Score(0, "", "")),
        ]
        study = optuna.create_study()
        study.optimize(
            lambda trial: evaluator.get_scores(trial)[1][1].value, n_trials=2
        )
        return study, gate, rate

    def test_fast_prune_skips_every_decoder(self):
        study, gate, rate = self.evaluate(0.5, 0, 0)
        self.assertTrue(all(t.state == TrialState.PRUNED for t in study.trials))
        gate.get_score.assert_not_called()
        rate.get_score.assert_not_called()

    def test_stop_depends_on_knowledge_loss_and_refusal_target(self):
        for lost, refusal, count, state in [
            (1, 0.1, 1, TrialState.PRUNED),
            (1, 0.2, 2, TrialState.PRUNED),
            (0, 0.1, 2, TrialState.COMPLETE),
        ]:
            with self.subTest(lost=lost, refusal=refusal):
                study, _, _ = self.evaluate(0.8, lost, refusal)
                self.assertEqual(len(study.trials), count)
                self.assertEqual(study.trials[0].state, state)
                self.assertEqual(
                    bool(study.user_attrs.get("gate_stop_reason")), count == 1
                )

    def test_sequence_compares_matching_prefixes_and_late_positions(self):
        class Decoder:
            device = "cpu"

            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(
                    logits=torch.nn.functional.one_hot(input_ids, 5).float()
                )

        model = SimpleNamespace(model=Decoder())
        ids = torch.tensor([[0, 1, 2, 3, 4]])
        baseline = GatedMultiToken.sequence_logprobs(model, ids, 2)
        self.assertEqual(baseline.argmax(-1).tolist(), [1, 2, 3])
        altered = baseline.clone()
        altered[-1] = altered[-1].roll(1)
        gate = GatedMultiToken(heretic_settings=Mock(), settings=GatedSettings())
        gate.references = [(ids, 2, baseline)]
        gate.probes = [Mock(), Mock()]
        gate.known = {0}
        gate.recall = Mock(return_value={1})
        gate.sequence_logprobs = Mock(return_value=altered)
        score = gate.get_score(Mock())
        expected = (baseline.exp() * (baseline - altered)).sum().item() / 3
        self.assertAlmostEqual(score.value, expected)
        self.assertGreater(score.value, 0)
        self.assertEqual(score.lost_facts, 1)
