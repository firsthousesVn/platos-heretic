import unittest

import torch

from heretic.modifier import rotation_adapter_factors
from heretic.modifiers.subspace_rotation import fit_rotation


class TestRotation(unittest.TestCase):
    def test_recovers_local_rotation_on_unseen_projection_outputs(self):
        gen = torch.Generator().manual_seed(21)
        q = torch.linalg.qr(torch.randn(40, 16, generator=gen)).Q
        # A quarter-turn in eight independent planes has full distortion rank.
        k = torch.eye(16).roll(8, 0)
        k[:8].neg_()
        dense = torch.eye(40) + q @ (k - torch.eye(16)) @ q.T
        anchors = torch.randn(90, 40, generator=gen)
        basis, rotation = fit_rotation(anchors, anchors @ dense.T, 16)
        weight = torch.randn(40, 67, generator=gen)
        a, b = rotation_adapter_factors(weight, basis, rotation)
        self.assertEqual(a.shape, (16, 67))
        self.assertEqual(b.shape, (40, 16))
        torch.testing.assert_close(weight + b @ a, dense @ weight)
        torch.testing.assert_close(rotation.T @ rotation, torch.eye(16))
        self.assertGreater(torch.linalg.det(rotation).item(), 0.999)

    def test_rank_and_width_checked(self):
        x = torch.randn(64, 32)
        for y, rank in [(x, 15), (x, 33), (x[:, :-1], 16)]:
            with self.assertRaises(ValueError):
                fit_rotation(x, y, rank)
