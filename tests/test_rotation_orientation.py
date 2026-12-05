import unittest

import torch
from torch import nn

from heretic.hooks import HookRuntime
from heretic.modifiers.subspace_rotation import fit_rotation


class RotationOrientationTests(unittest.TestCase):
    """Known-rotation check: fit_rotation(source, target) must move source outputs toward target."""

    def setUp(self):
        gen = torch.Generator().manual_seed(5)
        self.q = torch.linalg.qr(torch.randn(24, 16, generator=gen)).Q
        # Non-symmetric rotation (R != R^T), so forward and transposed differ.
        r = torch.linalg.qr(torch.randn(16, 16, generator=gen)).Q
        if torch.linalg.det(r) < 0:
            r[:, 0].neg_()
        self.r = r
        self.dense = torch.eye(24) + self.q @ (r - torch.eye(16)) @ self.q.T
        self.x = torch.randn(200, 24, generator=gen)
        self.y = self.x @ self.dense.T  # target = R applied to source (column vectors)
        self.gen = gen

    def dense_of(self, q, r):
        return torch.eye(q.shape[0]) + q @ (r - torch.eye(r.shape[0])) @ q.T

    def test_forward_fit_recovers_known_rotation(self):
        q, r = fit_rotation(self.x, self.y, 16)
        torch.testing.assert_close(self.dense_of(q, r), self.dense, atol=1e-4, rtol=1e-4)

    def test_swapped_arguments_give_inverse(self):
        q, r = fit_rotation(self.y, self.x, 16)
        torch.testing.assert_close(self.dense_of(q, r), self.dense.T, atol=1e-4, rtol=1e-4)
        self.assertGreater((self.dense - self.dense.T).abs().max().item(), 0.1)

    def test_hook_moves_source_projection_output_toward_target(self):
        q, r = fit_rotation(self.x, self.y, 16)
        layer = nn.Linear(9, 24, bias=False)
        inputs = torch.randn(30, 9, generator=self.gen)
        untouched = layer(inputs).detach()
        target = untouched @ self.dense.T
        runtime = HookRuntime()
        runtime.rotate(layer, q, r)
        hooked = layer(inputs).detach()
        runtime.clear()
        torch.testing.assert_close(hooked, target, atol=1e-4, rtol=1e-4)
        wrong = untouched @ self.dense
        self.assertLess((hooked - target).norm(), 1e-3 * (wrong - target).norm() + 1e-3)
        self.assertGreater((wrong - target).norm().item(), 1.0)


if __name__ == "__main__":
    unittest.main()
