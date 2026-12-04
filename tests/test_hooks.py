import unittest

import torch
import torch.nn.functional as F
from torch import nn

from heretic.hooks import AddAdapter, HookRuntime


class HookTests(unittest.TestCase):
    def test_ordered_rotation_export_and_reset(self):
        rng = torch.Generator().manual_seed(31)

        def rand(*shape):
            return torch.randn(*shape, generator=rng)

        layer = nn.Linear(13, 11)
        original = {k: v.clone() for k, v in layer.state_dict().items()}
        x = rand(2, 5, 13)
        base = layer(x)
        a1, b1 = rand(3, 13), rand(11, 3)
        a2, b2 = rand(2, 13), rand(11, 2)
        q = torch.linalg.qr(rand(11, 4)).Q
        r = torch.linalg.qr(rand(4, 4)).Q
        runtime = HookRuntime()
        runtime.add(layer, AddAdapter(a1, b1))
        runtime.rotate(layer, q, r)
        runtime.add(layer, AddAdapter(a2, b2))
        rotation = torch.eye(11) + q @ (r - torch.eye(4)) @ q.T
        expected = rotation @ (layer.weight + b1 @ a1) + b2 @ a2
        torch.testing.assert_close(layer(x), F.linear(x, expected, layer.bias))
        a, b = runtime.factors(layer)
        torch.testing.assert_close(layer.weight + b @ a, expected)
        for key, param in layer.state_dict().items():
            self.assertTrue(torch.equal(param, original[key]))
        runtime.clear()
        self.assertTrue(torch.equal(layer(x), base))
