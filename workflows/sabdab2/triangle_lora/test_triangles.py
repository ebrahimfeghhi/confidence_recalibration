"""CPU checks for adapter gradients, coupled Adam, and checkpoint restores."""

from copy import deepcopy
import math
import unittest

import torch

from adapters import SHAPES, TriangleAdapters


class AdapterTests(unittest.TestCase):
    def initialize(self):
        layout = [(name, math.prod(shape)) for name, shape in SHAPES.items()]
        weights = torch.linspace(-.1, .1, sum(size for _, size in layout))
        return TriangleAdapters(weights, torch.zeros_like(weights), layout)

    def test_zero_b_and_chain_rule(self):
        arm = self.initialize()
        shipped = arm.effective.clone()
        arm.materialize()
        torch.testing.assert_close(arm.effective, shipped, atol=0, rtol=0)
        name, (a, b) = next(iter(arm.adapters.items()))
        probe = torch.randn_like(arm.base[name])
        arm.views[name][1].copy_(probe)
        arm.project_gradient()
        self.assertEqual(torch.count_nonzero(a.grad), 0)
        self.assertGreater(torch.count_nonzero(b.grad), 0)
        with torch.no_grad():
            b.copy_(torch.randn_like(b))
        target = ((arm.base[name] + a @ b) * probe).sum()
        expected = torch.autograd.grad(target, (a, b))
        arm.project_gradient()
        torch.testing.assert_close(a.grad, expected[0])
        torch.testing.assert_close(b.grad, expected[1])

    def test_restore_optimizer_and_frozen_bases(self):
        first = self.initialize()
        optimizer = first.optimizer()
        self.assertEqual(optimizer.defaults["weight_decay"], 1e-8)
        self.assertFalse(optimizer.defaults.get("decoupled_weight_decay", False))

        def update(arm, optim):
            arm.materialize()
            arm.gradient.fill_(.01)
            arm.project_gradient()
            optim.step()

        update(first, optimizer)
        restored = self.initialize()
        with torch.no_grad():
            for dst, src in zip(restored.parameters, first.parameters, strict=True):
                dst.copy_(src)
        restored_optimizer = restored.optimizer()
        restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
        update(first, optimizer)
        update(restored, restored_optimizer)
        for left, right in zip(first.parameters, restored.parameters, strict=True):
            torch.testing.assert_close(left, right, atol=0, rtol=0)
        for name in first.base:
            torch.testing.assert_close(first.base[name], restored.base[name], atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
