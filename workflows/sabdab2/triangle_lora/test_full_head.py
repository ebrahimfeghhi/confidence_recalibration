"""Check the full-head optimizer's coupled weight decay on CPU."""

import unittest

import torch

from adapters import FullHeadParameters


class FullHeadOptimizerTest(unittest.TestCase):
    def test_coupled_decay_and_peak_lr(self):
        weights = torch.nn.Parameter(torch.ones(4))
        gradient = torch.ones_like(weights)
        head = FullHeadParameters(weights, gradient, [("native", 4)])
        head.materialize()
        self.assertEqual(torch.count_nonzero(gradient), 0)
        head.project_gradient()
        optimizer = head.optimizer()
        self.assertIs(type(optimizer), torch.optim.Adam)
        self.assertEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertEqual(optimizer.defaults["betas"], (0.9, 0.95))
        self.assertEqual(optimizer.defaults["eps"], 1e-8)
        self.assertEqual(optimizer.defaults["weight_decay"], 1e-8)
        optimizer.step()
        torch.testing.assert_close(optimizer.state[weights]["exp_avg"], torch.full_like(weights, 1e-9),
                                   rtol=1e-6, atol=0)


if __name__ == "__main__":
    unittest.main()
