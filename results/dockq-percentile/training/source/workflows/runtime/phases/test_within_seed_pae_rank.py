"""CPU regressions for per-token-pair PAE ranking."""

import unittest

import torch

from centred_pae import centred_from_capture, ranked_from_capture, within_seed_rank_loss


class WithinSeedRankingTests(unittest.TestCase):
    def setUp(self):
        self.true = torch.arange(8, dtype=torch.float32).reshape(8, 1, 1)
        self.valid = torch.ones((1, 1), dtype=torch.bool)

    def test_correct_order_beats_reversal_and_scale_keeps_the_loss(self):
        correct = within_seed_rank_loss(self.true, self.true, self.valid)
        reversed_order = within_seed_rank_loss(-self.true, self.true, self.valid)
        self.assertLess(correct.item(), reversed_order.item())
        torch.testing.assert_close(
            within_seed_rank_loss(self.true * 3 + 17, self.true, self.valid), correct
        )
        # Affine changes to the true gaps preserve the rank target.
        torch.testing.assert_close(
            within_seed_rank_loss(self.true, self.true**2 + 1, self.valid), correct
        )

    def test_constant_predictions_and_exact_reversal_get_a_gradient(self):
        for predicted in (torch.zeros_like(self.true), -self.true):
            predicted.requires_grad_()
            within_seed_rank_loss(predicted, self.true, self.valid).backward()
            self.assertTrue(torch.isfinite(predicted.grad).all())
            self.assertGreater(predicted.grad[0].item(), 0)
            self.assertLess(predicted.grad[-1].item(), 0)

    def test_ties_produce_zero_loss_and_zero_gradient(self):
        predicted = self.true.clone().requires_grad_()
        loss = within_seed_rank_loss(predicted, torch.ones_like(self.true), self.valid)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        torch.testing.assert_close(predicted.grad, torch.zeros_like(predicted))

    def test_valid_pair_mask_ignores_other_columns(self):
        predicted = torch.cat((self.true, -2 * self.true), dim=-1).requires_grad_()
        targets = self.true.expand_as(predicted)
        valid = torch.tensor([[True, False]])
        loss = within_seed_rank_loss(predicted, targets, valid)
        torch.testing.assert_close(loss, within_seed_rank_loss(self.true, self.true, self.valid))
        loss.backward()
        torch.testing.assert_close(predicted.grad[..., 1], torch.zeros_like(predicted[..., 1]))

    def test_joint_sibling_permutation_preserves_loss_and_gradient(self):
        order = torch.tensor([7, 2, 1, 3, 0, 6, 5, 4])
        predicted = torch.tensor([1.5, 0, 2, 5, 1, 4, 3, 6]).reshape_as(self.true)
        predicted.requires_grad_()
        permuted = predicted.detach()[order].requires_grad_()
        loss = within_seed_rank_loss(predicted, self.true, self.valid)
        shuffled = within_seed_rank_loss(permuted, self.true[order], self.valid)
        loss.backward()
        shuffled.backward()
        torch.testing.assert_close(shuffled, loss)
        torch.testing.assert_close(permuted.grad, predicted.grad[order])

    def test_capture_matches_centre_diagnostics_and_mask(self):
        generator = torch.Generator().manual_seed(0)
        logits = torch.randn(8, 2, 2, 64, generator=generator, requires_grad=True)
        centres = torch.arange(0.25, 32, 0.5)
        squared = self.true.square().expand(8, 1, 2)
        masks = torch.ones((8, 1, 2), dtype=torch.bool)
        masks[4, 0, 1] = False
        frames = torch.tensor([False, True])
        ranking, ranked_diag = ranked_from_capture(logits, squared, masks, frames, centres)
        _, centred_diag = centred_from_capture(logits, squared, masks, frames, centres)
        self.assertEqual(ranked_diag, centred_diag)
        self.assertEqual(ranked_diag["n_valid"], 1)
        ranking.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[:, 1, 0].abs().sum().item(), 0)
        torch.testing.assert_close(logits.grad[:, 0], torch.zeros_like(logits.grad[:, 0]))
        torch.testing.assert_close(logits.grad[:, :, 1], torch.zeros_like(logits.grad[:, :, 1]))


if __name__ == "__main__":
    unittest.main()
