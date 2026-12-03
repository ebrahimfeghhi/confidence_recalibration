#!/usr/bin/env python
"""One data stream, many models: load each batch once, step every model that may train on it.

WHY. Each cache file is training data for 4 of 5 folds, and the arms differ only in a dropped
input column or in lam. Running them as separate processes re-reads the same 199 GB once per fold
per arm -- 5 folds x 4 arms is 20 passes over the data to do 20 trainings whose models are ~10k
parameters each. One stream reads the data once per epoch and steps every model whose training set
covers the records in hand, which is about 21 passes' worth of work instead of 100.

THE ONE THING THAT MUST BE EXACT. A batch holds up to --batch-groups blueprints from DIFFERENT
examples, so for any given fold some of those records are its held-out examples. Those records
must contribute EXACTLY ZERO gradient to that fold's model -- not a small amount, not a
down-weighted amount. This is enforced by masking records per model before the loss is formed,
never by weighting afterwards, and there is a test that checks the gradient is bitwise identical
to the gradient from a batch that never contained the held-out records at all.

THE COST, stated honestly: the folds stop being separate processes, so a crash takes all of them
rather than one; the effective batch size per model varies (about 4.8 of 6, since on average a
fifth of a batch's examples are held out for any given fold); and the per-model optimiser state
is only as independent as the masking is correct -- which is why the zero-gradient test is the
first thing in the file's test suite rather than an afterthought.

NOT LAUNCHED. Written on a branch for review; the sequential driver (cross_validate.py) is what
produced any results reported tonight.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import correction_head as CH                                            # noqa: E402


class Member:
    """One (fold, arm) pair: its own model, optimiser, calibration and held-out example set."""

    def __init__(self, name, held, spec, args, device):
        self.name = name
        self.held = set(held)
        self.spec = spec
        self.model = CH.CorrectionHead(spec.dim, args.hidden, args.vec_dim, args.layers,
                                       args.final_hidden, args.alpha,
                                       args.size_feature).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=args.lr,
                                    weight_decay=args.weight_decay)
        self.lam = args.lam
        self.hist = []

    def keep_mask(self, examples):
        """True for records this member may train on. Held-out examples are excluded ENTIRELY."""
        return torch.tensor([e not in self.held for e in examples], dtype=torch.bool)


def masked_losses(score, dockq, group, keep, lam, abs_form, huber_beta):
    """L_abs + lam * L_within over the KEPT records only.

    THE CENTRING IS RECOMPUTED ON THE KEPT RECORDS. Centring on all records and then dropping some
    would leak the held-out records' residuals into the group means of the ones that remain, which
    is exactly the leak the mask exists to prevent -- and it would be invisible, because the loss
    would still look like a loss.
    """
    if not bool(keep.any()):
        return None, None, None, 0
    s, d, g = score[keep], dockq[keep], group[keep]
    la = CH.abs_loss(s, d, abs_form, huber_beta)
    lw, n = CH.within_loss(s, d, g)
    return la + lam * lw, la.detach(), lw.detach(), n


def build_members(folds, arms, args, device):
    out = []
    for i, held in enumerate(folds):
        for arm_name, inputs in arms:
            spec = CH.FeatureSpec(inputs, args.bin_scheme, args.near_only,
                                  not args.no_direction_flag, dist_scale=args.dist_scale)
            out.append(Member(f"fold{i}:{arm_name}", held, spec, args, device))
    return out


# ----------------------------------------------------------------------------- self-tests
def test_held_out_records_contribute_exactly_zero_gradient():
    """THE TEST THE WHOLE DESIGN RESTS ON.

    Build one batch holding records from a member's training examples AND from its held-out
    examples. Step the member on it. Then build the batch that holds ONLY the training records and
    step a fresh, identically seeded member on that. The two gradients must be BITWISE equal.

    Bitwise, not close: a down-weighting bug, a mask applied after the mean, or centring computed
    before the mask would all leave the gradient merely similar, and "similar" is what a leak
    looks like from the outside.
    """
    torch.manual_seed(0)
    spec = CH.FeatureSpec(("s",), "none", direction_flag=False)
    args = argparse.Namespace(hidden=8, vec_dim=5, layers=1, final_hidden=0, alpha=1.0,
                              size_feature="log", lr=1e-3, weight_decay=0.0, lam=1.0)

    def fresh():
        torch.manual_seed(1234)
        return Member("m", {"HELD"}, spec, args, "cpu")

    n = 12
    ex = ["TRAIN"] * 8 + ["HELD"] * 4
    grp = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    torch.manual_seed(7)
    score_all = torch.randn(n, requires_grad=False)
    dockq = torch.rand(n)

    m1 = fresh()
    keep = m1.keep_mask(ex)
    sc1 = score_all.clone().requires_grad_(True)
    tot1, _, _, _ = masked_losses(sc1, dockq, grp, keep, m1.lam, "mse", 0.1)
    tot1.backward()
    g1 = sc1.grad.clone()

    m2 = fresh()
    sc2 = score_all[keep].clone().requires_grad_(True)
    tot2, _, _, _ = masked_losses(sc2, dockq[keep], grp[keep],
                                  torch.ones(int(keep.sum()), dtype=torch.bool),
                                  m2.lam, "mse", 0.1)
    tot2.backward()

    assert torch.equal(g1[~keep], torch.zeros(int((~keep).sum()))), \
        f"held-out records carry gradient: {g1[~keep]}"
    assert torch.equal(g1[keep], sc2.grad), \
        f"kept-record gradient differs from the held-out-free batch:\n{g1[keep]}\n{sc2.grad}"
    print("PASS  held-out records contribute exactly zero gradient (bitwise)")


def test_centring_is_recomputed_on_the_kept_records():
    """Centring before masking would leak held-out residuals into the kept records' group means.

    Constructed so the leak is unmissable: one group has 2 training and 2 held-out records, and the
    held-out pair has a wildly different residual, so a group mean that included them would be far
    from the kept pair's own mean.
    """
    spec = CH.FeatureSpec(("s",), "none", direction_flag=False)
    args = argparse.Namespace(hidden=8, vec_dim=5, layers=1, final_hidden=0, alpha=1.0,
                              size_feature="log", lr=1e-3, weight_decay=0.0, lam=1.0)
    m = Member("m", {"HELD"}, spec, args, "cpu")
    ex = ["TRAIN", "TRAIN", "HELD", "HELD"]
    grp = torch.tensor([0, 0, 0, 0])
    score = torch.tensor([0.10, 0.20, 9.00, -9.00])
    dockq = torch.tensor([0.00, 0.00, 0.00, 0.00])
    keep = m.keep_mask(ex)
    _, _, lw, n_g = masked_losses(score, dockq, grp, keep, 1.0, "mse", 0.1)
    # kept residuals 0.10, 0.20 -> mean 0.15 -> centred -0.05, +0.05 -> L_within = 0.0025
    assert abs(float(lw) - 0.0025) < 1e-9, f"expected 0.0025 from the kept pair alone, got {lw}"
    assert n_g == 1
    print("PASS  centring uses only the kept records")


def test_a_member_whose_examples_are_all_held_out_takes_no_step():
    spec = CH.FeatureSpec(("s",), "none", direction_flag=False)
    args = argparse.Namespace(hidden=8, vec_dim=5, layers=1, final_hidden=0, alpha=1.0,
                              size_feature="log", lr=1e-3, weight_decay=0.0, lam=1.0)
    m = Member("m", {"A", "B"}, spec, args, "cpu")
    keep = m.keep_mask(["A", "B", "A"])
    assert not bool(keep.any())
    out = masked_losses(torch.randn(3), torch.rand(3), torch.tensor([0, 0, 0]), keep, 1.0,
                        "mse", 0.1)
    assert out[0] is None, "a fully held-out batch must yield no loss, not a zero one"
    print("PASS  a fully held-out batch yields no step")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--note", default="not launched; see the module docstring")
    ap.parse_args()
    print(__doc__)
    test_held_out_records_contribute_exactly_zero_gradient()
    test_centring_is_recomputed_on_the_kept_records()
    test_a_member_whose_examples_are_all_held_out_takes_no_step()
    print("\nNOT LAUNCHED. A design under review; the sequential driver is cross_validate.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
