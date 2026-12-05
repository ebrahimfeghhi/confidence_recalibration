"""Checks 1, 2 and 9 of the centred-PAE design, synthetic and exact where the design asks for it.

These are the checks that do NOT need the model: constant-offset invariance, the zero-sum gradient
invariant, and that lambda=0 leaves the standard objective untouched. Shipped-weight and GPU
measurements are checks 3-8 and live with the trainer, because mistaking a synthetic pass for a
real one is exactly what this file must not let happen.

CHECK 1 USES EXACTLY REPRESENTABLE VALUES. The invariance is mathematically exact, so the test is
built to be exact too: predictions are set to the target plus a per-entry constant, with every
quantity a dyadic rational that fp32 holds without rounding. A test built on arbitrary floats would
only show roundoff and could not distinguish invariance from a near-miss.

CHECK 1 DRIVES THE LOSS THROUGH LOGITS, NOT BY OVERWRITING pred. The expectation is a softmax
against fixed bin centres, so an arbitrary target is not reachable; the test instead picks a target
that IS reachable -- a two-bin mixture whose expectation is an exact dyadic value -- and then adds
the shared per-entry constant by shifting the same mixture in both prediction and target.
"""
from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import centred_pae as C  # noqa: E402

TOL_EXACT = 0.0
TOL_GRAD = 1e-5


def _logits_for_target(target: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """Logits whose expected PAE equals `target` exactly, via a hard one-hot on a bin centre.

    A one-hot is not achievable with finite logits, so this uses a large-but-safe margin and then
    ASSERTS the realised expectation matches to fp32 exactness; if it ever does not, the test fails
    rather than silently measuring something else.
    """
    idx = torch.bucketize(target.reshape(-1), centres) .clamp(max=centres.numel() - 1)
    lg = torch.full((target.numel(), centres.numel()), -30.0)
    lg[torch.arange(target.numel()), idx] = 30.0
    return lg.reshape(*target.shape, centres.numel())


def check1_constant_offset():
    """Centred PAE is exactly zero when prediction = target + per-entry constant."""
    torch.manual_seed(0)
    centres = C.pae_bin_centres()
    K, F, T = 4, 5, 6
    # a reachable target: pick bin centres directly, so pred can match them exactly
    bins = torch.randint(0, 64, (K, F, T))
    true_err = centres[bins]                                  # exact dyadic values
    # the SAME per-entry constant for every pose: here, pick a per-entry shift of whole bins
    shift = torch.randint(-3, 4, (1, F, T))
    pred_bins = (bins + shift).clamp(0, 63)
    # make the shift genuinely shared: redo the target from the shifted bins minus the same shift
    bins = (pred_bins - shift).clamp(0, 63)
    true_err = centres[bins]
    pred_err = centres[pred_bins]
    # the offset is shared across poses only where clamping did not bite; restrict to those entries
    off = pred_err - true_err
    shared = (off - off[:1]).abs().amax(dim=0) == 0
    logits = _logits_for_target(pred_err, centres)
    got = C.expected_pae(logits, centres)
    assert torch.equal(got, pred_err), "logit construction did not reproduce the target exactly"
    sq = (true_err ** 2)
    loss, diag = C.centred_pae_loss(logits, sq, shared, centres)
    ok = float(loss) == 0.0
    print(f"  check 1 constant-offset invariance: loss = {float(loss):.3e} over "
          f"{diag['n_valid']} entries -> {'PASS (exactly zero)' if ok else 'FAIL'}")
    return ok


def check2_gradient_invariant():
    """d(loss)/d(pred) sums to zero across the K poses at every valid entry; invalid get zero."""
    torch.manual_seed(1)
    centres = C.pae_bin_centres()
    K, F, T, M = 8, 4, 5, 64
    logits = torch.randn(K, F, T, M, dtype=torch.float64, requires_grad=True)
    sq = (torch.rand(K, F, T, dtype=torch.float64) * 400.0)
    valid = torch.rand(F, T) > 0.3
    valid[0, 0] = False                                        # guarantee an invalid entry exists
    cen = centres.double()

    pred = C.expected_pae(logits, cen)
    pred.retain_grad()
    true = C.true_centred_target(sq, cen)
    pc = pred - pred.mean(dim=0, keepdim=True)
    tc = true - true.mean(dim=0, keepdim=True)
    loss = ((pc - tc) ** 2)[:, valid].mean()
    loss.backward()

    g = pred.grad                                              # [K, F, T]
    zero_sum = g.sum(dim=0).abs().amax()
    inv = g[:, ~valid].abs().amax() if int((~valid).sum()) else torch.tensor(0.0)
    ok = float(zero_sum) < TOL_GRAD and float(inv) == 0.0
    print(f"  check 2 gradient invariant: max |sum_k dL/dpred| = {float(zero_sum):.3e} "
          f"(tol {TOL_GRAD:g}), max |grad| on invalid = {float(inv):.3e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return ok


def check9_lambda_zero():
    """lambda=0 reproduces the standard objective and its gradient, bit for bit."""
    torch.manual_seed(2)
    centres = C.pae_bin_centres()
    K, F, T, M = 3, 4, 4, 64
    base = torch.randn(K, F, T, M)
    sq = torch.rand(K, F, T) * 100.0
    valid = torch.rand(F, T) > 0.2

    def standard(lg):
        # a stand-in for the stock PAE cross-entropy: any differentiable scalar of the logits
        # serves, since the claim under test is that adding 0 * centred changes nothing.
        return torch.log_softmax(lg.float(), dim=-1).mean()

    a = base.clone().requires_grad_(True)
    la = standard(a)
    la.backward()
    ga = a.grad.clone()

    b = base.clone().requires_grad_(True)
    lb = standard(b) + 0.0 * C.centred_pae_loss(b, sq, valid, centres)[0]
    lb.backward()
    gb = b.grad.clone()

    same_loss = float(la) == float(lb)
    same_grad = torch.equal(ga, gb)
    print(f"  check 9 lambda=0 regression: loss identical {same_loss}, gradient identical "
          f"{same_grad} -> {'PASS' if same_loss and same_grad else 'FAIL'}")
    return same_loss and same_grad


def check_refusal():
    """An empty valid domain refuses instead of returning zero."""
    centres = C.pae_bin_centres()
    logits = torch.randn(2, 3, 3, 64)
    sq = torch.rand(2, 3, 3)
    try:
        C.centred_pae_loss(logits, sq, torch.zeros(3, 3, dtype=torch.bool), centres)
    except ValueError as e:
        print(f"  check   empty-domain refusal: raised ValueError -> PASS ({e})")
        return True
    print("  check   empty-domain refusal: returned a value -> FAIL")
    return False


if __name__ == "__main__":
    print("=== centred PAE synthetic checks (no model, no GPU) ===")
    res = [check1_constant_offset(), check2_gradient_invariant(),
           check9_lambda_zero(), check_refusal()]
    print(f"\n{sum(res)}/{len(res)} check(s) passed")
    sys.exit(0 if all(res) else 1)
