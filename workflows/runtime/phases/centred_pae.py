"""Centred PAE: supervise how aligned error VARIES across sibling diffusion poses.

WHAT IT IS. The stock PAE loss asks "how wrong is this token pair in this pose", pose by pose. A
head can score well on that and still rank a blueprint's siblings badly, because an error term
shared by all siblings -- the trunk's own uncertainty about a region -- dominates the absolute
number and carries no information about which pose is better. Subtracting the per-entry mean over
the K siblings removes exactly that shared term from both prediction and target, leaving the part
that differs pose to pose. That residual is what pose selection reads.

    pred[k,i,j] = sum_m softmax(logits[k,i,j,:])[m] * bin_centres[m]
    true[k,i,j] = min(sqrt(squared_aligned_error[k,i,j]), bin_centres[-1])
    centred     = mean over valid entries of ((pred - pred.mean_k) - (true - true.mean_k))**2

Equivalently it is the mean squared discrepancy in every pairwise difference between sibling
errors, up to a factor 1/K^2. Two consequences worth keeping in mind: a per-entry constant shared
by all poses cancels exactly, and a pose-INDEPENDENT head cannot reduce it below the target's own
variance, so a flat predictor cannot win.

WHY THE TARGET IS CONTINUOUS AND DETACHED. The stock loss discretises the error into 64 bins and
pays cross-entropy; here the quantity being differenced has to be the error itself, since the bin
index is not linear in error and differences of indices are not differences of angstroms. So this
reuses `PAELoss.calculate_label`'s continuous squared error and takes its square root. The cap is
the CENTRE of the final bin (31.75 A), not its outer edge (32.0), because the prediction is an
expectation over bin centres and therefore cannot exceed 31.75 -- capping at 32.0 would ask the
head for a value it has no way to express and put a floor under the loss.

THE VALID DOMAIN IS AN INTERSECTION, AND IT IS NOT TRIVIAL. Each pose in a blueprint carries its
OWN permutation-aligned labels: label_coordinate is [30, N_atom, 3] and copy_arrangement varies by
pose, so coordinate_mask -- and with it the frame/token validity -- genuinely differs between
siblings. Centring across poses is only meaningful where every sibling is valid, so the domain is
the intersection across all K. Entries are SELECTED by that mask, never zeroed and then averaged:
zeroing would divide by a denominator full of entries the loss cannot see, which shrinks the loss
toward zero as validity falls and makes lambda mean different things on different blueprints.

PRECISION. The softmax, the expectation and the centring run in fp32 even under autocast. The
differences being measured are small relative to the absolute error, and in bf16 the subtraction
of two nearby expectations loses most of its significant bits.

The predicted mean is NOT detached: the head is meant to learn that moving one sibling's prediction
moves the group mean. Only the target is detached.
"""
from __future__ import annotations

import torch

PAE_MIN_BIN = 0.0
PAE_MAX_BIN = 32.0
PAE_NO_BINS = 64


def pae_bin_centres(device=None, dtype=torch.float32) -> torch.Tensor:
    """The bin centres the inference path uses for expected PAE, 0.25 .. 31.75 A."""
    from protenix.model.sample_confidence import get_bin_centers
    c = get_bin_centers(PAE_MIN_BIN, PAE_MAX_BIN, PAE_NO_BINS)
    return c.to(device=device, dtype=dtype)


def expected_pae(logits: torch.Tensor, centres: torch.Tensor,
                 chunk_elems: int = 1 << 28) -> torch.Tensor:
    """[..., M] logits -> [...] expected aligned error, in fp32 regardless of autocast.

    CHUNKED OVER THE LEADING DIM, and EXACT: the softmax is over the last axis and the contraction
    with `centres` reduces that same axis, so no entry of the result depends on any other slice.
    Slicing changes the peak allocation, never a number.

    It is chunked because training only ever reached this with a group of 8 CROPPED poses, where
    the fp32 softmax is small. The 30-pose uncropped diagnostic asks for [30, F, T, 64] in fp32 in
    one piece -- a 16-19 GiB single allocation that OOM'd a 95 GiB card. Autograd is preserved:
    the slices are concatenated, not written into a preallocated buffer in place.
    """
    if logits.dim() < 2 or logits.shape[0] <= 1 or logits.numel() <= chunk_elems:
        p = torch.softmax(logits.float(), dim=-1)
        return (p * centres.to(p.dtype)).sum(dim=-1)
    per = max(1, int(logits.numel() // logits.shape[0]))
    step = max(1, int(chunk_elems // per))
    out = []
    for i in range(0, int(logits.shape[0]), step):
        q = torch.softmax(logits[i:i + step].float(), dim=-1)
        out.append((q * centres.to(q.dtype)).sum(dim=-1))
        del q
    return torch.cat(out, dim=0)


def common_valid_mask(masks: torch.Tensor) -> torch.Tensor:
    """[K, F, T] per-sibling validity -> [F, T] entries valid in EVERY sibling."""
    return masks.bool().all(dim=0)


def true_centred_target(squared_pae: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """[K, F, T] squared error -> capped, detached error in angstroms."""
    cap = centres[-1]
    return torch.sqrt(squared_pae.float().clamp_min(0.0)).clamp(max=cap).detach()


def centred_pae_loss(
    logits: torch.Tensor,
    squared_pae: torch.Tensor,
    valid: torch.Tensor,
    centres: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Centred PAE over one sibling group.

    Args:
        logits:      [K, F, T, M] confidence-head PAE logits for the K siblings.
        squared_pae: [K, F, T] continuous squared aligned error from PAELoss.calculate_label.
        valid:       [F, T] bool, entries valid in every sibling (see common_valid_mask).
        centres:     [M] PAE bin centres.

    Returns:
        (loss, diagnostics). `loss` is a scalar in A^2; it is a 0-d tensor requiring grad when
        logits do. Diagnostics are detached floats for logging, including the across-pose SDs and
        the Pearson correlation of centred prediction against centred target, which is the
        quantity that says whether the head tracks sibling variation at all.
    """
    if logits.dim() != 4:
        raise ValueError(f"logits must be [K, F, T, M], got {tuple(logits.shape)}")
    if squared_pae.shape != logits.shape[:3]:
        raise ValueError(f"squared_pae {tuple(squared_pae.shape)} does not match logits "
                         f"{tuple(logits.shape[:3])}")
    if valid.shape != logits.shape[1:3]:
        raise ValueError(f"valid {tuple(valid.shape)} does not match [F, T] "
                         f"{tuple(logits.shape[1:3])}")

    pred = expected_pae(logits, centres)
    true = true_centred_target(squared_pae, centres)
    return centred_from_expected(pred, true, valid)


def centred_from_expected(pred, true, valid):
    """Reduce a whole sibling group after its expected PAE maps have been computed."""
    if pred.shape != true.shape or pred.ndim != 3 or pred.shape[1:] != valid.shape:
        raise ValueError("Expected matched [pose, frame, token] maps and a [frame, token] mask")
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise ValueError("no entries are valid in every sibling; refuse this group")

    pred_c = pred - pred.mean(dim=0, keepdim=True)
    true_c = true - true.mean(dim=0, keepdim=True)

    pv = pred_c[:, valid]                                    # [K, n_valid]
    tv = true_c[:, valid]
    loss = ((pv - tv) ** 2).mean()

    with torch.no_grad():
        p_sd = pred[:, valid].std(dim=0, unbiased=False).mean()
        t_sd = true[:, valid].std(dim=0, unbiased=False).mean()
        a, b = pv.reshape(-1), tv.reshape(-1)
        a = a - a.mean()
        b = b - b.mean()
        den = a.norm() * b.norm()
        # UNDEFINED IS REPORTED, NOT PAPERED OVER WITH AN EPSILON: a constant prediction or a
        # constant target makes the correlation undefined, and that is a finding about the head.
        corr = float((a @ b) / den) if float(den) > 0 else float("nan")
        # R^2 = 1 - SSres/SStot, NOT corr^2. `loss` already IS SSres/N over the valid entries and
        # tv is centred across poses by construction, so (tv**2).mean() is SStot/N and the ratio
        # needs nothing new computed. The scale-free corr^2 cannot see under-dispersion, which is
        # the whole point of reporting sd_ratio beside it: a head predicting the right pattern at a
        # tenth of the amplitude scores corr^2 near 1 and this near 0, and this is the honest one.
        # It goes NEGATIVE when the prediction is worse than predicting no variation at all, and
        # that is reported rather than clamped.
        _sstot = float((tv ** 2).mean())
        r2 = float(1.0 - float(loss) / _sstot) if _sstot > 0 else float("nan")
        diag = {
            "centred_pae": float(loss),
            "n_valid": n_valid,
            "valid_frac": n_valid / float(valid.numel()),
            "pred_sd_across_poses": float(p_sd),
            "true_sd_across_poses": float(t_sd),
            "sd_ratio": float(p_sd / t_sd) if float(t_sd) > 0 else float("nan"),
            "centred_corr": corr,
            "centred_r2": r2,
        }
    return loss, diag


def centred_from_capture(logits, squared_pae, pair_mask, has_frame, centres):
    """The centred term for one batched sibling group, from the target the standard term used.

    TAKES THE LABEL, DOES NOT RECOMPUTE IT. calculate_label does the frame alignment and the
    permutation choice, and phase_k_train already captures its output through the _masked_calc
    hook, which says why: "recomputing it in the pose loop would be a second alignment of the same
    pose and a second chance for the two to disagree." The two terms of this objective must agree
    about the target exactly -- a centred term built on its own alignment could be centring one
    permutation against another -- so the caller hands both tensors in and this function owns
    neither.

    THE SAME pair_mask THE STANDARD TERM REDUCES OVER, after any scored-pair restriction and row
    weighting the arm applies. Taking the raw geometric mask instead would put the two terms on
    different domains, so the centred term would be pulling on pairs the standard one does not
    score.

    Shapes follow PAELoss: logits [..., K, N_token, N_token, no_bins] straight from the head,
    squared_pae [K, N_frame, N_token], pair_mask [K, N_frame, N_token] per sibling or
    [N_frame, N_token] shared. has_frame [N_token] selects the ROW axis, as PAELoss.forward does
    with logits[..., has_frame, :, :]: rows are tokens with a valid frame, not all tokens.
    """
    hf = has_frame.bool()
    lg = logits[..., hf, :, :]
    pm = pair_mask > 0 if not pair_mask.dtype == torch.bool else pair_mask
    valid = pm if pm.dim() == 2 else common_valid_mask(pm)
    return centred_pae_loss(lg, squared_pae, valid, centres)
