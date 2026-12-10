#!/usr/bin/env python
"""Unit tests for the correction head. RUNNABLE WITHOUT THE CACHE -- synthetic tensors throughout.

Run:  /home/ebrahim/Protenix/.venv/bin/python -I paper_v2/test_correction_head.py

The five properties the brief asks to be pinned down:
  1. zero-init gives EXACTLY the frozen score,
  2. the head is permutation-invariant over pairs,
  3. the pairwise loss sign is right -- ranking the worse candidate higher costs more,
  4. bin merging preserves total probability,
  5. the frozen score reproduced from the stored bins matches the stored ipTM to tolerance.

Plus the regressions that would otherwise be found by a wasted training run: that each --inputs
ablation CHANGES the input width and still runs end to end, that --near-only actually zeroes
something, that the gap weighting does not degenerate into a threshold, and that the structure
split never puts one structure on both sides. A test that only asserts "it runs" is not a test.

A sixth test runs the real-cache round trip when the cache is present and SKIPS when it is not, so
the file is honest on a machine without 199 GB of npz and still checks the real thing on this one.
"""
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import correction_head as CH  # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "extra_training", "training", "fold", "pae_cache_probe50")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------

def synth_block(n_pose, R, C, B=64, seed=0):
    """Plausible PAE distributions: a peak at a random bin, softmaxed, so rows differ."""
    g = torch.Generator().manual_seed(seed)
    c = torch.arange(B, dtype=torch.float32)
    peak = torch.rand(n_pose, R, C, 1, generator=g) * 40.0
    width = 1.0 + torch.rand(n_pose, R, C, 1, generator=g) * 6.0
    logits = -((c - peak) ** 2) / (2 * width ** 2)
    return torch.softmax(logits, dim=-1)


def make_model(spec, **kw):
    torch.manual_seed(0)
    return CH.CorrectionHead(spec.dim, hidden=kw.pop("hidden", 16), vec_dim=kw.pop("vec_dim", 8),
                             **kw)


def synth_record(spec, n_pose=4, R=5, C=3, seed=0):
    ab = synth_block(n_pose, R, C, seed=seed)
    ag = synth_block(n_pose, C, R, seed=seed + 1)
    npt = R + C
    w = CH.tm_weights(npt)
    ctr = CH.bin_centers()
    merge = CH.merge_matrix(spec.bin_scheme) if "bins" in spec.inputs else None
    f = torch.cat([CH.build_pair_features(ab, w, ctr, merge, spec, 0),
                   CH.build_pair_features(ag, w, ctr, merge, spec, 1)], dim=1)
    frozen = CH.frozen_iptm_from_bins(ab, ag, npt)
    size = torch.tensor([float(R), float(C)]).expand(n_pose, 2).contiguous()
    return f, frozen, size


# ---------------------------------------------------------------------------------------------
# 1. zero-init reproduces the frozen score EXACTLY
# ---------------------------------------------------------------------------------------------

def test_zero_init_is_exactly_frozen():
    for final_hidden in (0, 8):
        for size_feature in ("log", "raw"):
            spec = CH.FeatureSpec(("summaries", "bins"), "none")
            f, frozen, size = synth_record(spec)
            m = make_model(spec, final_hidden=final_hidden, size_feature=size_feature)
            with torch.no_grad():
                corr = m.correction(f, frozen, size)
                out = m(f, frozen, size)
            assert torch.all(corr == 0), f"correction not exactly zero: {corr}"
            # bitwise identity, not allclose: frozen + 0.0 must be the same float.
            assert torch.equal(out, frozen), f"{out} != {frozen}"
    # and the zeroing must not have killed learning: the first step has to move the correction.
    spec = CH.FeatureSpec(("summaries", "bins"), "none")
    f, frozen, size = synth_record(spec)
    m = make_model(spec)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    target = torch.tensor([0.9, 0.1, 0.5, 0.3])
    for _ in range(5):
        opt.zero_grad()
        CH.abs_loss(m(f, frozen, size), target, "mse").backward()
        opt.step()
    with torch.no_grad():
        moved = m.correction(f, frozen, size)
    assert torch.any(moved != 0), "zero-init froze the head permanently; nothing learns"


# ---------------------------------------------------------------------------------------------
# 2. permutation invariance over the pair axis
# ---------------------------------------------------------------------------------------------

def test_permutation_invariant_over_pairs():
    spec = CH.FeatureSpec(("summaries", "bins"), "optimal32")
    f, frozen, size = synth_record(spec, n_pose=3, R=6, C=4)
    m = make_model(spec)
    # a non-trivial head: with the final layer zeroed every output is 0 and the test is vacuous.
    with torch.no_grad():
        last = m.final if isinstance(m.final, torch.nn.Linear) else m.final[-1]
        last.weight.normal_(0, 0.5)
        last.bias.normal_(0, 0.5)
        a = m(f, frozen, size)
        assert torch.any(a != frozen), "test is vacuous: the head is still the identity"
        perm = torch.randperm(f.shape[1])
        b = m(f[:, perm], frozen, size)
    assert torch.allclose(a, b, atol=1e-6), f"not permutation invariant: {(a - b).abs().max()}"
    # the streaming eval pool must agree with the one-shot pool, and also be order independent.
    with torch.no_grad():
        c = m(f, frozen, size, chunk=3)
        d = m(f[:, perm], frozen, size, chunk=3)
    assert torch.allclose(a, c, atol=1e-5), f"chunked pool differs: {(a - c).abs().max()}"
    assert torch.allclose(c, d, atol=1e-5), "chunked pool is order dependent"


def test_pair_mask_excludes_padding():
    """Padding a group to a longer pair axis must not change its score."""
    spec = CH.FeatureSpec(("summaries",), "none")
    f, frozen, size = synth_record(spec, n_pose=2, R=4, C=3)
    m = make_model(spec)
    with torch.no_grad():
        last = m.final if isinstance(m.final, torch.nn.Linear) else m.final[-1]
        last.weight.normal_(0, 0.5)
        p = f.shape[1]
        pad = torch.cat([f, torch.randn(f.shape[0], 7, f.shape[2])], dim=1)
        mask = torch.zeros(f.shape[0], p + 7, dtype=torch.bool)
        mask[:, :p] = True
        a = m(f, frozen, size)
        b = m(pad, frozen, size, mask)
        c = m(pad, frozen, size, mask, chunk=4)
    assert torch.allclose(a, b, atol=1e-6), f"padding leaked: {(a - b).abs().max()}"
    assert torch.allclose(a, c, atol=1e-5), f"padding leaked in chunked pool: {(a-c).abs().max()}"


# ---------------------------------------------------------------------------------------------
# 3. the pairwise loss has the right sign
# ---------------------------------------------------------------------------------------------

def test_rank_loss_sign():
    dockq = torch.tensor([0.80, 0.20])
    group = torch.tensor([0, 0])
    right = torch.tensor([0.9, 0.1])     # better candidate scored higher
    wrong = torch.tensor([0.1, 0.9])     # worse candidate scored higher
    tie = torch.tensor([0.5, 0.5])
    for form in ("logistic", "margin"):
        lr, n = CH.rank_loss(right, dockq, group, form)
        lw, _ = CH.rank_loss(wrong, dockq, group, form)
        lt, _ = CH.rank_loss(tie, dockq, group, form)
        assert n == 1, f"{form}: expected 1 within-seed pair, got {n}"
        assert lw > lt > lr, f"{form}: wrong {lw} should exceed tie {lt} should exceed right {lr}"
        assert lr >= 0 and lw >= 0
    # the label order must not matter: swapping both rows is the same comparison.
    a, _ = CH.rank_loss(wrong, dockq, group, "logistic")
    b, _ = CH.rank_loss(wrong.flip(0), dockq.flip(0), group, "logistic")
    assert torch.allclose(a, b), "rank loss depends on candidate order within the seed"
    # the gradient must push the better candidate's score UP.
    s = torch.tensor([0.1, 0.9], requires_grad=True)
    CH.rank_loss(s, dockq, group, "logistic")[0].backward()
    assert s.grad[0] < 0 < s.grad[1], f"gradient points the wrong way: {s.grad}"


def test_rank_loss_only_within_seed():
    dockq = torch.tensor([0.9, 0.1, 0.9, 0.1])
    same = torch.tensor([0, 0, 0, 0])
    apart = torch.tensor([0, 1, 2, 3])
    _, n_same = CH.rank_loss(torch.rand(4), dockq, same)
    loss, n_apart = CH.rank_loss(torch.rand(4), dockq, apart)
    # 6 ordered-unique pairs, minus the two EXACT ties (0,2) and (1,3). An exact tie has no worse
    # candidate to rank lower, so it carries weight 0 and is dropped -- that is the only thing the
    # gap filter removes at --rank-min-gap 0, and it is not a quality threshold.
    assert n_same == 4 and n_apart == 0, (n_same, n_apart)
    assert float(loss) == 0.0, "cross-seed pairs leaked into the rank term"
    # a 1e-6 gap is NOT a tie and must survive
    _, n_tiny = CH.rank_loss(torch.rand(2), torch.tensor([0.500001, 0.500000]),
                             torch.tensor([0, 0]))
    assert n_tiny == 1, "a near-tie was dropped"


def test_rank_weight_is_the_gap_not_a_threshold():
    """Every within-seed pair must contribute, in proportion to |dDockQ|.

    A hard 0.1 threshold would drop 83.6% of within-seed pairs and 43% of seeds entirely; this
    asserts the near-ties are still in the objective, and that a bigger gap costs more.
    """
    group = torch.tensor([0, 0])
    wrong = torch.tensor([0.1, 0.9])
    small, _ = CH.rank_loss(wrong, torch.tensor([0.520, 0.500]), group)   # gap 0.02, below 0.1
    big, _ = CH.rank_loss(wrong, torch.tensor([0.900, 0.100]), group)     # gap 0.80
    assert float(small) > 0, "a 0.02 gap was silently discarded -- that is a threshold"
    # The loss is gap-weighted and then gap-normalised, so a lone pair's VALUE is scale free; what
    # must scale with the gap is its weight in a batch, i.e. the gradient it contributes.
    assert torch.allclose(small, big, atol=1e-6), "a single pair's loss should be scale free"
    # THE WEIGHT IS THE GAP. Two seeds, one pair each, every score at the same value: at that
    # point d(per-pair loss)/d(diff) is the same constant for both pairs, so the gradient each
    # candidate receives is exactly proportional to its pair's |dDockQ|. 0.40 vs 0.01 is a 40x
    # ratio -- a threshold would make it either 1x or infinite.
    s = torch.tensor([0.5, 0.5, 0.5, 0.5], requires_grad=True)
    CH.rank_loss(s, torch.tensor([0.90, 0.50, 0.51, 0.50]),
                 torch.tensor([0, 0, 1, 1]))[0].backward()
    big_g, small_g = abs(float(s.grad[0])), abs(float(s.grad[2]))
    assert small_g > 0, "the 0.01-gap seed got no gradient at all -- that is a threshold"
    assert abs(big_g / small_g - 40.0) < 1e-3, \
        f"gradient ratio {big_g / small_g:.3f} is not the DockQ-gap ratio 40: {s.grad}"


# ---------------------------------------------------------------------------------------------
# 4. bin merging preserves total probability
# ---------------------------------------------------------------------------------------------

def test_bin_merge_preserves_probability():
    p = synth_block(2, 5, 4)
    expect = {"none": 64, "optimal32": 32, "uniform32": 32, "uniform16": 16, "optimal16": 16}
    for name, n_groups in expect.items():
        m = CH.merge_matrix(name)
        assert m.shape == (64, n_groups), f"{name}: {tuple(m.shape)} != (64, {n_groups})"
        # every input bin lands in exactly one group, and no group is empty
        assert torch.all(m.sum(1) == 1), f"{name}: a bin is in zero or several groups"
        assert torch.all(m.sum(0) > 0), f"{name}: an output group is empty"
        merged = p @ m
        assert torch.allclose(merged.sum(-1), p.sum(-1), atol=1e-6), \
            f"{name}: total probability changed by {(merged.sum(-1) - p.sum(-1)).abs().max()}"
        assert torch.all(merged >= 0)
    # optimal32 is the table the brief named: 0-19 singly, 20-35 in twos, 36-63 in sevens.
    g = CH.BIN_SCHEMES["optimal32"]
    assert g[:20] == [(i, i + 1) for i in range(20)], g[:20]
    assert g[20:28] == [(20, 22), (22, 24), (24, 26), (26, 28), (28, 30), (30, 32), (32, 34),
                        (34, 36)], g[20:28]
    assert g[28:] == [(36, 43), (43, 50), (50, 57), (57, 64)], g[28:]
    # merging is lossless where it does not merge: identity scheme returns the input untouched.
    assert torch.allclose(p @ CH.merge_matrix("none"), p)


# ---------------------------------------------------------------------------------------------
# 5. the frozen score reproduced from the bins
# ---------------------------------------------------------------------------------------------

def _reference_iptm(ab, ag, npt):
    """An INDEPENDENT numpy spelling of the frozen score, to catch a shared-bug reproduction."""
    d0 = 1.24 * (max(npt, 19) - 15) ** (1 / 3) - 1.8
    c = np.arange(64) * 0.5 + 0.25
    w = 1.0 / (1.0 + (c / d0) ** 2)
    rows = []
    for blk in (np.asarray(ab, np.float64), np.asarray(ag, np.float64)):
        s = (blk * w).sum(-1)                       # [..., R, C]
        rows.append(s.mean(-1).max(-1))             # mean over partners, max over rows
    return np.maximum(rows[0], rows[1])


def test_frozen_score_from_bins_matches_reference():
    for npt in (12, 19, 40, 238, 801):
        R, C = 7, 5
        ab, ag = synth_block(3, R, C, seed=npt), synth_block(3, C, R, seed=npt + 1)
        got = CH.frozen_iptm_from_bins(ab, ag, npt).numpy()
        want = _reference_iptm(ab, ag, npt)
        assert np.abs(got - want).max() < 1e-6, f"npt={npt}: {np.abs(got - want).max()}"
    # the max(N, 19) guard: below 19 tokens d0 must be clamped, not allowed to go negative.
    assert CH.d0_of(10) == CH.d0_of(19) > 0
    assert CH.bin_centers().numpy().tolist()[:3] == [0.25, 0.75, 1.25]
    # live-row masking: a dead row must be unable to win the max even when it is the largest.
    ab = synth_block(1, 4, 3, seed=5)
    ag = synth_block(1, 3, 4, seed=6)
    ab[0, 0] = torch.nn.functional.one_hot(torch.zeros(3, dtype=torch.long), 64).float()  # e~0
    live_ab = torch.tensor([False, True, True, True])
    hot = CH.frozen_iptm_from_bins(ab, ag, 7)
    cold = CH.frozen_iptm_from_bins(ab, ag, 7, live_ab, torch.ones(3, dtype=torch.bool))
    assert float(cold) < float(hot), "a dead row still won the max; live_idx is being ignored"


def test_real_cache_round_trip():
    """The same reproduction against real cached files, if the cache is on this box."""
    import glob
    files = CH.cache_files(CACHE)[:3]
    if not files:
        print("    SKIP (no cache at %s)" % CACHE)
        return
    worst = 0.0
    for f in files:
        z = np.load(f, allow_pickle=False)
        live = np.zeros(int(z["n_token"]), dtype=bool)
        live[z["live_idx"]] = True
        mn, mx, _nb = [float(v) for v in z["bins"]]
        rep = CH.frozen_iptm_from_bins(
            torch.from_numpy(z["ab_ag"].astype(np.float32)),
            torch.from_numpy(z["ag_ab"].astype(np.float32)),
            len(z["rows_idx"]) + len(z["cols_idx"]),
            torch.from_numpy(live[z["rows_idx"]].copy()),
            torch.from_numpy(live[z["cols_idx"]].copy()), mn, mx).numpy()
        worst = max(worst, float(np.abs(rep - z["iptm"]).max()))
    # fp16 storage alone costs ~1e-5; 1e-3 would mean the arithmetic, not the dtype, is wrong.
    assert worst < 1e-3, f"reproduction off the stored ipTM by {worst:.2e}"
    print(f"    (real cache: {len(files)} file(s), worst |repro-stored| {worst:.2e})")


# ---------------------------------------------------------------------------------------------
# the ablation surface -- each switch must CHANGE something
# ---------------------------------------------------------------------------------------------

def test_input_ablations_change_the_width_and_still_run():
    widths = {}
    for inputs in (("summaries",), ("bins",), ("summaries", "bins")):
        for scheme in ("none", "optimal32", "optimal16"):
            spec = CH.FeatureSpec(inputs, scheme)
            f, frozen, size = synth_record(spec, n_pose=2, R=4, C=3)
            assert f.shape[-1] == spec.dim, f"{inputs}/{scheme}: {f.shape[-1]} != {spec.dim}"
            m = make_model(spec)
            assert m(f, frozen, size).shape == (2,)
            widths[(inputs, scheme)] = spec.dim
    assert widths[(("summaries",), "none")] == 4          # s, mean, sd, direction
    assert widths[(("bins",), "none")] == 64
    assert widths[(("summaries", "bins"), "none")] == 68
    assert widths[(("summaries", "bins"), "optimal32")] == 36
    assert widths[(("summaries", "bins"), "optimal16")] == 20
    assert CH.FeatureSpec(("summaries",), "none", direction_flag=False).dim == 3
    # an empty input set is a configuration error, not a silent zero-width tensor
    for bad in ((), ("nonsense",)):
        try:
            CH.FeatureSpec(bad, "none")
        except ValueError:
            continue
        raise AssertionError(f"FeatureSpec accepted {bad}")


def test_near_only_zeroes_the_far_bins_and_keeps_the_summaries():
    spec = CH.FeatureSpec(("summaries", "bins"), "none", near_only=2)
    R, C = 3, 6
    ab = synth_block(1, R, C, seed=11)
    f = CH.build_pair_features(ab, CH.tm_weights(R + C), CH.bin_centers(),
                               CH.merge_matrix("none"), spec, 0)
    assert f.shape == (1, R * C, spec.dim) and spec.dim == 4 + 64 + 1
    bins = f[..., 4:68].reshape(1, R, C, 64)
    kept = f[..., 68].reshape(1, R, C).bool()
    assert torch.all(kept.sum(-1) == 2), f"near-only K=2 kept {kept.sum(-1)} per row"
    assert torch.all(bins[~kept] == 0), "a dropped pair still carries its distribution"
    assert torch.all(bins[kept].sum(-1) > 0.99), "a kept pair lost its distribution"
    # the kept ones must be the NEAREST, i.e. lowest expected error
    e = f[..., 1].reshape(1, R, C)
    for r in range(R):
        assert e[0, r][kept[0, r]].max() <= e[0, r][~kept[0, r]].min() + 1e-6, \
            "near-only kept the wrong pairs"
    # summaries survive for the dropped pairs -- that is the point of the ablation
    assert torch.all(f[..., 0].reshape(1, R, C)[~kept] != 0)
    spec_all = CH.FeatureSpec(("summaries", "bins"), "none")
    f_all = CH.build_pair_features(ab, CH.tm_weights(R + C), CH.bin_centers(),
                                   CH.merge_matrix("none"), spec_all, 0)
    assert not torch.equal(f[..., 4:68], f_all[..., 4:]), "--near-only was a silent no-op"


def test_distance_block_says_what_to_build_when_the_sidecar_is_missing():
    """The distances are precomputed, so a missing sidecar must name the builder, not just fail."""
    spec = CH.FeatureSpec(("summaries", "distance"), "none")
    assert spec.dim == 5, spec.names          # s, e_mean, e_sd, direction, dist -- no valid flag
    try:
        CH.load_distances("1abc", 500000, np.arange(3), np.arange(3), np.arange(2),
                          "1abc_AB", dist_dir="/nonexistent")
    except FileNotFoundError as e:
        assert "pae_distances.py" in str(e) and "--no-distance" in str(e), str(e)
    else:
        raise AssertionError("a missing distance sidecar did not raise")
    try:
        CH.build_pair_features(synth_block(1, 2, 2), CH.tm_weights(4), CH.bin_centers(),
                               None, spec, 0, dist=None)
    except ValueError:
        pass
    else:
        raise AssertionError("missing distances went through silently")


def test_s_only_with_bins_and_distance_is_66_columns():
    """The specified input layout: the pair TM score, the distance, and 64 bins as probabilities.

    'summaries' and 's' are mutually exclusive because summaries already contains s, and a
    duplicated column in a 10k-weight model is pure waste.
    """
    spec = CH.FeatureSpec(("s", "bins", "distance"), "none", direction_flag=False)
    assert spec.dim == 66, spec.describe()
    assert spec.names[:2] == ["s", "dist"], spec.names[:2]
    assert spec.names[2:] == [f"bin{i}" for i in range(64)]
    try:
        CH.FeatureSpec(("summaries", "s", "bins"), "none")
    except ValueError as e:
        assert "pick one" in str(e), str(e)
    else:
        raise AssertionError("summaries and s were allowed together")


def test_distance_is_scaled_and_the_second_direction_is_the_transpose():
    """Two properties at once, because both are silent when wrong.

    SCALE: a raw 40 A distance next to probabilities in [0, 1] would dominate the first layer.
    TRANSPOSE: d(i, j) == d(j, i), so the ag_ab block's distances are the ab_ag block's read the
    other way round -- getting this backwards still gives the right SHAPE, so only a value check
    catches it.
    """
    spec = CH.FeatureSpec(("s", "distance"), "none", direction_flag=False, dist_scale=10.0)
    blk = synth_block(2, 3, 2)
    d = torch.arange(2 * 3 * 2, dtype=torch.float32).reshape(2, 3, 2) * 7.0
    f = CH.build_pair_features(blk, CH.tm_weights(6), CH.bin_centers(), None, spec, 0,
                               dist=d.reshape(2, 6))
    assert torch.allclose(f[..., 1], d.reshape(2, 6) / 10.0), "distance was not scaled by 10"
    # the transpose the loader applies for direction 1
    dt = d.transpose(1, 2).reshape(2, 6)
    g = CH.build_pair_features(synth_block(2, 2, 3), CH.tm_weights(6), CH.bin_centers(), None,
                               spec, 1, dist=dt)
    assert torch.allclose(g[..., 1], dt / 10.0)
    for p in range(2):
        for i in range(3):
            for j in range(2):
                assert d[p, i, j] == d.transpose(1, 2)[p, j, i]


def test_direction_flag_separates_the_two_blocks():
    spec = CH.FeatureSpec(("summaries",), "none")
    ab = synth_block(1, 3, 2, seed=21)
    a = CH.build_pair_features(ab, CH.tm_weights(5), CH.bin_centers(), None, spec, 0)
    b = CH.build_pair_features(ab, CH.tm_weights(5), CH.bin_centers(), None, spec, 1)
    assert torch.all(a[..., 3] == 0) and torch.all(b[..., 3] == 1)
    assert torch.allclose(a[..., :3], b[..., :3])


# ---------------------------------------------------------------------------------------------
# evaluation plumbing
# ---------------------------------------------------------------------------------------------

def test_metrics_and_selected_dockq():
    # two seeds of three candidates; a perfect ranker picks the best of each.
    gk = [("p", "p_AB", 1)] * 3 + [("p", "p_AC", 1)] * 3
    dockq = [0.1, 0.5, 0.9, 0.2, 0.4, 0.3]
    perfect = CH.score_metrics(dockq, dockq, gk)
    assert abs(perfect["spearman_pooled"] - 1.0) < 1e-9
    assert abs(perfect["spearman_within"] - 1.0) < 1e-9
    assert abs(perfect["selected_dockq"] - (0.9 + 0.4) / 2) < 1e-9
    assert abs(perfect["oracle_dockq"] - perfect["selected_dockq"]) < 1e-9
    inverted = CH.score_metrics([-d for d in dockq], dockq, gk)
    assert abs(inverted["spearman_within"] + 1.0) < 1e-9
    assert abs(inverted["selected_dockq"] - (0.1 + 0.2) / 2) < 1e-9
    assert inverted["oracle_dockq"] > inverted["selected_dockq"]
    assert perfect["n_groups"] == 2 and perfect["n_records"] == 6
    # SELECTED DOCKQ MOVES DIFFERENTLY FROM CORRELATION -- the reason it is reported separately.
    # Here the within-seed rho drops while the top-1 pick is unchanged.
    muddled = CH.score_metrics([0.1, 0.0, 0.9, 0.0, 0.1, 0.05], dockq, gk)
    assert muddled["spearman_within"] < perfect["spearman_within"]
    assert abs(muddled["selected_dockq"] - perfect["selected_dockq"]) < 1e-9


def test_structure_holdout_is_disjoint():
    # 2igf has two interfaces: they must land on the same side of the split.
    files = [f"/x/{i}__{s}.npz" for i in ("2igf_AC", "2igf_BC", "3b9k_AD", "3b9k_BD", "4o51_GI")
             for s in (500000, 500001)]
    struct_of = {"2igf_AC": "2igf", "2igf_BC": "2igf", "3b9k_AD": "3b9k", "3b9k_BD": "3b9k",
                 "4o51_GI": "4o51"}
    for seed in range(8):
        tr, ho, hold = CH.split_by_structure(files, struct_of, 0.34, seed)
        st = lambda fs: {struct_of[CH.parse_cache_name(f)[0]] for f in fs}
        assert not (st(tr) & st(ho)), f"structure on both sides: {st(tr) & st(ho)}"
        assert set(hold) == st(ho)
        assert len(tr) + len(ho) == len(files)
        assert ho, "empty holdout"
        # whole structures, so every file of a held-out structure goes with it
        for f in files:
            assert (CH.parse_cache_name(f)[0] in struct_of)
        assert all(len([g for g in ho if struct_of[CH.parse_cache_name(g)[0]] == s]) ==
                   2 * sum(1 for k, v in struct_of.items() if v == s) for s in hold)


def test_holdout_frac_cannot_express_zero_so_the_flag_is_needed():
    """WHY --no-holdout EXISTS. split_by_structure floors the held-out count at one structure, so
    no value of --holdout-frac trains on everything. This asserts the floor rather than trusting
    it, because the capacity run's whole point is that every structure trains."""
    files = [f"/x/{i}__{s}.npz" for i in ("2igf_AC", "3b9k_AD", "4o51_GI")
             for s in (500000, 500001)]
    struct_of = {"2igf_AC": "2igf", "3b9k_AD": "3b9k", "4o51_GI": "4o51"}
    for frac in (0.0, -1.0, 1e-9):
        tr, ho, hold = CH.split_by_structure(files, struct_of, frac, 0)
        assert len(hold) == 1, f"frac {frac} held out {len(hold)}, expected the max(1,...) floor"
        assert ho, "floor produced an empty holdout after all"
    # and the flag's own effect: every file trains, nothing is held out
    tr, ho, hold = files, [], []
    assert len(tr) == len(files) and not ho and not hold


def test_shuffle_control_keeps_the_marginal_and_moves_the_assignment():
    """The capacity control. Four properties, and the fourth is the one that bites.

    A label is (quality, csv score, agreement). ONLY THE QUALITY MAY MOVE: the csv score is what
    --drop-frozen-gap compares against the score recomputed from the cached table, so permuting
    it would make nearly every record look mismatched and the drop would silently eat the
    training set; and agreement is the partial-correlation diagnostic, which permuting would
    render meaningless on the control arm itself.
    """
    labels, by_group = {}, {}
    for s_ in (500000, 500001):
        for p in range(15):
            k = ("x_AB", s_, p)
            labels[k] = (p / 15.0, 0.5 + p / 100.0, 0.2 + p / 50.0)
            by_group.setdefault(k[:2], []).append(k)
    files = ["/x/x_AB__500000.npz", "/x/x_AB__500001.npz"]
    out = CH.shuffle_labels_within_seed(labels, by_group, files, 0)
    q_out = {k: v[0] for k, v in out.items()}
    q_in = {k: v[0] for k, v in labels.items()}
    assert sorted(q_out.values()) == sorted(q_in.values()), "the marginal changed"
    assert set(out) == set(labels)
    assert any(q_out[k] != q_in[k] for k in labels), "nothing was shuffled"
    for s_ in (500000, 500001):
        a = sorted(q_out[k] for k in labels if k[1] == s_)
        b = sorted(q_in[k] for k in labels if k[1] == s_)
        assert a == b, "labels crossed between seeds; the shuffle must be WITHIN a seed"
    for k in labels:
        assert out[k][1] == labels[k][1], f"the csv score moved at {k}; --drop-frozen-gap would fire"
        assert out[k][2] == labels[k][2], f"agreement moved at {k}; the diagnostic would be void"


def test_abs_loss_forms():
    s = torch.tensor([0.5, 0.2])
    d = torch.tensor([0.5, 0.9])
    assert float(CH.abs_loss(s, d, "none")) == 0.0
    assert float(CH.abs_loss(s, s, "mse")) == 0.0
    assert float(CH.abs_loss(s, s, "huber")) == 0.0
    # huber must be gentler than mse on the large residual, which is the reason it is the default
    far = torch.tensor([0.0]), torch.tensor([1.0])
    assert float(CH.abs_loss(*far, "huber", 0.1)) < float(CH.abs_loss(*far, "mse"))


def test_collate_pads_and_tags_groups():
    spec = CH.FeatureSpec(("summaries",), "none")
    g0 = dict(feats=torch.randn(3, 10, spec.dim), frozen=torch.rand(3), dockq=torch.rand(3),
              agree=torch.rand(3),
              size=torch.ones(3, 2), pdb="a", iface="a_AB", seed=1, poses=torch.arange(3),
              frozen_repro=torch.rand(3), n_pairs_total=10, n_pair_tokens=9)
    g1 = dict(g0, feats=torch.randn(2, 4, spec.dim), frozen=torch.rand(2), dockq=torch.rand(2),
              agree=torch.rand(2),
              size=torch.ones(2, 2), iface="a_AC", poses=torch.arange(2))
    b = CH.collate_groups([g0, g1])
    assert b["feats"].shape == (5, 10, spec.dim)
    assert b["pair_mask"][:3].all() and b["pair_mask"][3:, :4].all()
    assert not b["pair_mask"][3:, 4:].any()
    assert b["group"].tolist() == [0, 0, 0, 1, 1]
    assert len(b["meta"]) == 2


# ---------------------------------------------------------------------------------------------
# the train loop, end to end, on synthetic data
# ---------------------------------------------------------------------------------------------

class _Args:
    """Just the fields run_epoch reads, so the loop is testable without argparse."""
    abs_form, huber_beta = "mse", 0.1
    loss_form, lam, log_every = "within", 1.0, 0
    rank_form, rank_tau, rank_margin, rank_min_gap = "logistic", 0.05, 0.05, 0.0
    clip_grad, eval_chunk = 0.0, None
    ragged = False                  # the padded path; the ragged one has its own equivalence test
    report_ess = True


def _fake_groups(spec, n_groups=3, n_pose=5, R=4, C=3):
    """Groups whose DockQ is a deterministic function of the pair inputs, so a fit is possible."""
    out = []
    for g in range(n_groups):
        f, frozen, size = synth_record(spec, n_pose=n_pose, R=R, C=C, seed=100 + 7 * g)
        dockq = (f[..., 0].mean(1) - f[..., 0].mean()).clamp(-0.5, 0.5) + 0.5
        out.append(dict(feats=f, frozen=frozen, frozen_repro=frozen, dockq=dockq, size=size,
                        agree=torch.rand(n_pose),
                        pdb=f"p{g}", iface=f"p{g}_AB", seed=500000, poses=torch.arange(n_pose),
                        n_pairs_total=f.shape[1], n_pair_tokens=R + C))
    return out


def test_train_loop_runs_and_moves_the_loss():
    spec = CH.FeatureSpec(("summaries", "bins"), "optimal32")
    groups = _fake_groups(spec)
    loader = [CH.collate_groups(groups[:2]), CH.collate_groups(groups[2:])]
    m = make_model(spec)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    a, dev = _Args(), torch.device("cpu")
    a.loss_form = "rank"            # this test asserts the rank term's pair count
    # BEFORE ANY STEP, every record's score must be the frozen score exactly. Checked with an
    # eval pass, not the training pass: inside a training epoch only the FIRST batch is still at
    # step-0 weights, and asserting it on the whole epoch silently tests nothing after batch 0.
    _, pre = CH.run_epoch(m, loader, opt, a, dev, train=False)
    assert np.array_equal(pre["score"], pre["frozen"]), "the untrained head is not the identity"
    st0, _ = CH.run_epoch(m, loader, opt, a, dev, train=True)
    for _ in range(25):
        st, out = CH.run_epoch(m, loader, opt, a, dev, train=True)
    assert st["loss"] < st0["loss"], f"loss did not move: {st0['loss']} -> {st['loss']}"
    assert st["n_sec"] == 2 * (5 * 4 // 2) + (5 * 4 // 2), st["n_sec"]
    assert not np.allclose(out["score"], out["frozen"]), "the head never left the frozen score"
    # eval mode with the streaming pool must agree with the one-shot pool
    _, ev_one = CH.run_epoch(m, loader, opt, a, dev, train=False)
    a.eval_chunk = 7
    _, ev_chunk = CH.run_epoch(m, loader, opt, a, dev, train=False)
    assert np.allclose(ev_one["score"], ev_chunk["score"], atol=1e-5)
    # and report() must produce finite numbers for both arms
    # skip_spread 0 because the synthetic quality has less than 0.05 of within-group spread; the
    # real runs use 0.05, fixed before the run.
    r = CH.report("synthetic", ev_one, skip_spread=0.0)
    for arm in ("head", "frozen"):
        for k in ("spearman_pooled", "spearman_within", "selected_dockq"):
            assert np.isfinite(r[arm][k]), (arm, k, r[arm][k])


def test_real_cache_group_loads():
    """The whole data path -- live masks, both directions, features, subsampling -- on real npz."""
    import glob
    files = CH.cache_files(CACHE)[:1]
    if not files:
        print("    SKIP (no cache at %s)" % CACHE)
        return
    import pandas as pd
    lab_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "pose_agreement_free15.csv.gz")
    if not os.path.exists(lab_csv):
        print("    SKIP (no label csv)")
        return
    labels, _struct, _split, _bg = CH.load_labels(lab_csv)
    spec = CH.FeatureSpec(("summaries", "bins"), "optimal32")
    g = CH.load_group(files[0], labels, spec, max_pairs=512, sample_seed=0, check_repro=True)
    assert g["feats"].shape == (len(g["poses"]), 512, spec.dim), g["feats"].shape
    assert torch.isfinite(g["feats"]).all()
    assert torch.isfinite(g["dockq"]).all(), "an unlabelled candidate survived the join"
    # the stored score and the one reproduced from the bins must agree to fp16 tolerance
    d = (g["frozen"] - g["frozen_repro"]).abs().max()
    assert d < 1e-3, f"stored ipTM and bin reproduction disagree by {d:.2e}"
    # the merged bins of a pair are a probability distribution
    b = g["feats"][..., -spec.n_groups:]
    assert torch.allclose(b.sum(-1), torch.ones_like(b.sum(-1)), atol=2e-3), b.sum(-1).max()
    print(f"    (real cache: {g['iface']} seed {g['seed']}, {len(g['poses'])} candidates, "
          f"{g['n_pairs_total']:,} pairs -> 512, dim {spec.dim})")


def test_label_pair_scan_drops_the_record_and_keeps_the_sibling():
    """SYNTHETIC, so it runs without the cache. The defect in miniature.

    Two cache files of one structure, each describing one model pair. The DockQ store scored the
    FIRST file's pose 1 on the SECOND file's pair -- which is what best-over-symmetry does when
    two antigen copies match the same reference chain -- so that record pairs one pair's features
    with the other pair's quality and must go, while every pose scored on its own pair stays.
    """
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "6zzz_BC__500000.npz"), iface="6zzz_BC", seed=500000,
                 poses=np.array([0, 1, 2]), asym=np.array([1, 3]))
        np.savez(os.path.join(d, "6zzz_BF__500000.npz"), iface="6zzz_BF", seed=500000,
                 poses=np.array([0, 1, 2]), asym=np.array([1, 2]))
        files = CH.cache_files(d)
        labels = {("6zzz_BC", 500000, p): (0.50 + p / 100, 0.4, 0.3) for p in (0, 1, 2)}
        labels.update({("6zzz_BF", 500000, p): (0.10 + p / 100, 0.4, 0.3) for p in (0, 1, 2)})
        store = {
            ("6zzz_BC", 500000, 0): {((1, 3), 0.50)},            # its own pair: keep
            ("6zzz_BC", 500000, 1): {((1, 2), 0.51)},            # the SIBLING's pair: drop
            ("6zzz_BC", 500000, 2): {((1, 3), 0.99)},            # right pair, other value: drop
            ("6zzz_BF", 500000, 0): {((1, 2), 0.10)},
            ("6zzz_BF", 500000, 1): {((1, 2), 0.11)},
            ("6zzz_BF", 500000, 2): {((1, 2), 0.12)},
        }
        keep, ok, dropped, empty = CH.label_pair_scan(files, labels, store)
        assert len(keep) == 2 and not empty, (keep, empty)
        assert ok == {("6zzz_BC", 500000, 0)} | {("6zzz_BF", 500000, p) for p in (0, 1, 2)}, ok
        assert dict(dropped) == {"6zzz": 2}, dropped
        # a file whose every candidate fails is reported, not handed to a loader that would raise
        store[("6zzz_BF", 500000, 0)] = store[("6zzz_BF", 500000, 1)] = \
            store[("6zzz_BF", 500000, 2)] = {((1, 3), 0.10)}
        keep2, ok2, dropped2, empty2 = CH.label_pair_scan(files, labels, store)
        assert [os.path.basename(f) for f in empty2] == ["6zzz_BF__500000.npz"], empty2
        assert len(keep2) == 1 and dict(dropped2) == {"6zzz": 5}, (keep2, dropped2)
        # and a cache file that cannot say which pair it describes is refused rather than passed
        np.savez(os.path.join(d, "6zzz_AC__500000.npz"), iface="6zzz_AC", seed=500000,
                 poses=np.array([0]))
        try:
            CH.label_pair_scan(CH.cache_files(d), labels, store)
        except SystemExit as e:
            assert "asym" in str(e), e
        else:
            raise AssertionError("a cache file with no asym array was accepted")


def test_quality_label_must_be_measured_on_the_pair_the_features_describe():
    """THE REAL DEFECT, on real data. 6fy3_BC's features are the model pair parse_iface names,
    while its DockQ was scored on whichever antigen copy each pose placed better -- so some of its
    records carry 6fy3_BF's model pair. The frozen-score gap does NOT see those, which is why
    --exclude-examples 6fy3,9o4n was standing in for this."""
    import glob as _glob
    f = sorted(_glob.glob(os.path.join(CACHE, "6fy3_BC__*.npz")))[:1]
    lab_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "pose_agreement_free15.csv.gz")
    if not f or not os.path.exists(lab_csv):
        print("    SKIP (no cache or label csv)")
        return
    f = f[0]
    store = CH.load_label_pairs(CH.DOCKQ_STORES)
    if not store:
        print("    SKIP (no DockQ store with model_chains)")
        return
    z = np.load(f, allow_pickle=False)
    iface, seed = str(z["iface"]), int(z["seed"])
    asym = tuple(int(v) for v in np.asarray(z["asym"]).reshape(-1))
    labels, _s, _p, _b = CH.load_labels(lab_csv)
    off = {int(p) for p in z["poses"]
           if not CH.label_pair_ok(store, iface, seed, int(p), asym,
                                   labels[(iface, seed, int(p))][0])}
    assert off, f"{iface} seed {seed} no longer has a mis-paired record; the data changed"
    # each dropped record either names a DIFFERENT model pair, or names this one with a quality
    # the label table does not carry -- never a silent agreement
    for p in sorted(off):
        rows = store[(iface, seed, p)]
        lab = labels[(iface, seed, p)][0]
        assert rows, (p, "no DockQ store row at all")
        assert all(pr != asym or abs(dq - lab) > 0.002 for pr, dq in rows), (p, rows, asym, lab)
    spec = CH.FeatureSpec(("summaries",), "none")
    # WITHOUT the check, and with the frozen-gap filter at its default: the records survive
    g_old = CH.load_group(f, labels, spec, max_pairs=64, sample_seed=0)
    kept_old = {int(p) for p in g_old["poses"]}
    survivors = off & kept_old
    assert survivors, "every mis-paired record was already caught by the frozen-gap filter here"
    # WITH it: exactly those records go, and nothing else does
    _k, ok, dropped, _e = CH.label_pair_scan([f], labels, store)
    g_new = CH.load_group(f, labels, spec, max_pairs=64, sample_seed=0, keep_records=ok)
    kept_new = {int(p) for p in g_new["poses"]}
    assert kept_old - kept_new == survivors, (sorted(kept_old - kept_new), sorted(survivors))
    assert len(g_new["dockq"]) == len(kept_new) == len(kept_old) - len(survivors)
    assert np.isfinite(g_new["dockq"].numpy()).all()
    scored_on = sorted({pr for p in survivors for pr, _ in store[(iface, seed, p)]})
    print(f"    ({iface} seed {seed}: {len(kept_old)} candidates -> {len(kept_new)}; dropped "
          f"poses {sorted(survivors)}, scored on {scored_on} against features on {asym})")


# ---------------------------------------------------------------------------------------------
# the four bugs an independent review found -- each one gets a test so it cannot come back
# ---------------------------------------------------------------------------------------------

def test_cache_glob_skips_the_writers_temp_files():
    """pae_cache.py writes <iface>__<seed>.tmp.npz and renames it; a plain *.npz glob caught it."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for n in ("2igf_AC__500000.npz", "2igf_AC__500013.tmp.npz", "3b9k_AD__500001.npz"):
            open(os.path.join(d, n), "wb").close()
        got = [os.path.basename(f) for f in CH.cache_files(d)]
        assert got == ["2igf_AC__500000.npz", "3b9k_AD__500001.npz"], got
        for f in CH.cache_files(d):           # every survivor must parse
            CH.parse_cache_name(f)


def test_zero_losses_stay_attached_to_the_graph():
    """A seed whose 15 DockQ are identical has no rank pair; with --abs-form none BOTH terms are
    zero, and a detached zero made loss.backward() raise. 9 of the 1,083 cached groups are like
    that, so this is the documented control arm crashing on real data."""
    spec = CH.FeatureSpec(("summaries",), "none")
    f, frozen, size = synth_record(spec, n_pose=4, R=3, C=2)
    m = make_model(spec)
    tied = torch.full((4,), 0.37)
    la = CH.abs_loss(m(f, frozen, size), tied, "none")
    lr, n = CH.rank_loss(m(f, frozen, size), tied, torch.zeros(4, dtype=torch.long))
    assert n == 0 and float(la) == 0.0 and float(lr) == 0.0
    (la + lr).backward()                      # must not raise
    # and through the real loop, which is where it actually bit
    a = _Args()
    a.abs_form = "none"
    a.loss_form = "rank"            # the empty-secondary-term case is a rank-term property
    g = _fake_groups(spec, n_groups=1, n_pose=4, R=3, C=2)[0]
    g["dockq"] = torch.full((4,), 0.37)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    st, _ = CH.run_epoch(m, [CH.collate_groups([g])], opt, a, torch.device("cpu"), train=True)
    assert st["n_sec"] == 0 and st["loss"] == 0.0


def test_merge_matrix_rejects_a_wrong_bin_count():
    """Rows summing to 1 was not enough: optimal32 at no_bins=32 passed with 6 EMPTY groups, i.e.
    6 input columns that are constant zero forever."""
    for scheme in ("optimal32", "optimal16", "uniform16"):
        try:
            CH.merge_matrix(scheme, no_bins=32)
        except ValueError as e:
            assert any(k in str(e) for k in ("empty group", "exactly once", "spans")), str(e)
        else:
            raise AssertionError(f"{scheme} accepted no_bins=32")
    for scheme in CH.BIN_SCHEMES:             # all of them must still be fine at 64
        m = CH.merge_matrix(scheme, 64)
        assert torch.all(m.sum(0) > 0) and torch.all(m.sum(1) == 1)


def test_subsampling_happens_before_the_features_are_built():
    """The fix for a 3.8 GB peak: pairs are gathered from the stored fp16 block, not sliced out of
    a fully built feature tensor. Asserted behaviourally -- a gathered subset must equal the same
    rows of the full build, so the refactor cannot have changed what the head sees."""
    spec = CH.FeatureSpec(("summaries", "bins"), "optimal32")
    P, R, C = 2, 4, 3
    ab = synth_block(P, R, C, seed=31)
    w, ctr, mg = CH.tm_weights(R + C), CH.bin_centers(), CH.merge_matrix("optimal32")
    full = CH.build_pair_features(ab, w, ctr, mg, spec, 0)
    assert full.shape == (P, R * C, spec.dim)
    sel = torch.tensor([7, 1, 10])
    sub = CH.build_pair_features(ab.reshape(P, R * C, 64)[:, sel], w, ctr, mg, spec, 0)
    assert torch.allclose(full[:, sel], sub, atol=1e-6)
    # near-only cannot be derived once the row structure is gone, and must say so
    spec_n = CH.FeatureSpec(("summaries", "bins"), "none", near_only=2)
    try:
        CH.build_pair_features(ab.reshape(P, R * C, 64)[:, sel], w, ctr,
                               CH.merge_matrix("none"), spec_n, 0)
    except ValueError as e:
        assert "row structure" in str(e)
    else:
        raise AssertionError("near_only silently accepted pre-gathered pairs")


def test_one_pair_subset_is_shared_by_every_candidate():
    """The invariant the whole sampling design rests on. Per-candidate sampling would break it."""
    files = CH.cache_files(CACHE)[:1]
    lab_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "pose_agreement_free15.csv.gz")
    if not files or not os.path.exists(lab_csv):
        print("    SKIP (no cache or label csv)")
        return
    labels, _s, _p, _b = CH.load_labels(lab_csv)
    spec = CH.FeatureSpec(("summaries",), "none")
    g = CH.load_group(files[0], labels, spec, max_pairs=256, sample_seed=0)
    # the direction column is a property of the PAIR, not the candidate: identical across poses
    d = g["feats"][..., 3]
    assert torch.all(d == d[0:1]), "the pair subset is not shared across a seed's candidates"
    assert d.min() == 0 and d.max() == 1, "the subsample lost one of the two directions"
    # deterministic for a given sample_seed, different for another
    g2 = CH.load_group(files[0], labels, spec, max_pairs=256, sample_seed=0)
    g3 = CH.load_group(files[0], labels, spec, max_pairs=256, sample_seed=1)
    assert torch.equal(g["feats"], g2["feats"])
    assert not torch.equal(g["feats"], g3["feats"])


def test_report_compares_the_two_arms_over_the_same_seeds():
    """One arm can have a Spearman for a seed and the other not; differencing raw means would
    then subtract averages over different subsets."""
    gk = [("p", "p_AB", 1)] * 3 + [("p", "p_AC", 1)] * 3
    dockq = np.array([0.1, 0.5, 0.9, 0.2, 0.4, 0.3])
    frozen = np.array([0.5, 0.5, 0.5, 0.1, 0.2, 0.3])   # seed 1 is constant -> no rho for frozen
    head = dockq.copy()
    m = CH.score_metrics(frozen, dockq, gk)
    assert m["n_within"] == 1, m["n_within"]
    r = CH.report("t", dict(score=head, frozen=frozen, dockq=dockq, gkeys=gk), skip_spread=0.0)
    # Both arms' reported within-rho must come from the ONE seed they share (p_AC), where the
    # frozen order is 0.1<0.2<0.3 against DockQ 0.2,0.4,0.3 -> rho 0.5, and the head is perfect.
    # The frozen arm's raw mean is also 0.5 here only because its other seed was dropped; the
    # point of the common set is that the head's 1.0 is not being compared against an average
    # taken over a different seed.
    assert abs(r["frozen"]["spearman_within_common"] - 0.5) < 1e-9, r["frozen"]
    assert abs(r["head"]["spearman_within_common"] - 1.0) < 1e-9, r["head"]
    assert r["head"]["n_within"] == 2 and r["frozen"]["n_within"] == 1
    assert "within_by_group" not in r["head"]


def test_collate_keeps_labels_aligned_with_features():
    """Would have passed before even if collate reordered the groups."""
    spec = CH.FeatureSpec(("summaries",), "none")
    mk = lambda n, tag: dict(
        feats=torch.full((n, 5, spec.dim), float(tag)), frozen=torch.full((n,), float(tag)),
        dockq=torch.arange(n).float() + tag, agree=torch.arange(n).float() + tag,
        size=torch.full((n, 2), float(tag)),
        pdb=f"p{tag}", iface=f"p{tag}_AB", seed=tag, poses=torch.arange(n),
        frozen_repro=None, n_pairs_total=5, n_pair_tokens=9)
    b = CH.collate_groups([mk(3, 1), mk(2, 2)])
    for row in range(5):
        tag = float(b["feats"][row, 0, 0])
        assert float(b["frozen"][row]) == tag, (row, tag)
        assert float(b["size"][row, 0]) == tag
        assert b["meta"][int(b["group"][row])][2] == int(tag)
        assert float(b["dockq"][row]) >= tag


def test_load_group_gives_ab_direction_0_and_ag_direction_1():
    """test_direction_flag_separates_the_two_blocks only pins the flag's VALUE; this pins that
    load_group hands the two real blocks the right one."""
    files = CH.cache_files(CACHE)[:1]
    lab_csv = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "pose_agreement_free15.csv.gz")
    if not files or not os.path.exists(lab_csv):
        print("    SKIP (no cache or label csv)")
        return
    labels, _s, _p, _b = CH.load_labels(lab_csv)
    spec = CH.FeatureSpec(("summaries",), "none")
    g = CH.load_group(files[0], labels, spec, max_pairs=0, sample_seed=0)
    z = np.load(files[0], allow_pickle=False)
    n_ab = len(z["rows_idx"]) * len(z["cols_idx"])
    d = g["feats"][0, :, 3]
    assert torch.all(d[:n_ab] == 0) and torch.all(d[n_ab:] == 1), "the two blocks were swapped"
    # and the first ab pair's collapsed value must be the one the frozen arithmetic gives
    w = CH.tm_weights(len(z["rows_idx"]) + len(z["cols_idx"]))
    want = float((torch.from_numpy(z["ab_ag"][0, 0, 0].astype(np.float32)) * w).sum())
    assert abs(float(g["feats"][0, 0, 0]) - want) < 1e-5


# ---------------------------------------------------------------------------------------------

def test_within_is_blind_to_a_group_level_shift():
    """CHECK 1. Add a constant to every prediction in one group: L_within must not move, L_abs
    must. This is the property that makes the term target within-group behaviour at all."""
    torch.manual_seed(0)
    pred = torch.randn(12).double()
    qual = torch.randn(12).double()
    grp = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])
    w0, _ = CH.within_loss(pred, qual, grp)
    a0 = CH.abs_loss(pred, qual, "mse")
    bumped = pred + (grp == 1).double() * 0.37
    w1, _ = CH.within_loss(bumped, qual, grp)
    a1 = CH.abs_loss(bumped, qual, "mse")
    assert abs(float(w1) - float(w0)) < 1e-12, f"L_within moved: {float(w0)} -> {float(w1)}"
    assert abs(float(a1) - float(a0)) > 1e-6, "L_abs did not move, so the shift did nothing"


def test_abs_splits_into_within_plus_between_at_equal_group_sizes():
    """CHECK 2. With equal group sizes, L_abs == L_within + mean(group-mean residual ** 2).

    Equal sizes matter: with unequal ones the per-record mean weights a group by its size while
    the mean over group means does not, and the identity picks up the difference.
    """
    torch.manual_seed(1)
    pred, qual = torch.randn(15).double(), torch.randn(15).double()
    grp = torch.tensor([0] * 5 + [1] * 5 + [2] * 5)
    resid = pred - qual
    within, _ = CH.within_loss(pred, qual, grp)
    means = torch.stack([resid[grp == g].mean() for g in (0, 1, 2)])
    between = (means ** 2).repeat_interleave(5).mean()
    lhs = float(CH.abs_loss(pred, qual, "mse"))
    assert abs(lhs - float(within) - float(between)) < 1e-12, (
        f"{lhs} != {float(within)} + {float(between)}")


def test_at_init_abs_equals_the_frozen_scores_own_error():
    """CHECK 3. The correction is zero at initialisation, so L_abs must be exactly the frozen
    score's squared error against DockQ -- nothing about the head can have entered it yet."""
    torch.manual_seed(2)
    n, p, d = 9, 7, 11
    m = CH.CorrectionHead(in_dim=d, hidden=8, vec_dim=4)
    feats = torch.randn(n, p, d)
    frozen, dockq = torch.rand(n), torch.rand(n)
    size = torch.rand(n, 2) * 100
    score = m(feats, frozen, size)
    assert torch.equal(score, frozen), "the correction is not zero at init"
    got = float(CH.abs_loss(score, dockq, "mse"))
    want = float(((frozen - dockq) ** 2).mean())
    assert abs(got - want) < 1e-12, f"L_abs {got} != frozen's own MSE {want}"


def test_batches_hold_one_blueprint_per_structure_and_reshuffle():
    """Four properties of the batch sampler, each silent when broken.

    The reshuffle one is the subtle failure: building the batches once and reusing them every
    epoch is a FIXED PARTITION that looks exactly like a shuffle from the outside.
    """
    rng = np.random.default_rng(0)
    keys = [f"s{i:02d}" for i in range(50) for _ in range(int(rng.integers(20, 40)))]
    smp = CH.DistinctStructureBatches(keys, 8, seed=0)
    for ep in (0, 1, 2):
        smp.set_epoch(ep)
        batches = list(smp)
        for b in batches:
            st = [keys[i] for i in b]
            assert len(set(st)) == len(st), f"epoch {ep}: a batch repeats a structure: {st}"
            assert len(b) <= 8
        flat = [i for b in batches for i in b]
        assert sorted(flat) == list(range(len(keys))), (
            f"epoch {ep}: blueprints dropped or repeated within the epoch")
    smp.set_epoch(1)
    one = {tuple(sorted(b)) for b in smp}
    smp.set_epoch(2)
    assert one != {tuple(sorted(b)) for b in smp}, "the batch composition never changes"
    # a structure count below the batch size cannot be helped, and must not hang or duplicate
    small = CH.DistinctStructureBatches(["a", "a", "a", "b"], 8, seed=0)
    small.set_epoch(0)
    bs = list(small)
    assert sorted(i for b in bs for i in b) == [0, 1, 2, 3]
    assert all(len({["a", "a", "a", "b"][i] for i in b}) == len(b) for b in bs)


def test_gain_fraction_is_1_for_a_perfect_selector_and_needs_no_threshold():
    """The headline metric. A flat group must contribute 0 to BOTH sums, not be skipped by hand."""
    q = np.array([0.1, 0.5, 0.9, 0.2, 0.8, 0.5])
    gk = ["a", "a", "a", "b", "b", "b"]
    assert abs(CH.score_metrics(q, q, gk)["gain_frac"] - 1.0) < 1e-12
    worst = CH.score_metrics(-q, q, gk)["gain_frac"]
    assert worst < 0, f"picking the worst must score below zero, got {worst}"
    # a group with no spread drops out on its own: adding one changes nothing
    q2 = np.concatenate([q, [0.4, 0.4, 0.4]])
    gk2 = gk + ["flat", "flat", "flat"]
    a = CH.score_metrics(q, q, gk)["gain_frac"]
    b = CH.score_metrics(q2, q2, gk2)["gain_frac"]
    assert abs(a - b) < 1e-12, f"a flat group changed the gain fraction: {a} vs {b}"
    # ratio of sums, not mean of ratios: the wide group must carry more weight
    wide = CH.score_metrics(np.array([0.0, 1.0, 0.5, 0.5]), np.array([0.0, 1.0, 0.5, 0.5]),
                            ["w", "w", "n", "n"])
    assert abs(wide["gain_frac"] - 1.0) < 1e-12


def test_base_calibration_is_fitted_and_the_init_score_is_the_calibrated_base():
    """Zero-init must reproduce the CALIBRATED base, not the raw frozen score.

    If it reproduced the raw score the calibration would be silently inert, and the whole point
    is that the head starts past the rescale rather than having to relearn it.
    """
    m = CH.CorrectionHead(in_dim=8, hidden=8, vec_dim=4)
    frozen = np.linspace(0.1, 0.9, 50)
    dockq = 0.4753 * frozen + 0.1173
    sc, off = m.fit_base(frozen, dockq)
    assert abs(sc - 0.4753) < 1e-6 and abs(off - 0.1173) < 1e-6, (sc, off)
    f = torch.tensor(frozen, dtype=torch.float32)
    out = m(torch.randn(50, 6, 8), f, torch.rand(50, 2) * 100)
    assert torch.allclose(out, f * sc + off, atol=1e-5), "init score is not the calibrated base"
    assert not torch.allclose(out, f, atol=1e-3), "the calibration did nothing"
    # and it must survive a round trip, or a reloaded model scores on another scale
    m2 = CH.CorrectionHead(in_dim=8, hidden=8, vec_dim=4)
    m2.load_state_dict(m.state_dict())
    assert abs(float(m2.base_scale) - sc) < 1e-6 and abs(float(m2.base_offset) - off) < 1e-6


def test_partial_correlation_removes_an_agreement_only_score():
    """A score that IS agreement must keep no within-group ranking once agreement is partialled
    out. This is the diagnostic the whole experiment turns on, so it needs its own check."""
    rng = np.random.default_rng(0)
    gk, q, ag = [], [], []
    for g in range(40):
        a = rng.normal(size=15)
        gk += [f"g{g}"] * 15
        ag += list(a)
        q += list(0.5 + 0.3 * rng.normal(size=15))      # quality unrelated to agreement
    q, ag = np.array(q), np.array(ag)
    by = {}
    for i, k in enumerate(gk):
        by.setdefault(k, []).append(i)
    by = {k: np.asarray(v) for k, v in by.items()}
    r_ag, n = CH._partial_within(ag.copy(), q, ag, by)
    assert n > 20, n
    assert abs(r_ag) < 0.05, f"agreement kept ranking power after being partialled out: {r_ag}"
    # a score that is quality must survive it
    r_q, _ = CH._partial_within(q.copy(), q, ag, by)
    assert r_q > 0.9, f"a perfect score lost its ranking under the partial: {r_q}"


def test_effective_pair_count_is_bounded_and_matches_across_layouts():
    """ESS = 1/sum(p^2). Three properties, and the layout agreement is the one that catches bugs.

    A wrong segment index in the ragged version gives a plausible-looking number, so it is checked
    against the padded version rather than against intuition.
    """
    torch.manual_seed(0)
    m = CH.CorrectionHead(in_dim=9, hidden=8, vec_dim=5)
    counts = [7, 3, 11]
    feats = [torch.randn(c, 9) for c in counts]
    pmax = max(counts)
    pad = torch.stack([torch.cat([f, torch.zeros(pmax - f.shape[0], 9)]) for f in feats])
    mask = torch.zeros(3, pmax, dtype=torch.bool)
    for i, c in enumerate(counts):
        mask[i, :c] = True
    flat = torch.cat(feats)
    rec = torch.cat([torch.full((c,), i, dtype=torch.long) for i, c in enumerate(counts)])
    a, b = m.ess(pad, pair_mask=mask), m.ess(flat, rec, 3)
    assert torch.allclose(a, b, atol=1e-5), (a, b)
    assert torch.allclose(m.ess(flat, rec, 3, chunk=4), b, atol=1e-5), "chunking changed ESS"
    assert torch.allclose(m.ess(pad, pair_mask=mask, chunk=4), a, atol=1e-5)
    for x, c in zip(b.tolist(), counts):
        assert 1.0 - 1e-6 <= x <= c + 1e-6, f"ESS {x} outside [1, {c}]"
    # uniform importance must give ESS exactly equal to the pair count
    torch.nn.init.zeros_(m.to_imp.weight); torch.nn.init.zeros_(m.to_imp.bias)
    assert torch.allclose(m.ess(flat, rec, 3), torch.tensor(counts, dtype=torch.float32),
                          atol=1e-4)


def test_ess_and_base_weight_do_not_touch_the_training_numbers():
    """Both diagnostics must be READ-ONLY. If either left a grad or moved a parameter, every
    number in the report would be downstream of a measurement."""
    torch.manual_seed(0)
    m = CH.CorrectionHead(in_dim=9, hidden=8, vec_dim=5)
    before = [p.detach().clone() for p in m.parameters()]
    flat = torch.randn(21, 9)
    rec = torch.cat([torch.full((7,), i, dtype=torch.long) for i in range(3)])
    e = m.ess(flat, rec, 3)
    bw = m.base_weight()
    assert not e.requires_grad, "ESS carries a grad"
    assert all(p.grad is None for p in m.parameters()), "a diagnostic populated .grad"
    for a, b in zip(before, m.parameters()):
        assert torch.equal(a, b.detach()), "a diagnostic moved a parameter"
    assert isinstance(bw, float) and bw == 0.0, f"base weight at init must be 0, got {bw}"
    # with a hidden final layer the base is not an input to the last layer, so None not a number
    m2 = CH.CorrectionHead(in_dim=9, hidden=8, vec_dim=5, final_hidden=4)
    assert m2.base_weight() is None


def test_checkpoint_round_trips_the_calibration_and_the_spec():
    """A reloaded model scored on a different scale, or with a different input layout, is wrong in
    a way nothing downstream would notice."""
    import tempfile
    m = CH.CorrectionHead(in_dim=66, hidden=8, vec_dim=5)
    m.fit_base(np.linspace(0.1, 0.9, 40), 0.47 * np.linspace(0.1, 0.9, 40) + 0.12)
    spec = CH.FeatureSpec(("s", "bins", "distance"), "none", direction_flag=False)
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "ck.pt")
        torch.save(dict(state_dict=m.state_dict(), inputs=list(spec.inputs), dim=spec.dim,
                        base_scale=float(m.base_scale), base_offset=float(m.base_offset)), f)
        ck = torch.load(f, weights_only=False)
    m2 = CH.CorrectionHead(in_dim=66, hidden=8, vec_dim=5)
    m2.load_state_dict(ck["state_dict"])
    assert float(m2.base_scale) == float(m.base_scale)
    assert float(m2.base_offset) == float(m.base_offset)
    assert ck["dim"] == 66 and ck["inputs"] == ["s", "bins", "distance"]
    fr, sz = torch.rand(5), torch.rand(5, 2) * 100
    x = torch.randn(5, 6, 66)
    assert torch.equal(m(x, fr, sz), m2(x, fr, sz)), "reloaded model scores differently"


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    fails = []
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception:
            fails.append(t.__name__)
            print(f"FAIL  {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - len(fails)}/{len(tests)} passed"
          + (f"; FAILED: {', '.join(fails)}" if fails else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
