"""Capture when BOTH arms are a pool of 15 and both offer the SAME headroom.

WHY THIS EXISTS. within_seed_anti_selection.py reads a 15-pose within-seed pool against a
15-seed across-seed pool and reports how much of each pool's oracle gain the selector takes.
Those two pools are the same SIZE but not the same HEADROOM: the across-seed pool spreads
DockQ roughly 1.5x further, and a selector ranks widely-spaced candidates more easily. The
80/20 split that comparison supported -- "four fifths of ipTM's within-seed deficit is shared
with DeepRank-Ab" -- therefore credits the pose axis with a deficit that is partly just the
smaller spread.

THE CONTROL. Keep both arms at 15 candidates and additionally require that the two arms offer
the same oracle gain on the same interface, to within a tolerance. Nothing is matched,
weighted or regressed: it is a filter on two numbers, so the cohort it leaves can be listed.

    trunk arm      15 seeds at ONE pinned pose index -> diffusion noise identical across the pool
    diffusion arm  15 poses within ONE seed          -> trunk identical across the pool

Each arm repeats over its pools (5 pinned indices, 15 seeds) and an interface's pools are
averaged before interfaces are combined, so a 15-seed interface does not outvote a 5-index one.

CAPTURE IS A RATIO OF SUMS, (selected - pool mean) / (oracle - pool mean) summed over
interfaces, not the mean of per-interface ratios: those have near-zero denominators and are
unbounded. The pool mean is the baseline because it is what a random pick returns in
expectation, so a negative capture is a selector doing worse than choosing blind.

TWO READINGS. --tol sweeps the agreement tolerance at a floor on headroom (the headline
numbers). --strata drops the floor, matches at one tolerance and bands the surviving
interfaces by how much headroom they offer, which answers "does the gap close where there is
plenty to find?" without a floor deciding the answer in advance.

--holdout IS THE CHECK ON BOTH. The filter conditions on an oracle gain estimated from the
same pools that then supply the capture, and the per-interface standard error on that estimate
(~0.014 trunk, ~0.021 diffusion) is comparable to the tolerance. So the filter preferentially
keeps interfaces whose trunk gain drew low and whose diffusion gain drew high, and the capture
inherits the same draw. --holdout matches on the even-indexed pools and measures capture on the
odd-indexed ones, which breaks that shared draw. It does not restore matching -- the held-out
halves regress apart again -- so it is a check on whether a conclusion survives, not a better
estimator. The banded reading survives it; the tolerance sweep does not survive it cleanly.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from trunk_vs_diffusion_selectability import (MASTER_POSES, N, PINNED_IDS, cohort_of, load)

SELECTORS = [("iptm", "ipTM"), ("deeprank", "DeepRank-Ab")]
BANDS = [(0.00, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, np.inf)]


def pools_for(interface, pin, fre):
    """{arm: [(dockq, score), ...]} -- one pool per pinned index, one per seed."""
    seeds = np.sort(pin.seed.unique())[:N]
    trunk = []
    for pose in PINNED_IDS:
        r = pin[pin.pose.eq(pose)].set_index("seed").reindex(seeds)
        if r.dockq.isna().any() or r.score.isna().any():
            return None
        trunk.append((r.dockq.to_numpy(float), r.score.to_numpy(float)))
    diff = []
    for seed in np.sort(fre.seed.unique())[:N]:
        r = fre[fre.seed.eq(seed)].set_index("pose").reindex(MASTER_POSES)
        if r.dockq.isna().any() or r.score.isna().any():
            return None
        diff.append((r.dockq.to_numpy(float), r.score.to_numpy(float)))
    if len(trunk) != len(PINNED_IDS) or len(diff) != N:
        return None
    return {"trunk": trunk, "diffusion": diff}


def arm_numbers(pools):
    """(mean oracle gain, mean selected gain) over this arm's pools, baseline = pool mean."""
    o = [q.max() - q.mean() for q, _ in pools]
    s = [q[int(np.argmax(s_))] - q.mean() for q, s_ in pools]
    return float(np.mean(o)), float(np.mean(s))


def collect(frames, cohort, holdout=False):
    """One row per (interface, selector): oracle and selected gain on each arm.

    With `holdout`, the match columns come from the even-indexed pools and the capture columns
    from the odd-indexed ones, so the filter and the measurement never share a pool.
    """
    rows = []
    grouped = {}
    for key, (pin, fre) in frames.items():
        grouped[key] = ({k: v for k, v in pin[pin.interface.isin(cohort)].groupby("interface")},
                        {k: v for k, v in fre[fre.interface.isin(cohort)].groupby("interface")})
    for interface in cohort:
        per_selector = {}
        for key, label in SELECTORS:
            pin_g, fre_g = grouped[key]
            if interface not in pin_g or interface not in fre_g:
                break
            p = pools_for(interface, pin_g[interface], fre_g[interface])
            if p is None:
                break
            if holdout:
                per_selector[label] = {arm: (arm_numbers(v[0::2]), arm_numbers(v[1::2]))
                                       for arm, v in p.items()}
            else:
                per_selector[label] = {arm: (arm_numbers(v),) * 2 for arm, v in p.items()}
        if len(per_selector) != len(SELECTORS):
            continue
        for label, arms in per_selector.items():
            rows.append({"interface": interface, "selector": label,
                         "trunk_match": arms["trunk"][0][0],
                         "diff_match": arms["diffusion"][0][0],
                         "trunk_oracle": arms["trunk"][1][0],
                         "trunk_selected": arms["trunk"][1][1],
                         "diff_oracle": arms["diffusion"][1][0],
                         "diff_selected": arms["diffusion"][1][1]})
    return pd.DataFrame(rows)


def capture(g):
    """(trunk capture, diffusion capture) as ratios of sums over the rows given."""
    return (g.trunk_selected.sum() / g.trunk_oracle.sum(),
            g.diff_selected.sum() / g.diff_oracle.sum())


def report(d, tol, min_gain):
    """One matched cohort at (min_gain, tol); returns n and prints a line per selector."""
    keep = d[d[["trunk_match", "diff_match"]].min(axis=1).ge(min_gain)
             & (d.trunk_match - d.diff_match).abs().le(tol)]
    n = keep.interface.nunique()
    print(f"\ntol {tol:.2f}, min gain {min_gain:.2f}: n = {n} interfaces")
    if not n:
        return keep
    for _, label in SELECTORS:
        g = keep[keep.selector.eq(label)]
        t, f = capture(g)
        print(f"  {label:12s} trunk {t:6.1%} -> diffusion {f:6.1%}   ratio {f / t:5.2f}"
              f"   (oracle {g.trunk_oracle.mean():.4f} vs {g.diff_oracle.mean():.4f})")
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pinned-dockq", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-deeprank", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--tol", type=float, nargs="+", default=[0.02, 0.03, 0.05])
    ap.add_argument("--min-gain", type=float, default=0.10)
    ap.add_argument("--strata-tol", type=float, default=0.03)
    ap.add_argument("--holdout", action="store_true",
                    help="match on the even-indexed pools, measure capture on the odd ones")
    ap.add_argument("--stem", default="matched_pool_capture")
    a = ap.parse_args()

    frames = load(a.pinned_dockq, a.pinned_iptm, a.master, a.pinned_deeprank, a.roles)
    cohort = sorted(set.intersection(*[set(cohort_of(p, f)) for p, f in frames.values()]))
    d = collect(frames, cohort, holdout=a.holdout)
    if a.holdout:
        print("HELD OUT: the filter reads the even-indexed pools, capture the odd-indexed ones")
    print(f"{d.interface.nunique()} interfaces carry both arms complete for both selectors "
          f"({len({i.split('_')[0] for i in d.interface.unique()})} structures)")
    d.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)

    print("\n=== MATCHED POOL SIZE AND MATCHED HEADROOM ===")
    for tol in a.tol:
        report(d, tol, a.min_gain)

    print(f"\n=== STRATIFIED BY HEADROOM, matched to within {a.strata_tol:.2f}, no floor ===")
    m = d[(d.trunk_match - d.diff_match).abs().le(a.strata_tol)].copy()
    m["headroom"] = m[["trunk_match", "diff_match"]].mean(axis=1)
    print(f"{m.interface.nunique()} interfaces matched")
    for lo, hi in BANDS:
        b = m[m.headroom.ge(lo) & m.headroom.lt(hi)]
        n = b.interface.nunique()
        label = f"{lo:.2f}-{hi:.2f}" if np.isfinite(hi) else f"{lo:.2f}+"
        print(f"  {label:11s} n = {n:4d}", end="")
        for _, sel in SELECTORS:
            g = b[b.selector.eq(sel)]
            if len(g):
                t, f = capture(g)
                print(f"   {sel} {t:6.1%} -> {f:6.1%}", end="")
        print()
    print(f"\nwrote {a.stem}.csv")


if __name__ == "__main__":
    main()
