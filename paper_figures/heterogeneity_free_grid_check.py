"""Does the trunk-vs-diffusion gain anticorrelation reproduce on the full free grid?

WHY THIS EXISTS. Earlier this week I reported that across 946 SAbDab2 interfaces the gain from
adding seeds and the gain from adding poses inside a seed were ANTICORRELATED (r = -0.265, with
only 21 interfaces gaining on both axes), and read that as the two kinds of headroom living on
different interfaces. interface_heterogeneity_selector_gap.py, run on the pinned cohort, gets
the opposite sign (+0.49 raw, +0.43 partialled on the one-candidate baseline). Before either
number goes in a report, the disagreement has to be located. Two differences are candidates:

  COHORT   946 free-grid interfaces vs the ~200 that pinned generation has reached so far, and
           units are generated in size order, so the pinned cohort is the small end.
  CEILING  an interface already at DockQ 0.9 cannot gain on either axis, which squeezes both
           gains towards zero together; whether that was controlled changes the sign of what
           an association measure reports.

WHAT THIS SCRIPT DOES. It measures both gains on the free grid alone -- no pinned poses, so the
cohort is the full 946 -- and reports the correlation raw, with the baseline partialled out, and
inside each baseline quartile. If the sign flips once the ceiling is controlled, the earlier
number was ceiling contamination and the cohort is irrelevant. If the raw sign stays negative
here, the two cohorts genuinely differ and the pinned-cohort number cannot be quoted for the
whole set.

THE TWO ARMS ARE NOT MATCHED HERE, deliberately. On the free grid the seed arm varies the trunk
AND the diffusion noise together, because every seed draws its own noise; only the pinned run
separates them. That is the contrast the -0.265 was measured in, and reproducing a number means
reproducing its contrast.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

N = 15
DRAWS = 300
POSES = np.array([*range(5), *range(100, 110)])


def gains(master, seed_hi=N):
    """Per interface: baseline DockQ, trunk (seed-axis) oracle gain, diffusion oracle gain."""
    fre = pd.read_csv(master, usecols=["dataset", "interface", "seed", "pose", "pose_set", "dockq"])
    keep = fre.dataset.eq("sabdab") & (
        (fre.pose_set.eq("orig") & fre.pose.between(0, 4)) |
        (fre.pose_set.eq("regen") & fre.pose.between(100, 109)))
    fre = fre[keep].dropna(subset=["dockq"])

    rows = []
    rng = np.random.default_rng(0)
    for iface, g in fre.groupby("interface", sort=True):
        piv = g.pivot_table(index="seed", columns="pose", values="dockq")
        piv = piv.reindex(columns=POSES)
        if piv.shape[0] < seed_hi or piv.isna().any().any():
            continue
        q = piv.to_numpy()[:seed_hi]                      # seeds x poses
        ns, npo = q.shape

        # Seed arm: one random pose per seed, oracle over all 15 seeds, minus one seed alone.
        pick = rng.integers(npo, size=(DRAWS, ns))
        drawn = np.take_along_axis(q, pick, axis=1)[:, 0].reshape(DRAWS, ns) if False else \
                q[np.arange(ns)[None, :], pick]
        base_seed = drawn[:, 0]
        trunk = (drawn.max(axis=1) - base_seed).mean()

        # Diffusion arm: one random seed, oracle over its 15 poses, minus one pose of that seed.
        s = rng.integers(ns, size=DRAWS)
        p0 = rng.integers(npo, size=DRAWS)
        base_pose = q[s, p0]
        diff = (q[s].max(axis=1) - base_pose).mean()

        rows.append((iface, base_seed.mean(), trunk, diff))
    return pd.DataFrame(rows, columns=["interface", "baseline", "trunk_gain", "diff_gain"])


def report(df, label):
    r_raw = stats.spearmanr(df.trunk_gain, df.diff_gain).statistic
    both = int(((df.trunk_gain > 0.01) & (df.diff_gain > 0.01)).sum())
    print(f"\n{label}: {len(df)} interfaces")
    print(f"  raw Spearman(trunk gain, diffusion gain)   {r_raw:+.3f}")
    print(f"  Pearson                                     "
          f"{stats.pearsonr(df.trunk_gain, df.diff_gain).statistic:+.3f}")
    print(f"  gaining >0.01 on BOTH axes                  {both} of {len(df)}")

    # Partial out the one-candidate baseline: the ceiling control.
    rk = df[["trunk_gain", "diff_gain", "baseline"]].rank()
    res = {}
    for c in ("trunk_gain", "diff_gain"):
        b = np.polyfit(rk.baseline, rk[c], 1)
        res[c] = rk[c] - np.polyval(b, rk.baseline)
    print(f"  partialled on baseline DockQ                "
          f"{stats.pearsonr(res['trunk_gain'], res['diff_gain']).statistic:+.3f}")

    df = df.assign(qt=pd.qcut(df.baseline, 4, labels=["Q1", "Q2", "Q3", "Q4"]))
    for qt, g in df.groupby("qt", observed=True):
        print(f"    {qt} baseline {g.baseline.mean():.3f}  n={len(g):3d}  "
              f"r={stats.spearmanr(g.trunk_gain, g.diff_gain).statistic:+.3f}  "
              f"trunk {g.trunk_gain.mean():+.4f}  diffusion {g.diff_gain.mean():+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-dockq", help="if given, also report the pinned sub-cohort alone")
    a = ap.parse_args()

    df = gains(a.master)
    report(df, "FULL FREE GRID")
    df.to_csv(Path(__file__).resolve().parent / "heterogeneity_free_grid_check.csv", index=False)

    if a.pinned_dockq:
        pin = pd.read_csv(a.pinned_dockq, usecols=["iface"])
        sub = df[df.interface.isin(set(pin.iface.unique()))]
        report(sub, "FREE GRID, restricted to interfaces pinned generation has reached")
