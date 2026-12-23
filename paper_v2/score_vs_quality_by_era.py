"""Does the BASE SCORE rank poses by quality differently in-fold and out-of-fold?

WHY THIS TABLE AND NOT THE AGREEMENT ONE. agreement_vs_dockq_scatter measures agreement against
quality. Both are properties of the poses: agreement is a DockQ among siblings and never passes
through the confidence head, so splitting it by release date cannot test a claim about what the
head learned. Replacing agreement with the base score (the shipped ipTM) is the matching test, and
it is the one reported here. The agreement column is carried alongside only as the contrast.

TWO LEVELS, because they ask different questions:
  * within interface  -- can the score rank every pose of one interface, across all its seeds?
  * within blueprint  -- can it rank the 15 poses of ONE (structure, seed)? This is the selection
                         decision actually made at inference, and the harder of the two.
Grouping is per INTERFACE, not per structure: DockQ is defined against an interface, and a
structure with several interfaces pools quantities of different difficulty if grouped by structure.

SPREAD IS THE CONFOUND AND IT IS MATCHED, NOT MENTIONED. A rank correlation is easier to measure
where the thing being ranked varies more, and in-fold interfaces turned out to have MORE
within-group DockQ spread (median sd 0.189 against 0.127), not less. An unmatched era comparison
therefore flatters whichever side spreads more, so every era comparison below is also reported
inside terciles of within-group DockQ spread.

THE TEST IS NAMED AND TWO-SIDED. Mann-Whitney U on the per-group rho values, two-sided, pre vs
post; it tests stochastic dominance over the whole distribution, which is why it can disagree with
a gap between medians when the distributions overlap heavily and the groups are unequal in size.
The median difference is therefore reported with a bootstrap CI beside the U p-value, and the mean
ranks are printed, so the two cannot be confused for each other again.

DATES are releases, not depositions -- _pdbx_audit_revision_history ordinal 1. --boundary-days
drops interfaces released within N days either side of the cutoff, where the two eras are least
separable.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

HERE = Path(__file__).resolve().parent
DATES = HERE.parent / "extra_training" / "analysis" / "release_dates.csv"
MIN_POSES = 10          # a rho on fewer poses than this is noise
MIN_DISTINCT = 3        # need some variation in both quantities


def per_group(d, keys, score):
    out = []
    for k, g in d.groupby(keys):
        if len(g) < MIN_POSES:
            continue
        if g.dockq.nunique() < MIN_DISTINCT or g[score].nunique() < MIN_DISTINCT:
            continue
        r = spearmanr(g[score], g.dockq)[0]
        if np.isfinite(r):
            out.append({"key": k, "era": g.era.iloc[0], "rho": r,
                        "dq_sd": g.dockq.std(), "dq_mean": g.dockq.mean(), "n": len(g)})
    return pd.DataFrame(out)


def boot_median_diff(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    d = [np.median(rng.choice(a, a.size, True)) - np.median(rng.choice(b, b.size, True))
         for _ in range(n)]
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def compare(p, label):
    a = p[p.era == "pre"].rho.to_numpy()
    b = p[p.era == "post"].rho.to_numpy()
    if len(a) < 4 or len(b) < 4:
        print(f"  {label}: too few groups (pre {len(a)}, post {len(b)})")
        return
    u = mannwhitneyu(a, b, alternative="two-sided")
    allr = np.concatenate([a, b])
    ranks = pd.Series(allr).rank().to_numpy()
    lo, hi = boot_median_diff(a, b)
    print(f"  {label}")
    print(f"    pre : median rho {np.median(a):+.3f}  IQR [{np.percentile(a,25):+.3f},"
          f"{np.percentile(a,75):+.3f}]  n {len(a):4d}  mean rank {ranks[:len(a)].mean():7.1f}")
    print(f"    post: median rho {np.median(b):+.3f}  IQR [{np.percentile(b,25):+.3f},"
          f"{np.percentile(b,75):+.3f}]  n {len(b):4d}  mean rank {ranks[len(a):].mean():7.1f}")
    print(f"    pre - post median {np.median(a)-np.median(b):+.3f} "
          f"[95% CI {lo:+.3f},{hi:+.3f}] | Mann-Whitney U two-sided p={u.pvalue:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--cutoff", default="2021-09-30")
    ap.add_argument("--boundary-days", type=int, default=0)
    a = ap.parse_args()

    d = pd.read_csv(a.table).dropna(subset=["dockq", "iptm", "agreement"])
    rel = {r["structure"]: r["release_date"] for r in csv.DictReader(open(DATES))}
    d["date"] = pd.to_datetime(d.structure.map(rel))
    cut = pd.Timestamp(a.cutoff)
    miss = d.date.isna().sum()
    d = d.dropna(subset=["date"])
    d["era"] = np.where(d.date < cut, "pre", "post")
    if a.boundary_days:
        keep = (d.date - cut).dt.days.abs() > a.boundary_days
        print(f"  boundary +-{a.boundary_days}d drops {d.structure[~keep].nunique()} structure(s)")
        d = d[keep]
    print(f"  {len(d):,} poses | {d.structure.nunique()} structures | "
          f"{d.groupby(['structure','interface']).ngroups} interfaces | undated poses {miss:,}")
    for era in ("pre", "post"):
        g = d[d.era == era]
        print(f"    {era:4s}: {g.structure.nunique():3d} structures, {len(g):7,d} poses, "
              f"mean DockQ {g.dockq.mean():.3f}, mean ipTM {g.iptm.mean():.3f}")

    for score in ("iptm", "agreement"):
        for keys, lvl in ((["structure", "interface"], "within interface"),
                          (["structure", "interface", "seed"], "within blueprint")):
            p = per_group(d, keys, score)
            print(f"\n=== {score.upper()} vs DockQ, {lvl} ===")
            compare(p, "all groups")
            p = p.assign(band=pd.qcut(p.dq_sd, 3, labels=["low sd", "mid sd", "high sd"]))
            for b in ["low sd", "mid sd", "high sd"]:
                compare(p[p.band == b], f"{b} (matched spread)")


if __name__ == "__main__":
    main()
