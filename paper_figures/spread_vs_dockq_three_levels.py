"""Is pose spread -- measured WITHOUT ground truth -- correlated with lower DockQ, and at which scale?

THE QUESTION. ipTM's one within-seed signal is consistency between the pose and its trunk, read at
-0.312 against ag_dev_q75 while reading DockQ itself at only +0.082. That looks like a bias, but it
need not be one: if poses that deviate from their trunk's preferred shape really are worse, then the
head learned a valid rule and the within-seed failure is that rule holding at some scales and not
others. This script asks whether the rule is valid, separately at each scale.

WHY THREE LEVELS AND NOT ONE CORRELATION. A hard structure has both high pose spread and low DockQ,
so a correlation pooled over all 212,850 poses is driven by between-structure differences and says
nothing about the scale ipTM is applied at. Worse, it would come out strongly negative and look like
confirmation. The confound is removed by construction rather than by a covariate: each level is
computed inside the level above it.

    between interfaces   one point per interface   does an interface's mean spread track its mean DockQ
    between seeds        one point per seed,       does a seed's spread track that seed's mean DockQ
                         correlated within an interface, then averaged over interfaces
    within one seed      one point per pose,       does a pose's deviation from its 14 siblings
                         correlated within a seed, then averaged over seeds   track its own DockQ

SPREAD CARRIES NO GROUND TRUTH. centrality_within is minus the mean pairwise antibody-frame RMSD
from a pose to the other 14 poses of its seed, self excluded, so -centrality_within is that pose's
distance from its own siblings. A seed's spread is the mean of that over its poses; an interface's
is the mean over its seeds. Nothing here has seen the reference structure, which is the whole point
-- this is a quantity the confidence head could in principle compute at inference.

ag_dev_q75 is reported beside it as a second, differently-constructed spread metric: the 75th
percentile over rim residues of how far the pose's antigen contact profile sits from its seed's
15-pose mean. Agreement between two metrics built from different geometry is the robustness check,
rather than a bootstrap over one of them.

SPEARMAN, and the mean of per-group Spearmans at the lower two levels. Per-group-then-average is
what keeps the level above from leaking in: a seed's correlation cannot be influenced by any other
seed. The median and the fraction of groups below zero are printed with the mean because a mean of
correlations hides a bimodal spread, and the finding should be readable off the three numbers
without trusting a model.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METRICS = {"pairwise RMSD to siblings": "dev_pose", "antigen rim deviation": "ag_dev_q75"}


def per_group(df, keys, x, y, min_n):
    """Mean/median Spearman of x vs y computed inside each group, and the share below zero."""
    rs = []
    for _, g in df.groupby(keys, sort=False):
        g = g[[x, y]].dropna()
        if len(g) < min_n or g[x].nunique() < 2 or g[y].nunique() < 2:
            continue
        r = spearmanr(g[x], g[y]).statistic
        if np.isfinite(r):
            rs.append(r)
    rs = np.array(rs)
    if not len(rs):
        return None
    return dict(n=len(rs), mean=rs.mean(), median=float(np.median(rs)),
                frac_neg=float((rs < 0).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", default="paper_figures/pose_geometry_readouts_full.csv.gz")
    ap.add_argument("--min-poses", type=int, default=5, help="poses needed to correlate in a seed")
    ap.add_argument("--min-seeds", type=int, default=5, help="seeds needed to correlate in an interface")
    ap.add_argument("--min-interfaces", type=int, default=5)
    a = ap.parse_args()

    d = pd.read_csv(a.table)
    d["dev_pose"] = -d["centrality_within"]
    d = d.dropna(subset=["dockq"])
    print(f"{len(d):,} poses | {d.interface.nunique():,} interfaces | "
          f"{d.groupby(['interface', 'seed']).ngroups:,} seeds\n")

    for label, col in METRICS.items():
        print(f"=== spread metric: {label}  ({col}) ===")
        # LEVEL 3, within one seed: the pose's own deviation against its own DockQ.
        w = per_group(d, ["interface", "seed"], col, "dockq", a.min_poses)
        # LEVEL 2, between seeds inside an interface. A seed's spread is the mean of the
        # pose-level metric over its poses; its DockQ is the mean over the same poses.
        seed = d.groupby(["interface", "seed"]).agg(spread=(col, "mean"),
                                                    dockq=("dockq", "mean"),
                                                    iptm=("iptm", "mean")).reset_index()
        b = per_group(seed, ["interface"], "spread", "dockq", a.min_seeds)
        # LEVEL 1, between interfaces: one point each, so a single correlation, not an average.
        iface = seed.groupby("interface").agg(spread=("spread", "mean"),
                                              dockq=("dockq", "mean")).reset_index()
        t = spearmanr(iface.spread, iface.dockq)
        print(f"  between interfaces      rho {t.statistic:+.3f}   (n={len(iface)} interfaces, "
              f"p={t.pvalue:.1e})")
        for name, r in (("between seeds, within an interface", b), ("within one seed", w)):
            print(f"  {name:<24}rho {r['mean']:+.3f}   (median {r['median']:+.3f}, "
                  f"{r['frac_neg']:.0%} of {r['n']:,} groups negative)")
        print()

    # WHERE ipTM'S OWN SIGNAL LIVES, on the same three levels and the same rows. This is what makes
    # the answer interpretable: if spread tracks DockQ at the top two levels and not the bottom one,
    # and ipTM tracks DockQ in the same pattern, then the head learned a rule that is valid where
    # its training variance is and is being applied where it is not.
    print("=== for comparison: ipTM vs DockQ on the same three levels ===")
    w = per_group(d, ["interface", "seed"], "iptm", "dockq", a.min_poses)
    seed = d.groupby(["interface", "seed"]).agg(iptm=("iptm", "mean"),
                                                dockq=("dockq", "mean")).reset_index()
    b = per_group(seed, ["interface"], "iptm", "dockq", a.min_seeds)
    iface = seed.groupby("interface").agg(iptm=("iptm", "mean"), dockq=("dockq", "mean")).reset_index()
    t = spearmanr(iface.iptm, iface.dockq)
    print(f"  between interfaces      rho {t.statistic:+.3f}   (n={len(iface)} interfaces)")
    for name, r in (("between seeds, within an interface", b), ("within one seed", w)):
        print(f"  {name:<24}rho {r['mean']:+.3f}   (median {r['median']:+.3f}, "
              f"{r['frac_neg']:.0%} of {r['n']:,} groups negative)")


if __name__ == "__main__":
    main()
