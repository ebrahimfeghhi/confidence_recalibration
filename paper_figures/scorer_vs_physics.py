"""Do the learned scorers actually track physical plausibility, or only fail where it does?

THE ASSUMPTION UNDER TEST. ipTM and DeepRank-Ab both convert trunk diversity and miss diffusion
diversity, and so does every Rosetta descriptor that carries signal on the trunk axis. The
tempting reading is that the learned scorers are leaning on physical plausibility, which would
explain the shared failure in one stroke. But that is an inference from similar BEHAVIOUR, and
two mechanisms can degrade in the same place without being the same mechanism.

THE DIRECT TEST. Inside the same pools the selectors are scored on, correlate each scorer's
score against each physics descriptor -- not against DockQ. If ipTM rises on the poses with
better shape complementarity and less clash, it is reading something close to what Rosetta
reads, and the shared failure has one cause. If the correlation is near zero, the two fail in
the same place for different reasons and the simplifying assumption is wrong.

READ IN BOTH ARMS, because the interesting case is asymmetric: a scorer could track the physics
across trunks (where the physics is informative) and stop tracking it within one (where it is
not), which would say the scorer follows the physics only when the physics is right -- the
signature of a third thing driving both.

CONTROL: each scorer against DockQ in the same pools, so the physics correlations can be read
against how much the scorer tracks truth there rather than in the abstract.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from layout_check import assert_clean
from sc_value_as_selector import antigen_per_pose
from trunk_vs_diffusion_selectability import MASTER_POSES, N, PINNED_IDS

FEATURES = ["sc_value", "Ab_fa_rep", "Ag_fa_rep", "dG_separated", "total_score"]
# a LOW value means a better interface for all but sc_value; flip so "higher = more plausible"
FLIP = {"Ab_fa_rep": -1, "Ag_fa_rep": -1, "dG_separated": -1, "total_score": -1}


def rho(a, b):
    """Spearman of two 1-D arrays; nan if either is constant."""
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return (ra * rb).sum() / den if den > 0 else np.nan


# SHORT, ONE LINE, ROTATED. Two-line labels on six closely spaced ticks overlap their
# neighbours, which the layout check refuses; the full names are in the caption.
PRETTY = {"sc_value": "Shape fit", "Ab_fa_rep": "Ab clash", "Ag_fa_rep": "Ag clash",
          "dG_separated": "Binding dG", "total_score": "Total energy",
          "dockq": "DockQ"}
# SAME NAMES AS FIGURES 5 AND 8. "Trunk only"/"Noise only" described the mechanism but read as
# jargon and matched nothing else in the paper.
ARM_COLOR = {"Trunk diversity": "#4B2E83", "Diffusion diversity": "#5FA8DC"}


ARM_KEY = {"Trunk diversity": "Trunk only", "Diffusion diversity": "Noise only"}


def plot(r, n_iface, stem):
    """Each scorer against the physics and against truth, in both arms.

    DockQ is drawn last and set apart, because the comparison that matters is between a
    scorer's correlation with the PHYSICS and its correlation with the TRUTH in the same pools.
    A scorer sitting higher on the physics than on DockQ is following plausibility rather than
    quality, and that is a statement you can only read if both are on the same axis.
    """
    order = FEATURES + ["dockq"]
    x = np.arange(len(order), dtype=float)
    x[-1] += .55                                   # set truth apart from the five descriptors
    fig = plt.figure(figsize=(13.0, 4.25))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.26, 3.05, 0.62])
    top.text(.008, .35, "What each scorer correlates with, inside a pool of 15",
             fontsize=12, fontweight="bold", ha="left", va="center")
    axes = mid.subplots(1, 2, sharey=True)
    mid.subplots_adjust(left=.075, right=.988, top=.90, bottom=.30, wspace=.09)

    for ax, (scorer, label) in zip(axes, (("iptm", "ipTM"), ("deeprank_dockq", "DeepRank-Ab"))):
        for off, arm in ((-.19, "Trunk diversity"), (.19, "Diffusion diversity")):
            g = r[r.scorer.eq(scorer) & r.arm.eq(ARM_KEY[arm])]
            m = [g[g.target.eq(c)].rho.mean() for c in order]
            se = [g[g.target.eq(c)].rho.std(ddof=1) / np.sqrt(max(len(g[g.target.eq(c)]), 1))
                  for c in order]
            ax.bar(x + off, m, width=.36, color=ARM_COLOR[arm], label=arm, zorder=3)
            ax.errorbar(x + off, m, yerr=[1.96 * s for s in se], fmt="none",
                        ecolor="#333333", lw=.8, zorder=4)
        ax.axhline(0, color="#444444", lw=.9)
        ax.axvline(x[-1] - .78, color="#bbbbbb", lw=.9, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([PRETTY[c] for c in order], fontsize=8, rotation=25, ha="right")
        ax.set_title(label, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Spearman with the scorer,\ninside a pool of 15")
    # LEGEND IN THE TITLE BAND, not in an axes. Inside the panel it sat on the DockQ bars, and
    # the layout check compares text with text, so nothing caught it.
    handles, labels = axes[0].get_legend_handles_labels()
    top.legend(handles, labels, frameon=False, fontsize=9, ncol=2,
               loc="center right", bbox_to_anchor=(.995, .45))

    bot.text(.008, .99, "\n".join([
        f"SAbDab2, {n_iface} interfaces. Each bar is the mean over that interface's pools -- five pinned pose indices for the trunk arm, 15 seeds for the noise arm -- then over",
        "interfaces with equal weight; whiskers are 95% intervals. Trunk diversity varies the seed at one pinned pose index, so the diffusion noise is identical and only the trunk moves;",
        "diffusion diversity varies the pose within one seed, so the trunk is shared and only the noise moves. Shape fit is Lawrence-Colman shape complementarity; Ab and Ag clash are the Lennard-Jones repulsive terms on",
        "each side; binding dG is dG_separated and total energy the full REF2015 score. All are oriented so that HIGHER means more physically plausible. DockQ is on the same",
        "axis, set apart: a scorer whose bar is higher on a descriptor than on DockQ is tracking that descriptor more closely than it tracks pose quality.",
    ]), fontsize=7.0, ha="left", va="top")

    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afilter", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--pinned-deeprank", required=True)
    ap.add_argument("--stem", default="scorer_vs_physics")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    af = pd.read_csv(a.afilter).rename(columns={"sample": "pose"})
    d = link.merge(af, on=["pdb", "antigen", "seed", "pose"], how="inner")
    for f, s in FLIP.items():
        d[f] = s * d[f]

    # scorers: the free grid comes from the master, the pinned arm from its own two files
    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "iptm", "deeprank_dockq"])
    m = m[m.dataset.eq("sabdab")][["interface", "seed", "pose", "iptm", "deeprank_dockq"]]
    it = pd.read_csv(a.pinned_iptm, usecols=["iface", "seed", "sample", "iptm"]).rename(
        columns={"iface": "interface", "sample": "pose"})
    dr = pd.read_csv(a.pinned_deeprank, usecols=["pdb", "antigen", "seed", "sample",
                                                 "predicted_dockq"]).rename(
        columns={"sample": "pose", "predicted_dockq": "deeprank_dockq"})
    pin_scores = it.merge(d[["pdb", "antigen", "interface", "seed", "pose"]].drop_duplicates(),
                          on=["interface", "seed", "pose"], how="inner")
    pin_scores = pin_scores.merge(dr, on=["pdb", "antigen", "seed", "pose"], how="left")
    d = d.merge(pd.concat([m, pin_scores[["interface", "seed", "pose", "iptm",
                                          "deeprank_dockq"]]], ignore_index=True),
                on=["interface", "seed", "pose"], how="left")

    rows = []
    for interface, g in d.groupby("interface", sort=True):
        p, f = g[g.pose.isin(PINNED_IDS)], g[g.pose.isin(MASTER_POSES)]
        if p.seed.nunique() < N or f.seed.nunique() < N:
            continue
        arms = [("Trunk only", [s for _, s in p.groupby("pose") if len(s) >= N]),
                ("Noise only", [s for _, s in f.groupby("seed") if len(s) >= N])]
        for arm, pools in arms:
            if not pools:
                continue
            for scorer in ("iptm", "deeprank_dockq"):
                for target in FEATURES + ["dockq"]:
                    v = [rho(s[scorer].to_numpy(float), s[target].to_numpy(float))
                         for s in pools if s[scorer].notna().all()]
                    v = [x for x in v if np.isfinite(x)]
                    if v:
                        rows.append((interface, arm, scorer, target, float(np.mean(v))))

    r = pd.DataFrame(rows, columns=["interface", "arm", "scorer", "target", "rho"])
    r.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)
    n = r.interface.nunique()
    print(f"\n{n} interfaces. Spearman of each scorer against each quantity, inside the same "
          f"pools of 15.\nFeatures are oriented so HIGHER = more physically plausible.\n")
    for scorer, label in (("iptm", "ipTM"), ("deeprank_dockq", "DeepRank-Ab")):
        print(f"{label}")
        print(f"  {'quantity':16s} {'trunk only':>12s} {'noise only':>12s}")
        for target in FEATURES + ["dockq"]:
            g = r[r.scorer.eq(scorer) & r.target.eq(target)]
            t = g[g.arm.eq("Trunk only")].rho.mean()
            nz = g[g.arm.eq("Noise only")].rho.mean()
            mark = ""
            print(f"  {target:16s} {t:+12.3f} {nz:+12.3f}{mark}")
        print()
    plot(r, n, a.stem)
    print(f"wrote {a.stem}.csv")


if __name__ == "__main__":
    main()
