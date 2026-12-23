"""Five untrained physics selectors, one panel each, in Figure 5's construction.

WHY ONE FIGURE. Each of the five Rosetta descriptors that clears |rho| = 0.15 under trunk
diversity reproduces the selection gap on its own. Shown separately that reads as five results;
shown together it reads as one, which is what it is: the gap does not depend on which physical
quantity you pick, so it is not a property of any particular scorer or feature.

THE PANELS ARE THE MEAN-DockQ COLUMN of Figure 5, repeated per selector. The acceptable- and
medium-quality columns tell the same story and are in the per-feature figures; five selectors
times three metrics would be fifteen panels saying one thing.

ONE SHARED COHORT. The five descriptors are not missing on exactly the same poses, so run
separately they land on cohorts of 673 to 719 interfaces. Here the intersection is used, so a
difference between panels is the selector and never the set of interfaces.

HIGHER IS NOT ALWAYS BETTER. The selector takes the highest score, so the four descriptors
where low is good -- both clash terms, the binding energy and the total energy -- are negated.
Run without that they return large negative gains, which is the selector picking the worst pose
on purpose rather than a finding about the poses.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from layout_check import assert_clean
from sc_value_as_selector import antigen_per_pose
from trunk_vs_diffusion_selectability import (COLORS, MASTER_POSES, N, PINNED_IDS, cohort_of,
                                              compute, matched_bracket, tidy)

# (column, negate, label) -- negate where a LOW value means a better interface
FEATURES = [("sc_value", False, "Shape complementarity"),
            ("Ab_fa_rep", True, "Antibody steric clash"),
            ("Ag_fa_rep", True, "Antigen steric clash"),
            ("dG_separated", True, "Predicted binding energy"),
            ("total_score", True, "Total Rosetta energy")]


def frames_for(link, af, feature, negate):
    a = af[["pdb", "antigen", "seed", "sample", feature]].rename(
        columns={"sample": "pose", feature: "score"}).dropna(subset=["score"])
    if negate:
        a = a.assign(score=-a.score)
    d = link.merge(a, on=["pdb", "antigen", "seed", "pose"], how="inner")
    return (d[d.pose.isin(PINNED_IDS)][["interface", "seed", "pose", "dockq", "score"]],
            d[d.pose.isin(MASTER_POSES)][["interface", "seed", "pose", "dockq", "score"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afilter", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--stem", default="physics_selectors_panel")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    af = pd.read_csv(a.afilter)

    built, cohorts = {}, []
    for feature, negate, _ in FEATURES:
        pin, fre = frames_for(link, af, feature, negate)
        built[feature] = (pin, fre)
        c = set(cohort_of(pin, fre))
        cohorts.append(c)
        print(f"  {feature:14s} own cohort {len(c)}")
    cohort = sorted(set.intersection(*cohorts))
    n_struct = len({i.split("_")[0] for i in cohort})
    print(f"SHARED COHORT: {len(cohort)} interfaces, {n_struct} structures")

    rows = []
    for feature, _, _ in FEATURES:
        trunk, diff = compute(*built[feature], cohort)
        rows.append(tidy(trunk, diff, feature))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(14.5, 3.9), layout="constrained")
    fig.get_layout_engine().set(h_pad=.03, w_pad=.06, hspace=.0, wspace=.0)
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.34, 3.05, 0.78])
    head.text(.004, .35,
              "Every physics quantity that ranks poses across trunks fails to rank them within one",
              fontsize=12.5, fontweight="bold", ha="left", va="center")
    axes = body.subplots(1, len(FEATURES), sharey=True)
    body.subplots_adjust(left=.045, right=.995, top=.86, bottom=.21, wspace=.20)

    top = df[df.metric.eq("Mean DockQ")].oracle_gain.max() * 1.06
    for ax, (feature, _, label) in zip(axes, FEATURES):
        d = df[df.selector.eq(feature) & df.metric.eq("Mean DockQ")]
        for arm in ("Trunk diversity", "Diffusion diversity"):
            g = d[d.arm.eq(arm)].sort_values("pool")
            ax.plot(g.oracle_gain, g.selected_gain, color=COLORS[arm], lw=2.1, zorder=3)
            ax.fill_between(g.oracle_gain, g.selected_lo, g.selected_hi,
                            color=COLORS[arm], alpha=.18, lw=0, zorder=2)
        ax.plot([0, top], [0, top], ls=":", color="#999999", lw=.9, zorder=1)
        x, lo, hi = matched_bracket(d)
        ax.annotate("", xy=(x, hi), xytext=(x, lo),
                    arrowprops=dict(arrowstyle="<->", lw=.9, color="#333333"))
        ax.text(x - top * .035, (lo + hi) / 2, f"+{hi - lo:.3f}", fontsize=8.5,
                ha="right", va="center")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        # DROP THE TOP TICK. Five equal panels sit close enough that one panel's last x label
        # and the next panel's first collide -- which the layout check catches rather than
        # letting it ship. Ticks stop short of the view limit instead.
        ticks = [v for v in np.arange(0, top, .1) if v <= top - .06]
        ax.set_xticks(np.round(ticks, 2))
        ax.set_yticks(np.round(ticks, 2))
        ax.set_title(label, loc="left", fontsize=9.5)
        ax.set_xlabel("Oracle gain over one candidate")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Selected gain")
    axes[0].plot([], [], color=COLORS["Trunk diversity"], lw=2.1, label="Trunk diversity")
    axes[0].plot([], [], color=COLORS["Diffusion diversity"], lw=2.1, label="Diffusion diversity")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")

    caption = "\n".join([
        f"SAbDab2, {len(cohort):,} interfaces across {n_struct} structures -- the cohort all five descriptors cover, so every panel uses the same interfaces. Each selector is one Rosetta number with no weights and nothing fitted; the four where a LOW",
        "value means a better interface are negated so the selector still takes the best pose. Trunk diversity varies seeds at one pinned pose index, so the diffusion noise is identical across the pool; diffusion diversity varies poses within one seed,",
        "so the trunk is identical. Both are measured against a one-candidate baseline over 300 draws as the pool grows from 1 to 15. Bands span the 5 pinned indices and the 15 seeds. The dotted diagonal is perfect selection, and the bracket is the",
        "extra DockQ trunk diversity yields at the oracle gain the diffusion arm reaches. Descriptors are joined per pose by the antigen chain the structural comparison used, so an antigen in several copies is read from the copy that pose was scored against.",
    ])
    foot.text(.004, .92, caption, fontsize=6.6, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")
    for feature, _, label in FEATURES:
        d = df[df.selector.eq(feature) & df.metric.eq("Mean DockQ")]
        x, lo, hi = matched_bracket(d)
        print(f"  {label:26s} trunk {hi:+.4f}  diffusion {lo:+.4f}  gap {hi - lo:+.4f}")


if __name__ == "__main__":
    main()
