"""How much of ipTM's variation DockQ and agreement each explain, at three levels.

THE POINT. A coefficient says which way a predictor pushes; it does not say how much of the thing
there is to explain or how much either predictor accounts for. These nine R2 values do, and the
three levels are what make them interpretable: the same two predictors are asked the same question
about progressively narrower comparisons.

    all poses     raw values -- mostly "are easy targets scored higher than hard ones"
    same target   each structure's mean removed -- poses of one antibody-antigen pair
    same seed     each seed's mean removed -- poses sharing a trunk, which is the regime where
                  selection actually fails

EQUAL FLEXIBILITY, OR THE COMPARISON IS RIGGED. Agreement gets a natural spline with the same
knots as DockQ, not a linear term. Giving the control a curve and the competitor a line would let
any curvature in the agreement relationship go unexplained and understate it. The knots are the
same VALUES as well as the same count, which is meaningful here rather than arbitrary: agreement is
itself a DockQ, so 0.23, 0.49 and 0.80 mean the same thing on both axes.

R2 AFTER DEMEANING IS A WITHIN-GROUP R2. At the target and seed levels both the outcome and the
predictors have their group means removed, so the denominator is the variation that survives inside
a group, not the total. That is the whole reason the numbers fall so far: there is simply much less
ipTM variation inside one seed than across the dataset, and the question is what share of THAT a
predictor can account for.

NO ERROR BARS. Resampling structures would give intervals far narrower than the gaps being read --
244,710 poses over 542 structures -- so the printed values carry the result and bars would only add
ink. The staircase in iptm_vs_agreement.py already reports cluster-robust standard errors on the
coefficients these R2 values summarise.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from iptm_vs_agreement import KNOTS, cluster_ols, ns_basis  # noqa: E402
from layout_check import assert_clean  # noqa: E402

LEVELS = ["All poses", "Same target", "Same seed"]
SETS = ["DockQ", "Agreement", "Both"]
# Deliberately NOT the quality-band ramp of the other figure: these bars are predictor sets, not
# ordered quality, and reusing that palette would imply a relationship between the two figures
# that does not exist. "Both" is outlined because it is the union of the other two, not a third
# thing beside them.
# NEUTRAL, so this panel does not compete with the blue ramp beside it in Figure 2. Light grey
# against dark charcoal separates the two predictors by lightness alone, and "both" stays an
# outline because it is the union of the other two rather than a third thing beside them.
FILL = {"DockQ": "#B0B0B0", "Agreement": "#333333", "Both": "none"}
EDGE = {"DockQ": "#B0B0B0", "Agreement": "#333333", "Both": "#000000"}
GRID, TICK = "#E6E6E6", "#6B6B70"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--stem", default="iptm_variance_explained")
    a = ap.parse_args()

    d = pd.read_csv(a.table, usecols=["structure", "split", "interface", "seed", "pose",
                                      "dockq", "iptm", "agreement"])
    d = d.dropna(subset=["dockq", "iptm", "agreement"])
    y = d.iptm.to_numpy(float)
    Sx = ns_basis(d.dockq.to_numpy(float), KNOTS)
    Sz = ns_basis(d.agreement.to_numpy(float), KNOTS)
    grp = d.structure.to_numpy()
    seed_id = (d.split + "/" + d.interface + "/" + d.seed.astype(str)).to_numpy()
    print(f"{len(d):,} poses | {d.structure.nunique()} structures | "
          f"{len(np.unique(seed_id)):,} seeds | knots {KNOTS} on BOTH predictors\n")

    def demean(v, by):
        return v - pd.DataFrame(v).groupby(by).transform("mean").to_numpy().reshape(v.shape)

    rows = []
    for level in LEVELS:
        by = {"All poses": None, "Same target": grp, "Same seed": seed_id}[level]
        yl = y if by is None else demean(y, by)
        X1 = Sx if by is None else demean(Sx, by)
        X2 = Sz if by is None else demean(Sz, by)
        # The raw level needs an intercept; the demeaned levels have theirs absorbed.
        pre = [np.ones(len(d))] if by is None else []
        for name, cols in (("DockQ", [X1]), ("Agreement", [X2]), ("Both", [X1, X2])):
            _, _, r2 = cluster_ols(np.column_stack(pre + cols), yl, grp)
            rows.append(dict(level=level, predictors=name, r2=r2))
    r = pd.DataFrame(rows)
    r.to_csv(HERE / f"{a.stem}.csv", index=False)
    print(r.pivot(index="level", columns="predictors", values="r2")
          .reindex(LEVELS)[SETS].round(4).to_string())

    print("\nSANITY against the earlier run (agreement was LINEAR there, so small moves expected)")
    for level, want_both, want_dq, want_ag in (("All poses", .746, None, None),
                                               ("Same target", .572, None, None),
                                               ("Same seed", .128, .020, .122)):
        g = r[r.level == level].set_index("predictors").r2
        line = f"  {level:<12} both {g['Both']:.4f} vs {want_both:.3f}"
        if want_dq is not None:
            line += f" | dockq {g['DockQ']:.4f} vs {want_dq:.3f} | agreement {g['Agreement']:.4f} vs {want_ag:.3f}"
        print(line)

    # NESTED SUMS OF SQUARES, not a sum of three variances: the levels partition the total
    # exactly this way, so the three shares add to 1 by construction and can be read as a split.
    yv = d.iptm.to_numpy(float)
    m_str = d.groupby("structure").iptm.transform("mean").to_numpy()
    m_seed = d.groupby(pd.Series(seed_id)).iptm.transform("mean").to_numpy()
    ss = ((yv - yv.mean()) ** 2).sum()
    split = (((m_str - yv.mean()) ** 2).sum() / ss, ((m_seed - m_str) ** 2).sum() / ss,
             ((yv - m_seed) ** 2).sum() / ss)
    print(f"\nipTM VARIANCE SPLIT   between targets {split[0]:.1%} | between seeds within a "
          f"target {split[1]:.1%} | within a seed {split[2]:.1%}")
    iqr = {c: (lambda g: (g.quantile(.75) - g.quantile(.25)).median())(
        d.groupby(pd.Series(seed_id))[c]) for c in ("dockq", "agreement", "iptm")}
    print("WITHIN-SEED SPREAD (median of each seed's IQR)   "
          + " | ".join(f"{k} {v:.4f}" for k, v in iqr.items()))

    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    fig.subplots_adjust(left=.093, right=.985, top=.835, bottom=.285)
    # GRIDLINES INSTEAD OF A Y SPINE, and the axis stops at 0.8 because nothing reaches higher.
    # A 0-to-1 axis would spend a fifth of its height on empty space and flatten the three same-
    # seed bars, which are the ones the figure exists to show.
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    w, xs = .22, np.arange(len(LEVELS))
    for i, name in enumerate(SETS):
        v = [float(r[(r.level == L) & (r.predictors == name)].r2.iloc[0]) for L in LEVELS]
        pos = xs + (i - 1) * w
        ax.bar(pos, v, w * .88, facecolor=FILL[name], edgecolor=EDGE[name],
               lw=1.6 if name == "Both" else 0, zorder=2)
        for p, val in zip(pos, v):
            ax.text(p, val + .013, f"{val:.2f}", ha="center", va="bottom", fontsize=8.4,
                    color="#1A1A1A")
    ax.set(xticks=xs, xticklabels=LEVELS, ylim=(0, .8), yticks=np.arange(0, .81, .2),
           ylabel="ipTM variance explained (R²)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(width=0, length=0, pad=6, colors=TICK)
    ax.yaxis.label.set_color("#1A1A1A")
    handles = [Patch(facecolor=FILL[n], edgecolor=EDGE[n],
                     lw=1.6 if n == "Both" else 0, label=n) for n in SETS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.093, .905), ncol=3,
               frameon=False, handlelength=1.5, columnspacing=1.3, fontsize=8)
    fig.text(.093, .935, "What explains ipTM, and at which level", weight="bold",
             fontsize=10.5, va="bottom")
    # THE THREE GROUPS ARE FRACTIONS OF DIFFERENT TOTALS, so the caption says what those totals
    # are. Without it a reader compares bar heights across groups and concludes that ipTM is
    # better explained at the target level than the seed level, when the seed-level bars are
    # shares of 1.4% of ipTM's variance and the all-poses bars are shares of all of it.
    cap = textwrap.fill(
        f"SAbDab2 free axis, {len(d):,} poses across {d.structure.nunique()} structures. "
        "Both predictors use the same natural cubic spline form, knots at 0.23, 0.49 and 0.80 "
        "with boundaries at 0 and 1, so neither gets more flexibility than the other. At the "
        "target and seed levels R\u00b2 is computed after removing each group's mean from ipTM "
        "and from the predictors, so it is the share of the variation that survives inside a "
        f"group. Those shares are of different totals: {split[0]:.0%} of ipTM's variance lies "
        f"between targets, {split[1]:.0%} between seeds of one target and {split[2]:.1%} within "
        "a seed.", width=118)
    fig.text(.093, .028, cap, fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{a.stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"\n-> {a.stem}.png")


if __name__ == "__main__":
    main()
