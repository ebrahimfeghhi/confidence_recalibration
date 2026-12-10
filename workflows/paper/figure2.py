"""Figure 2: what ipTM is actually responding to.

A shows the shape, B the share. A sweeps agreement inside four quality bands, so the vertical gap
between lines is what quality buys and the slope along a line is what typicality buys. B asks how
much of ipTM's variation each of the two accounts for, at three progressively narrower levels.

THEY ANSWER DIFFERENT HALVES OF ONE QUESTION and neither is sufficient alone. A could show a
strong agreement effect that applied to a negligible slice of ipTM's variance; B could show a
large R2 whose relationship was some unreadable shape. Together: ipTM responds to agreement over
most of the agreement range, and inside one seed that response is what little response there is.

PANEL A'S LEGEND SITS INSIDE ITS AXES, bottom right, rather than labelling each line at its right
end as the standalone version does. Beside panel B the right-end labels would run into B's y axis.
The bottom-right corner of A is empty because every line rises left to right. Its entries are
reversed so they read High to Incorrect, matching the top-to-bottom order of the lines themselves,
and each carries its DockQ range because nothing else in the figure defines the bands.

ONE STYLE FOR BOTH PANELS: gridlines instead of a left spine, grey tick labels, no tick marks.
Two panels of one figure differing in axis furniture reads as two figures pasted together.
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cohort import COHORT, read_paper_table  # noqa: E402
from iptm_by_agreement_and_quality import BANDS, COLORS, MARKERS  # noqa: E402
from iptm_variance_explained import EDGE, FILL, LEVELS, SETS  # noqa: E402
from iptm_vs_agreement import KNOTS, cluster_ols, ns_basis  # noqa: E402
from layout_check import assert_clean  # noqa: E402
from paper_style import FS, INK, panel, use  # noqa: E402

# WHAT THE FIGURE CALLS THINGS. Two axes of labelling, independent of each other and of the data:
# --score picks which selector is on the y axis, --neutral picks the vocabulary. Nothing here
# renames a dataframe column or a dict key -- `iptm`, the SETS names and the LEVELS names stay
# exactly as the panels index them -- so a relabel cannot silently reindex anything.
SCORE_NAME = {"iptm": "ipTM", "deeprank": "DeepRank-Ab"}
NEUTRAL_SCORE = {"iptm": "the score", "deeprank": "the second score"}
NEUTRAL_BAND = {"Incorrect (DockQ < 0.23)": "Incorrect (quality < 0.23)",
                "Acceptable (0.23–0.49)": "Acceptable (0.23–0.49)",
                "Medium (0.49–0.80)": "Medium (0.49–0.80)",
                "High (DockQ ≥ 0.80)": "High (quality ≥ 0.80)"}
NEUTRAL_LEVEL = {"All poses": "All candidates", "Same target": "Same example",
                 "Same seed": "Same blueprint"}
NEUTRAL_SET = {"DockQ": "Quality", "Agreement": "Agreement", "Both": "Both"}


def vocabulary(score, neutral):
    """Every piece of displayed text, in one dict, so no label is spelled twice."""
    y = NEUTRAL_SCORE[score] if neutral else SCORE_NAME[score]
    return {
        "y": y,
        "y_cap": y[0].upper() + y[1:],
        "xlabel_a": ("Agreement with the 14 sibling candidates (mean pairwise quality)"
                     if neutral else
                     "Agreement with the 14 sibling poses (mean pairwise DockQ)"),
        "ylabel_b": f"{y} variance explained (R\u00b2)",
        "band": (lambda b: NEUTRAL_BAND[b]) if neutral else (lambda b: b),
        "level": (lambda L: NEUTRAL_LEVEL[L]) if neutral else (lambda L: L),
        "set": (lambda n: NEUTRAL_SET[n]) if neutral else (lambda n: n),
        "unit": "candidates" if neutral else "poses",
        "group": "examples" if neutral else "structures",
        "quality": "quality" if neutral else "DockQ",
        "target": "example" if neutral else "target",
        "seed": "blueprint" if neutral else "seed",
        "cohort": ("" if neutral else "SAbDab2 free axis: "),
    }


def panel_a(ax, d, min_structures, V):
    d = d.copy()
    d["band"] = pd.cut(d.dockq, [b[1] for b in BANDS] + [np.inf],
                       labels=[b[0] for b in BANDS], right=False)
    d["bin"] = np.clip((d.agreement * 10).astype(int), 0, 9)
    per = d.groupby(["structure", "band", "bin"], observed=True).iptm.mean().reset_index()
    cells = (per.groupby(["band", "bin"], observed=True)
             .iptm.agg(mean="mean", sd="std", n="size").reset_index())
    cells["se"] = cells.sd / np.sqrt(cells.n)
    cells["centre"] = cells.bin / 10 + .05
    kept = cells[cells.n >= min_structures]
    for (label, _lo, _hi), colour, mk in zip(BANDS, COLORS, MARKERS):
        g = kept[kept.band == label].sort_values("bin")
        if g.empty:
            continue
        for r in np.split(g, np.where(np.diff(g.bin.to_numpy()) != 1)[0] + 1):
            x, y, se = r.centre.to_numpy(), r["mean"].to_numpy(), r.se.to_numpy()
            ax.fill_between(x, y - se, y + se, color=colour, alpha=.22, lw=0, zorder=1)
            ax.plot(x, y, color=colour, lw=1.7, marker=mk, ms=3.4, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(0, 1.01, .2),
           yticks=np.arange(0, 1.01, .2), ylabel=V["y_cap"], xlabel=V["xlabel_a"])
    panel(ax)
    # REVERSED, so the legend reads High to Incorrect like the lines do, and WITH the DockQ
    # ranges, which nothing else in the figure states.
    handles = [Line2D([], [], color=c, lw=1.7, marker=m, ms=3.4, label=V["band"](b[0]))
               for b, c, m in zip(BANDS, COLORS, MARKERS)][::-1]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7.2,
              handlelength=1.6, labelspacing=.35, borderaxespad=.6)
    return len(kept), len(cells)


def panel_b(ax, d, V):
    y = d.iptm.to_numpy(float)
    Sx, Sz = ns_basis(d.dockq.to_numpy(float), KNOTS), ns_basis(d.agreement.to_numpy(float), KNOTS)
    grp = d.structure.to_numpy()
    sid = (d[COHORT] + "/" + d.interface + "/" + d.seed.astype(str)).to_numpy()

    def dm(v, by):
        return v - pd.DataFrame(v).groupby(by).transform("mean").to_numpy().reshape(v.shape)

    vals = {}
    for level in LEVELS:
        by = {"All poses": None, "Same target": grp, "Same seed": sid}[level]
        yl, X1, X2 = (y, Sx, Sz) if by is None else (dm(y, by), dm(Sx, by), dm(Sz, by))
        pre = [np.ones(len(d))] if by is None else []
        for name, cols in (("DockQ", [X1]), ("Agreement", [X2]), ("Both", [X1, X2])):
            vals[(level, name)] = cluster_ols(np.column_stack(pre + cols), yl, grp)[2]
    m_str = d.groupby("structure").iptm.transform("mean").to_numpy()
    m_sd = d.groupby(pd.Series(sid)).iptm.transform("mean").to_numpy()
    ss = ((y - y.mean()) ** 2).sum()
    split = (((m_str - y.mean()) ** 2).sum() / ss, ((m_sd - m_str) ** 2).sum() / ss,
             ((y - m_sd) ** 2).sum() / ss)

    w, xs = .22, np.arange(len(LEVELS))
    for i, name in enumerate(SETS):
        v = [vals[(L, name)] for L in LEVELS]
        pos = xs + (i - 1) * w
        ax.bar(pos, v, w * .88, facecolor=FILL[name], edgecolor=EDGE[name],
               lw=1.6 if name == "Both" else 0, zorder=2)
        for p, val in zip(pos, v):
            ax.text(p, val + .013, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8,
                    color="#1A1A1A")
    ax.set(xticks=xs, xticklabels=[V["level"](L) for L in LEVELS], ylim=(0, .8),
           yticks=np.arange(0, .81, .2), ylabel=V["ylabel_b"])
    panel(ax)
    ax.legend(handles=[Patch(facecolor=FILL[n], edgecolor=EDGE[n],
                             lw=1.6 if n == "Both" else 0, label=V["set"](n)) for n in SETS],
              loc="upper right", frameon=False, fontsize=7.4, handlelength=1.4,
              labelspacing=.35, borderaxespad=.2)
    return vals, split


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE.parents[1] / "paper_v2" / "pose_agreement_free15.csv.gz")
    ap.add_argument("--grid", default=HERE.parents[1] / "paper_v2" / "controlled_grid_15x15_free15.csv.gz",
                    help="only read for --score deeprank, which is not in the agreement table")
    ap.add_argument("--score", choices=["iptm", "deeprank"], default="iptm",
                    help="which selector goes on the y axis. deeprank joins deeprank_dockq from "
                         "the grid and drops the poses it does not cover, so its cohort is "
                         "smaller and its numbers are not directly comparable to ipTM's.")
    ap.add_argument("--deeprank-max", type=float, default=2.0,
                    help="drop deeprank_dockq above this. The column is a DockQ prediction and "
                         "should sit in [0,1]; 18,281 values (7.6%%) overshoot mildly (median "
                         "1.065), which is ordinary regressor behaviour, but 186 (0.078%%) run "
                         "to 8.8e8 and alone drive panel B's R2 to 0.000. 2.0 keeps the "
                         "overshoot, whose removal would bias the high-quality band, and drops "
                         "only the corrupt tail. Figure 1 is unaffected because it ranks rather "
                         "than regresses. 0 disables the cut.")
    ap.add_argument("--min-structures", type=int, default=15)
    ap.add_argument("--neutral", action="store_true",
                    help="label the figure in domain-free words; the data is untouched")
    ap.add_argument("--stem", default="")
    a = ap.parse_args()

    V = vocabulary(a.score, a.neutral)
    stem = a.stem or ("figure2" + ("_deeprank" if a.score == "deeprank" else "")
                      + ("_neutral" if a.neutral else ""))

    d = read_paper_table(a.table, usecols=["structure", COHORT, "interface", "seed", "pose",
                                      "dockq", "iptm", "agreement"]).dropna(
        subset=["dockq", "iptm", "agreement"])
    if a.score == "deeprank":
        # THE COLUMN IS RENAMED TO iptm ON PURPOSE. Every label the reader sees comes from V, so
        # the panels can keep indexing one column name and the figure still says DeepRank-Ab.
        g = read_paper_table(a.grid, usecols=[COHORT, "structure", "interface", "seed", "pose",
                                         "deeprank_dockq"])
        before = len(d)
        d = d.drop(columns=["iptm"]).merge(
            g, on=[COHORT, "structure", "interface", "seed", "pose"], how="inner")
        d = d.dropna(subset=["deeprank_dockq"])
        if a.deeprank_max > 0:
            bad = d.deeprank_dockq > a.deeprank_max
            print(f"deeprank: dropping {int(bad.sum()):,} record(s) above {a.deeprank_max} "
                  f"(max {d.deeprank_dockq.max():.4g})")
            d = d[~bad]
        # RESET THE INDEX. panel_b builds its seed key as a fresh pd.Series and groups the frame
        # by it; dropping rows above leaves gaps in the index, the two misalign, and the variance
        # split comes out NaN while every other number looks fine.
        d = d.rename(columns={"deeprank_dockq": "iptm"}).reset_index(drop=True)
        print(f"deeprank join: {len(d):,} of {before:,} pose(s) kept "
              f"({len(d) / before:.1%} coverage)")
    print(f"{len(d):,} poses | {d.structure.nunique()} structures")

    use()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.35))
    fig.subplots_adjust(left=.062, right=.985, top=.875, bottom=.275, wspace=.235)
    kept, total = panel_a(axes[0], d, a.min_structures, V)
    vals, split = panel_b(axes[1], d, V)
    print(f"panel A: {kept} of {total} cells kept")
    print(f"panel B: " + ", ".join(f"{L}/{S} {vals[(L,S)]:.3f}" for L in LEVELS for S in SETS))

    sp = fig.subplotpars
    for tag, x in (("A", .012), ("B", .512)):
        fig.text(x, sp.top + .04, tag, fontsize=12, weight="bold", va="bottom")
    fig.text(.062, sp.top + .042,
             f"{V['y_cap']} rises with agreement at every {V['quality']} level",
             fontsize=9.6, weight="bold", va="bottom")
    fig.text(.562, sp.top + .042,
             f"Agreement explains {V['y']} as well as {V['quality']} does",
             fontsize=9.6, weight="bold", va="bottom")

    cap = textwrap.fill(
        f"{V['cohort']}{len(d):,} {V['unit']} across {d.structure.nunique()} {V['group']}. "
        f"Agreement is a {V['unit'][:-1]}'s mean pairwise {V['quality']} against the other 14 "
        f"{V['unit']} of its own {V['seed']}, so it contains no reference structure. (A) Each "
        f"point is the mean of per-{V['group'][:-1]} mean {V['y']} in that cell, so every "
        f"{V['target']} counts once; shading is ± 1 standard error across {V['group']}; cells "
        f"need {a.min_structures} {V['group']} and all {total} clear that. (B) Both predictors "
        "use the same natural cubic spline, knots at 0.23, 0.49 and 0.80 with boundaries at 0 "
        f"and 1, so neither has more flexibility. At the {V['target']} and {V['seed']} levels "
        f"R² is computed after removing each group's mean from {V['y']} and from the predictors, "
        f"so the three groups are shares of different totals: {split[0]:.0%} of {V['y']}'s "
        f"variance lies between {V['target']}s, {split[1]:.0%} between {V['seed']}s of one "
        f"{V['target']} and {split[2]:.1%} within a {V['seed']}.", width=182)
    fig.text(.062, .028, cap, fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {stem}.png")


if __name__ == "__main__":
    main()
