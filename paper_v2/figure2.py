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
from iptm_by_agreement_and_quality import BANDS, COLORS, MARKERS  # noqa: E402
from iptm_variance_explained import EDGE, FILL, GRID, LEVELS, SETS, TICK  # noqa: E402
from iptm_vs_agreement import KNOTS, cluster_ols, ns_basis  # noqa: E402
from layout_check import assert_clean  # noqa: E402


def panel_a(ax, d, min_structures):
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
    ax.set_axisbelow(True)
    for (label, _lo, _hi), colour, mk in zip(BANDS, COLORS, MARKERS):
        g = kept[kept.band == label].sort_values("bin")
        if g.empty:
            continue
        for r in np.split(g, np.where(np.diff(g.bin.to_numpy()) != 1)[0] + 1):
            x, y, se = r.centre.to_numpy(), r["mean"].to_numpy(), r.se.to_numpy()
            ax.fill_between(x, y - se, y + se, color=colour, alpha=.22, lw=0, zorder=1)
            ax.plot(x, y, color=colour, lw=1.7, marker=mk, ms=3.4, zorder=2)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(0, 1.01, .2),
           yticks=np.arange(0, 1.01, .2), ylabel="ipTM",
           xlabel="Agreement with the 14 sibling poses (mean pairwise DockQ)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(width=0, length=0, pad=6, colors=TICK)
    ax.xaxis.label.set_color("#1A1A1A")
    ax.yaxis.label.set_color("#1A1A1A")
    # REVERSED, so the legend reads High to Incorrect like the lines do, and WITH the DockQ
    # ranges, which nothing else in the figure states.
    handles = [Line2D([], [], color=c, lw=1.7, marker=m, ms=3.4, label=b[0])
               for b, c, m in zip(BANDS, COLORS, MARKERS)][::-1]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=7.2,
              handlelength=1.6, labelspacing=.35, borderaxespad=.6)
    return len(kept), len(cells)


def panel_b(ax, d):
    y = d.iptm.to_numpy(float)
    Sx, Sz = ns_basis(d.dockq.to_numpy(float), KNOTS), ns_basis(d.agreement.to_numpy(float), KNOTS)
    grp = d.structure.to_numpy()
    sid = (d.split + "/" + d.interface + "/" + d.seed.astype(str)).to_numpy()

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

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    w, xs = .22, np.arange(len(LEVELS))
    for i, name in enumerate(SETS):
        v = [vals[(L, name)] for L in LEVELS]
        pos = xs + (i - 1) * w
        ax.bar(pos, v, w * .88, facecolor=FILL[name], edgecolor=EDGE[name],
               lw=1.6 if name == "Both" else 0, zorder=2)
        for p, val in zip(pos, v):
            ax.text(p, val + .013, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8,
                    color="#1A1A1A")
    ax.set(xticks=xs, xticklabels=LEVELS, ylim=(0, .8), yticks=np.arange(0, .81, .2),
           ylabel="ipTM variance explained (R²)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(width=0, length=0, pad=6, colors=TICK)
    ax.yaxis.label.set_color("#1A1A1A")
    ax.legend(handles=[Patch(facecolor=FILL[n], edgecolor=EDGE[n],
                             lw=1.6 if n == "Both" else 0, label=n) for n in SETS],
              loc="upper right", frameon=False, fontsize=7.4, handlelength=1.4,
              labelspacing=.35, borderaxespad=.2)
    return vals, split


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--min-structures", type=int, default=15)
    ap.add_argument("--stem", default="figure2")
    a = ap.parse_args()

    d = pd.read_csv(a.table, usecols=["structure", "split", "interface", "seed", "pose",
                                      "dockq", "iptm", "agreement"]).dropna(
        subset=["dockq", "iptm", "agreement"])
    print(f"{len(d):,} poses | {d.structure.nunique()} structures")

    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.35))
    fig.subplots_adjust(left=.062, right=.985, top=.875, bottom=.275, wspace=.235)
    kept, total = panel_a(axes[0], d, a.min_structures)
    vals, split = panel_b(axes[1], d)
    print(f"panel A: {kept} of {total} cells kept")
    print(f"panel B: " + ", ".join(f"{L}/{S} {vals[(L,S)]:.3f}" for L in LEVELS for S in SETS))

    sp = fig.subplotpars
    for tag, x in (("A", .012), ("B", .512)):
        fig.text(x, sp.top + .04, tag, fontsize=12, weight="bold", va="bottom")
    fig.text(.062, sp.top + .042, "ipTM rises with agreement at every quality level",
             fontsize=9.6, weight="bold", va="bottom")
    fig.text(.562, sp.top + .042, "Agreement explains ipTM as well as quality does",
             fontsize=9.6, weight="bold", va="bottom")

    cap = textwrap.fill(
        f"SAbDab2 free axis: {len(d):,} poses across {d.structure.nunique()} structures. "
        "Agreement is a pose's mean pairwise DockQ against the other 14 poses of its own seed, so "
        "it contains no reference structure. (A) Each point is the mean of per-structure mean "
        f"ipTM in that cell, so every target counts once; shading is ± 1 standard error "
        f"across structures; cells need {a.min_structures} structures and all {total} clear that. "
        "(B) Both predictors use the same natural cubic spline, knots at 0.23, 0.49 and 0.80 with "
        "boundaries at 0 and 1, so neither has more flexibility. At the target and seed levels "
        "R² is computed after removing each group's mean from ipTM and from the predictors, "
        f"so the three groups are shares of different totals: {split[0]:.0%} of ipTM's variance "
        f"lies between targets, {split[1]:.0%} between seeds of one target and {split[2]:.1%} "
        "within a seed.", width=182)
    fig.text(.062, .028, cap, fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{a.stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
