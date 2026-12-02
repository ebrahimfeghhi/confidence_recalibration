"""Figure 1: what each axis of diversity buys, and what ipTM converts of it.

TWO PANELS, ONE COHORT, ONE DRAW SCHEME. A is seed scaling at one pose per seed -- the trunk
changes down the pool and the diffusion draw is a single sample per trunk. B is pose scaling
within one seed -- the trunk is held fixed and only the diffusion noise changes. They are mirror
images of each other and are computed by the same function, so an edit cannot move one without the
other.

WHY THEY BELONG IN ONE FIGURE. Separately each is a scaling curve; together they are the result.
The oracle rises on both axes, so both kinds of diversity produce better poses; ipTM follows on A
and does not on B. The gap between the two blue curves at N=15 is the paper's subject.

THE Y AXIS IS SHARED DOWN EACH COLUMN, which is the point of putting the rows together. The main
comparison is between rows, and on independent scales B's oracle looks as steep as A's even though
its gain is half of it (+0.117 against +0.222). A shared axis makes that visible without reading
tick labels, at the cost of B occupying less of its panel -- which is itself the result.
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
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figure1_controlled import COLORS, ORACLE, SELECTED, TITLES, draws, grids, summarise  # noqa: E402
from layout_check import assert_clean  # noqa: E402
from paper_style import FS, panel, use  # noqa: E402

ROWS = [("A", "seeds", "Seed scaling, one pose per seed", "Number of seeds (1 pose each)"),
        ("B", "poses", "Pose scaling within one seed", "Number of poses (1 seed)")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=HERE / "controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--stem", default="figure1")
    a = ap.parse_args()

    dq, scores, struct, n_if, n_struct = grids(a.grid)
    data = {}
    for _tag, axis, _t, _x in ROWS:
        ora, sel = draws(dq, scores, struct, a.draws, np.random.default_rng(a.seed), axis)
        data[axis] = summarise(ora, sel)
        d = (data[axis].query("metric == 'Mean DockQ'")
             .set_index(["selector", "pool"])["mean"])
        print(f"{axis:<6} oracle {d[(ORACLE,1)]:.4f} -> {d[(ORACLE,15)]:.4f} | "
              f"ipTM {d[(SELECTED,1)]:.4f} -> {d[(SELECTED,15)]:.4f}")

    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    # ONE Y RANGE PER COLUMN, taken from both rows' bands so neither is clipped. Computed before
    # drawing because sharey= would tie the rows at creation and matplotlib would then pick the
    # range from whichever row drew last.
    span = {}
    for col, metric in enumerate(TITLES):
        g = pd.concat([data[ax].query("metric == @metric") for _t, ax, _a, _b in ROWS])
        lo, hi = g.lo.min(), g.hi.max()
        pad = (hi - lo) * .06
        span[col] = (lo - pad, hi + pad)

    fig, axes = plt.subplots(2, 3, figsize=(9.4, 6.9))
    fig.subplots_adjust(left=.078, right=.985, top=.885, bottom=.2, wspace=.3, hspace=.55)
    for row, (tag, axis, title, xlabel) in enumerate(ROWS):
        d = data[axis]
        for col, (ax, metric) in enumerate(zip(axes[row], TITLES)):
            for selector in (ORACLE, SELECTED):
                g = d.query("metric == @metric and selector == @selector").sort_values("pool")
                x, y, lo, hi = (g[c].to_numpy() for c in ["pool", "mean", "lo", "hi"])
                ax.fill_between(x, lo, hi, color=COLORS[selector], alpha=.17, lw=0, zorder=0)
                ax.plot(x, y, color=COLORS[selector], lw=1.7, zorder=2)
            ax.set(xlabel=xlabel, xlim=(1, 15), xticks=[1, 5, 10, 15], ylim=span[col])
            if col:
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            panel(ax)
            ax.set_title(metric, loc="left", fontsize=FS["col_title"], pad=6)

    # ROW HEADERS IN FIGURE COORDINATES, derived from the subplot geometry rather than from a
    # transAxes offset. An offset above the axes moves with the panel titles and the tick labels,
    # which is how the first attempt put the row A header on top of "Figure 1" and the row B
    # header through row A's x label.
    sp = fig.subplotpars
    h = (sp.top - sp.bottom) / (2 + sp.hspace)
    for row, (tag, _axis, title, _xl) in enumerate(ROWS):
        y = (sp.top if row == 0 else sp.bottom + h) + .028
        fig.text(.012, y, tag, fontsize=FS["panel_letter"], weight="bold", va="bottom", ha="left")
        fig.text(.078, y, title, fontsize=FS["panel_title"], weight="bold", va="bottom", ha="left")

    handles = [Line2D([], [], lw=1.9, color=COLORS[s], label=s) for s in (ORACLE, SELECTED)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, 1.0), ncol=2,
               frameon=False, handlelength=2.2, columnspacing=1.4, fontsize=FS["label"])

    sd = {ax: (data[ax].query("metric == 'Mean DockQ'")
               .set_index(["selector", "pool"])["mean"]) for _t, ax, _a, _b in ROWS}
    cap = textwrap.fill(
        f"SAbDab2 free axis: {n_if:,} interfaces across {n_struct} structures, every interface "
        f"weighted equally. (A) Pools of N seeds at one pose each. (B) Pools of N poses from one "
        f"seed. Lines are the mean over {a.draws:,} draws, bands span the middle 95% of them, and "
        f"each column shares a y axis between the rows. Mean DockQ of the oracle rises by "
        f"{sd['seeds'][(ORACLE,15)]-sd['seeds'][(ORACLE,1)]:.3f} with seeds and "
        f"{sd['poses'][(ORACLE,15)]-sd['poses'][(ORACLE,1)]:.3f} with poses; the ipTM-selected "
        f"pose gains {sd['seeds'][(SELECTED,15)]-sd['seeds'][(SELECTED,1)]:.3f} and "
        f"{sd['poses'][(SELECTED,15)]-sd['poses'][(SELECTED,1)]:.3f}. The rows are matched on "
        f"number of poses, not on compute: an extra pose from an existing seed is far cheaper "
        f"than an extra seed.", width=162)
    fig.text(.078, .012, cap, fontsize=FS["caption"], va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{a.stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
