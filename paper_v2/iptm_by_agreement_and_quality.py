"""ipTM against pose agreement, within each quality band.

THE QUESTION THIS ANSWERS that the regression could not. The staircase says agreement explains
about 12% of within-seed ipTM variation against the pose's own DockQ's 2%, but a coefficient is a
single slope through a relationship that may not be a line, and it cannot show whether the effect
sits in one part of the quality range. Holding quality in a band and sweeping agreement shows the
shape: four lines, and the vertical gap between them at a fixed agreement is what quality buys,
while the slope along each line is what typicality buys at fixed quality.

AVERAGE WITHIN A STRUCTURE FIRST, THEN ACROSS STRUCTURES. A structure contributes up to 450 poses
that share an antigen, a difficulty and a trunk family, so pooling poses directly would weight a
structure by how many of its poses happen to land in a cell -- and that count is itself a property
of the structure, so the weighting is not neutral. One mean per structure per cell, then an
unweighted mean of those, gives every target one vote and makes the standard error a statement
about targets rather than about poses.

THE ERROR BAR IS ACROSS STRUCTURES, which is the only level at which these are independent. It is
sd / sqrt(number of structures in that cell), so a cell resting on 25 targets gets a visibly wider
band than one resting on 300 -- which is the honest display, because the thin parts of these lines
are exactly where a reader would otherwise over-read a wiggle.

SPARSE CELLS ARE DROPPED, NOT INTERPOLATED. A cell under --min-structures is left as a gap in the
line rather than joined across, because a connecting segment asserts a value nobody measured. The
per-cell structure counts are printed so it is visible which stretches of each line are thin.

BANDS ARE THE DockQ THRESHOLDS, not quantiles: incorrect < 0.23, acceptable 0.23-0.49, medium
0.49-0.80, high >= 0.80. They are the conventional readings of DockQ, so a band means the same
thing here as in every other table in the paper.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout_check import assert_clean  # noqa: E402

BANDS = [("Incorrect (DockQ < 0.23)", -np.inf, 0.23),
         ("Acceptable (0.23–0.49)", 0.23, 0.49),
         ("Medium (0.49–0.80)", 0.49, 0.80),
         ("High (DockQ ≥ 0.80)", 0.80, np.inf)]
# Dark purple through to light blue: a sequence, because the bands are ordered.
COLORS = ["#3F2A6E", "#5C5A9E", "#4E8FC0", "#8FC4E8"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz",
                    help="one row per pose, with iptm, dockq, agreement, structure")
    ap.add_argument("--min-structures", type=int, default=20)
    ap.add_argument("--stem", default="iptm_by_agreement_and_quality")
    a = ap.parse_args()

    d = pd.read_csv(a.table, usecols=["structure", "interface", "seed", "pose",
                                      "dockq", "iptm", "agreement"])
    d = d.dropna(subset=["dockq", "iptm", "agreement"])
    d["band"] = pd.cut(d.dockq, [b[1] for b in BANDS] + [np.inf],
                       labels=[b[0] for b in BANDS], right=False)
    # TEN EQUAL-WIDTH BINS, clipped so an agreement of exactly 1.0 lands in the last bin rather
    # than falling outside the edges and being dropped silently.
    d["bin"] = np.clip((d.agreement * 10).astype(int), 0, 9)
    d["centre"] = d.bin / 10 + 0.05

    per_struct = (d.groupby(["structure", "band", "bin"], observed=True)
                  .iptm.mean().reset_index())
    cells = (per_struct.groupby(["band", "bin"], observed=True)
             .iptm.agg(mean="mean", sd="std", n="size").reset_index())
    cells["se"] = cells.sd / np.sqrt(cells.n)
    cells["centre"] = cells.bin / 10 + 0.05
    cells.to_csv(HERE / f"{a.stem}.csv", index=False)

    print(f"{len(d):,} poses | {d.structure.nunique()} structures | "
          f"min structures per plotted cell: {a.min_structures}\n")
    print("STRUCTURES PER CELL (blank = no poses; cells below the minimum are dropped)")
    piv = cells.pivot(index="band", columns="bin", values="n")
    piv.columns = [f"{c/10+0.05:.2f}" for c in piv.columns]
    print(piv.fillna(0).astype(int).to_string())
    kept = cells[cells.n >= a.min_structures]
    print(f"\n{len(kept)} of {len(cells)} cells kept")

    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    fig.subplots_adjust(left=.105, right=.975, top=.785, bottom=.235)
    for (label, _lo, _hi), colour in zip(BANDS, COLORS):
        g = kept[kept.band == label].sort_values("bin")
        if g.empty:
            continue
        # SPLIT ON A GAP IN THE BIN SEQUENCE so a dropped cell leaves a hole rather than a
        # segment drawn across a value nobody measured.
        runs = np.split(g, np.where(np.diff(g.bin.to_numpy()) != 1)[0] + 1)
        for r in runs:
            x, y, se = r.centre.to_numpy(), r["mean"].to_numpy(), r.se.to_numpy()
            ax.fill_between(x, y - se, y + se, color=colour, alpha=.22, lw=0, zorder=1)
            ax.plot(x, y, color=colour, lw=1.7, marker="o", ms=3, zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(0, 1.01, .2),
           yticks=np.arange(0, 1.01, .2),
           xlabel="Agreement with the 14 sibling poses (mean pairwise DockQ)",
           ylabel="Mean ipTM")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=.6, length=2.5, pad=3)
    handles = [Line2D([], [], color=c, lw=1.8, marker="o", ms=3, label=b[0])
               for b, c in zip(BANDS, COLORS)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.105, .905), ncol=2,
               frameon=False, handlelength=1.8, columnspacing=1.0, fontsize=7.4)
    fig.text(.105, .935, "ipTM against pose agreement, within quality bands",
             weight="bold", fontsize=10.5, va="bottom")
    fig.text(.105, .025,
             f"SAbDab2 free axis, {d.structure.nunique()} structures. Each point is the mean of\n"
             f"per-structure mean ipTM in that cell, so every target counts once; shading is\n"
             f"± 1 standard error across structures. Cells with fewer than {a.min_structures} "
             f"structures are dropped, leaving gaps.", fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{a.stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
