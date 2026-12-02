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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout_check import assert_clean  # noqa: E402

BANDS = [("Incorrect (DockQ < 0.23)", -np.inf, 0.23),
         ("Acceptable (0.23–0.49)", 0.23, 0.49),
         ("Medium (0.49–0.80)", 0.49, 0.80),
         ("High (DockQ ≥ 0.80)", 0.80, np.inf)]
# ONE HUE, LIGHT TO DARK, because the bands are ordered and a sequential ramp says so without a
# legend. It is also the safest choice for colour vision: a single-hue ramp separates by lightness
# alone, which survives every form of colour blindness, where even a checked warm-to-cool set only
# survives most of them. Light to dark runs Incorrect to High, so darker reads as better.
COLORS = ["#7fb3e0", "#4a8fd0", "#1f67ad", "#0b3a6e"]
# A SECOND, NON-COLOUR CHANNEL, which matters more with a single-hue ramp than with distinct
# hues: adjacent shades are close, and the marker is what tells them apart at a glance. Marker
# shape survives greyscale printing and photocopying, and
# the direct labels at the right end of each line mean the figure can be read with no legend at
# all -- nobody has to hold four colours in their head while looking at the curves.
MARKERS = ["o", "s", "^", "D"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz",
                    help="one row per pose, with iptm, dockq, agreement, structure")
    # 15, NOT 20. Acceptable's top agreement cell has 19 structures and missed the old cutoff by
    # one, leaving a hole in the middle of a line whose shape is the point. Widening the bins
    # would fix it too, but ten points per line is what makes that shape readable. The thinner
    # cell shows its thinness in the width of its standard-error band, which is the right place
    # for that information.
    ap.add_argument("--min-structures", type=int, default=15)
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
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    fig.subplots_adjust(left=.09, right=.815, top=.885, bottom=.245)
    ends = []
    for (label, _lo, _hi), colour, mk in zip(BANDS, COLORS, MARKERS):
        g = kept[kept.band == label].sort_values("bin")
        if g.empty:
            continue
        # SPLIT ON A GAP IN THE BIN SEQUENCE so a dropped cell leaves a hole rather than a
        # segment drawn across a value nobody measured.
        runs = np.split(g, np.where(np.diff(g.bin.to_numpy()) != 1)[0] + 1)
        for r in runs:
            x, y, se = r.centre.to_numpy(), r["mean"].to_numpy(), r.se.to_numpy()
            ax.fill_between(x, y - se, y + se, color=colour, alpha=.22, lw=0, zorder=1)
            ax.plot(x, y, color=colour, lw=1.7, marker=mk, ms=3.4, zorder=2)
        ends.append((g.centre.iloc[-1], g["mean"].iloc[-1], label.split(" (")[0], colour))

    # DIRECT LABELS, pushed apart to a minimum vertical separation. The four lines finish within
    # 0.17 of each other, so labels placed at their exact end values would collide; spreading them
    # from the mean outward preserves the order and keeps each label nearest its own line.
    ends.sort(key=lambda t: t[1])
    ys = np.array([e[1] for e in ends], float)
    for _ in range(200):
        for i in range(1, len(ys)):
            short = 0.052 - (ys[i] - ys[i - 1])
            if short > 0:
                ys[i - 1] -= short / 2
                ys[i] += short / 2
    for (xe, _y, name, colour), yl in zip(ends, ys):
        ax.plot([xe + .012, 1.035], [_y, yl], color=colour, lw=.7, clip_on=False, zorder=1)
        ax.text(1.05, yl, name, color=colour, fontsize=7.4, va="center", ha="left",
                clip_on=False, zorder=3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(0, 1.01, .2),
           yticks=np.arange(0, 1.01, .2),
           xlabel="Agreement with the 14 sibling poses (mean pairwise DockQ)",
           ylabel="ipTM")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=.6, length=2.5, pad=3)
    fig.text(.09, .925, "ipTM against pose agreement, within quality bands",
             weight="bold", fontsize=10.5, va="bottom")
    # THE CAPTION STATES WHETHER THE RULE ACTUALLY BIT. Saying cells "are dropped, leaving gaps"
    # when none were dropped invites a reader to hunt for holes that are not there.
    dropped = len(cells) - len(kept)
    rule = (f"all {len(cells)} cells clear that, so there are no gaps" if dropped == 0
            else f"{dropped} cell(s) fall below it and are left as gaps")
    fig.text(.09, .025,
             f"SAbDab2 free axis, {d.structure.nunique()} structures. Each point is the mean of\n"
             f"per-structure mean ipTM in that cell, so every target counts once; shading is\n"
             f"± 1 standard error across structures. Cells need {a.min_structures} structures; "
             f"{rule}.", fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{a.stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
