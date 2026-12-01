"""Two seeds of one interface, every pose, with and without the pose pathway.

ONE AXIS FOR EVERYTHING. The point is a comparison of magnitudes -- how far the pose pathway
moves the score BETWEEN two seeds against how far it moves it WITHIN either of them -- and that
comparison only exists if both live on the same axis. Separate panels or separate scales would
turn the finding into a presentation choice.

THE BLIND SCORE IS A LINE, not a point cloud, because it reads only the trunk and is therefore
identical for all 15 poses of a seed by construction. The gap between the two lines is what the
trunk alone knows about these seeds; the gap between the two clouds is what the trunk plus the
pose knows; the height of each cloud is what the pose adds within a seed.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from layout_check import assert_clean

POSES = [*range(5), *range(100, 110)]
SEED_COLOR = ["#4B2E83", "#5FA8DC"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", required=True)
    ap.add_argument("--interface", default="3efd_BC")
    ap.add_argument("--seeds", type=int, nargs=2, default=[500002, 500000])
    ap.add_argument("--stem", default="two_seeds_iptm")
    a = ap.parse_args()

    d = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "dockq", "iptm", "iptm_blind"])
    d = d[d.dataset.eq("sabdab") & d.interface.eq(a.interface)].dropna(subset=["dockq", "iptm"])
    d = d[((d.pose_set.eq("orig") & d.pose.between(0, 4)) |
           (d.pose_set.eq("regen") & d.pose.between(100, 109)))]

    fig = plt.figure(figsize=(11.0, 5.4))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.42, 3.6, 0.78])
    top.text(.008, .4, f"{a.interface}: what the pose pathway moves, between seeds and within one",
             fontsize=12.5, fontweight="bold", ha="left", va="center")
    ax = mid.subplots()
    mid.subplots_adjust(left=.085, right=.745, top=.90, bottom=.14)

    groups = [d[d.seed.eq(s)].sort_values("pose") for s in a.seeds]
    for g, s, col in zip(groups, a.seeds, SEED_COLOR):
        ax.scatter(g.dockq, g.iptm, s=60, color=col, alpha=.85, lw=0, zorder=3,
                   label=f"seed {s}, full ipTM")
        b = g.iptm_blind.iloc[0]
        ax.axhline(b, color=col, lw=1.5, ls="--", alpha=.9, zorder=2)
        lo, hi = g.iptm.min(), g.iptm.max()
        ax.annotate("", xy=(-.055, lo), xytext=(-.055, hi),
                    arrowprops=dict(arrowstyle="<->", lw=1.1, color=col))
        ax.text(-.075, (lo + hi) / 2, f"{hi - lo:.3f}", fontsize=8.5, color=col,
                rotation=90, va="center", ha="center")

    b0, b1 = (g.iptm_blind.iloc[0] for g in groups)
    m0, m1 = (g.iptm.mean() for g in groups)
    # THE TWO BLIND LINES ARE 0.017 APART. Labelling each one separately puts two captions on
    # top of each other, so they get one caption with a leader to the pair.
    ax.annotate("", xy=(1.015, b0), xytext=(1.015, b1),
                transform=ax.get_yaxis_transform(),
                arrowprops=dict(arrowstyle="<->", lw=1.2, color="#111111"))
    ax.annotate(f"blind ipTM, trunk only\n{b0:.3f} and {b1:.3f}\nthe trunk separates\n"
                f"these seeds by {abs(b0 - b1):.3f}",
                xy=(1.02, (b0 + b1) / 2), xycoords=ax.get_yaxis_transform(),
                xytext=(1.06, (b0 + b1) / 2 - .075), textcoords=ax.get_yaxis_transform(),
                fontsize=8.5, va="center", ha="left",
                arrowprops=dict(arrowstyle="-", lw=.8, color="#777777"))
    ax.annotate("", xy=(.52, m0), xytext=(.52, m1),
                arrowprops=dict(arrowstyle="<->", lw=1.2, color="#111111"))
    # NOT AT THE ARROW'S MIDPOINT: that is where the blind lines are, and the layout check
    # compares text with text, so a label lying on a line is invisible to it.
    ax.text(.535, m0 - (m0 - m1) * .18,
            f"the pose pathway\nseparates them by {abs(m0 - m1):.3f}",
            fontsize=9, va="center", ha="left")

    ax.set_xlabel("True DockQ of the pose")
    ax.set_ylabel("ipTM")
    ax.set_xlim(-.1, 1.0)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(.015, .62))
    ax.spines[["top", "right"]].set_visible(False)

    bot.text(.008, .95, "\n".join([
        f"Every one of the 15 poses of each seed, on one axis. The dashed line is ipTM without pose-distance inputs, which reads only the trunk and is therefore identical for all 15 poses",
        f"of a seed. Vertical arrows on the left give each seed's full-ipTM range: that is everything the pose pathway contributes WITHIN a seed. The arrow in the middle gives the gap",
        f"between the two seeds' mean ipTM, and the one on the right the gap between their blind scores. Seed {a.seeds[1]} spans {groups[1].dockq.max() - groups[1].dockq.min():.2f} in true DockQ and {groups[1].iptm.max() - groups[1].iptm.min():.3f} in ipTM.",
    ]), fontsize=7.0, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")
    for g, s in zip(groups, a.seeds):
        print(f"  seed {s}: blind {g.iptm_blind.iloc[0]:.4f}  ipTM {g.iptm.min():.4f}-"
              f"{g.iptm.max():.4f} (range {g.iptm.max()-g.iptm.min():.4f})  "
              f"DockQ {g.dockq.min():.3f}-{g.dockq.max():.3f}")
    print(f"  blind gap {abs(b0-b1):.4f}   full-ipTM mean gap {abs(m0-m1):.4f}")


if __name__ == "__main__":
    main()
