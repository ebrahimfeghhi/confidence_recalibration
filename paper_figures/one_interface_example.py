"""One interface, both kinds of diversity, every pose plotted against its score.

WHY A SINGLE CASE. The aggregate figures say ipTM converts trunk diversity and misses diffusion
diversity. They cannot show what that looks like on an actual pool of 15, and a reader who has
not seen one tends to picture a scorer that is wrong rather than one that is flat. Plotting the
poses themselves shows which it is.

BOTH PANELS SHARE THE SCORE AXIS. That is the whole point: the compression of the score range
inside one seed is the finding, and separate axes would hide it by rescaling it away. The DockQ
axis is shared too, so the two pools are drawn at the same quality scale.

MARKED: the pose the scorer takes, and the pose an oracle would take. Where those coincide the
selector has done its job; where they do not, the vertical distance between them is the DockQ
that selection left behind.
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
from trunk_vs_diffusion_selectability import MASTER_POSES, N, PINNED_IDS

COLORS = {"trunk": "#4B2E83", "diffusion": "#5FA8DC"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--interface", required=True)
    ap.add_argument("--pinned-pose", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="0 = that interface's first seed")
    ap.add_argument("--score", default="iptm")
    ap.add_argument("--stem", default="one_interface_example")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       a.score])
    m = m[m.dataset.eq("sabdab")][["interface", "seed", "pose", a.score]]
    it = pd.read_csv(a.pinned_iptm, usecols=["iface", "seed", "sample", a.score]).rename(
        columns={"iface": "interface", "sample": "pose"})
    d = link.merge(pd.concat([m, it], ignore_index=True),
                   on=["interface", "seed", "pose"], how="left")
    g = d[d.interface.eq(a.interface)].dropna(subset=[a.score])
    if g.empty:
        raise SystemExit(f"STOP: no rows for {a.interface}")

    trunk = g[g.pose.eq(a.pinned_pose)].sort_values("seed").head(N)
    seed = a.seed or sorted(g[g.pose.isin(MASTER_POSES)].seed.unique())[0]
    diff = g[g.seed.eq(seed) & g.pose.isin(MASTER_POSES)].sort_values("pose")
    if len(trunk) < N or len(diff) < N:
        raise SystemExit(f"STOP: {a.interface} has {len(trunk)} / {len(diff)} poses, need {N}")

    fig = plt.figure(figsize=(10.6, 5.1))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.34, 3.5, 0.70])
    top.text(.008, .4, f"{a.interface}: every pose in a pool of 15, scored and scored truly",
             fontsize=12, fontweight="bold", ha="left", va="center")
    axes = mid.subplots(1, 2, sharex=True, sharey=True)
    mid.subplots_adjust(left=.085, right=.985, top=.82, bottom=.17, wspace=.12)

    panels = [(trunk, "trunk", f"Trunk diversity\n15 seeds at pinned pose {a.pinned_pose}"),
              (diff, "diffusion", f"Diffusion diversity\n15 poses within seed {seed}")]
    for ax, (frame, key, title) in zip(axes, panels):
        # WHERE THE RIGHT PANEL'S SEED SITS AMONG THE LEFT PANEL'S. The two pools are not
        # independent: the seed whose poses fill the right panel is one of the 15 points in the
        # left one, and which point it is changes how the pair reads.
        if key == "trunk" and (frame.seed == seed).any():
            row = frame[frame.seed.eq(seed)].iloc[0]
            ax.scatter(row.dockq, row[a.score], s=210, marker="s", facecolor="none",
                       edgecolor="#C1440E", lw=1.6, zorder=6)
            ax.annotate(f"seed {seed}\n(the right panel)", (row.dockq, row[a.score]),
                        textcoords="offset points", xytext=(12, -4), fontsize=8.2,
                        color="#C1440E", va="center")
        q, s = frame.dockq.to_numpy(), frame[a.score].to_numpy()
        ax.scatter(q, s, s=46, color=COLORS[key], alpha=.75, lw=0, zorder=3)
        pick, best = int(np.argmax(s)), int(np.argmax(q))
        ax.scatter(q[pick], s[pick], s=190, facecolor="none", edgecolor="#111111", lw=1.6,
                   zorder=4)
        ax.annotate("picked", (q[pick], s[pick]), textcoords="offset points",
                    xytext=(9, 7), fontsize=8.5)
        ax.scatter(q[best], s[best], marker="*", s=240, color="#111111", zorder=5)
        ax.annotate("best", (q[best], s[best]), textcoords="offset points",
                    xytext=(-8, -14), fontsize=8.5, ha="right")
        ax.set_title(f"{title}\nscore range {s.max() - s.min():.3f},  "
                     f"selected {q[pick]:.2f} of {q.max():.2f}",
                     loc="left", fontsize=8.6, linespacing=1.5)
        ax.set_xticks([0, .2, .4, .6, .8])
        ax.set_xlim(-.04, 1.0)
        ax.set_xlabel("True DockQ")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"{a.score}")

    bot.text(.008, .92, "\n".join([
        f"Both panels share both axes, so the vertical spread of each pool is directly comparable: that compression is the finding, and separate axes would rescale it away. The ring marks",
        f"the pose with the highest {a.score}, which is what a selector would return; the star marks the pose with the highest true DockQ, which is what an oracle would return. Trunk diversity",
        f"holds the diffusion noise fixed and varies the seed, so only the trunk differs between these 15; diffusion diversity holds the seed fixed, so all 15 share a trunk. The square on the left",
        f"marks the seed whose poses make up the right panel, so the two pools can be read against each other rather than as separate cases.",
    ]), fontsize=7.0, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")
    for frame, key, _ in panels:
        q, s = frame.dockq.to_numpy(), frame[a.score].to_numpy()
        print(f"  {key:10s} score {s.min():.3f}-{s.max():.3f} (range {s.max()-s.min():.3f})  "
              f"selected {q[int(np.argmax(s))]:.3f}  oracle {q.max():.3f}")


if __name__ == "__main__":
    main()
