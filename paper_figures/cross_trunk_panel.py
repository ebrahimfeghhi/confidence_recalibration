"""The same poses, scored on their own trunk and on another seed's trunk.

WHAT THIS SHOWS. ipTM cannot rank the 15 poses of seed 500000 on 3efd: they span 0.823 in true
DockQ and 0.032 in ipTM, and its pick is a pose at 0.490 when a 0.856 is sitting in the pool.
Feeding those identical coordinates to the confidence head with a DIFFERENT seed's trunk tensors
-- the model used exactly as built, on a pairing generation never produces -- spreads them over
0.144 and its pick becomes the oracle pose.

So the poses are not indistinguishable, and the head is not incapable of telling them apart.
Whether it can read a pose at all depends on the trunk it is read against.

THE DIAGONAL IS THE CONTROL. Scoring a seed's poses on its own trunk must reproduce the ipTM we
already hold, and does, to 0.0000. A cross whose diagonal did not reproduce would be a bug.

COLUMNS ARE THE POSE SET, ROWS THE TRUNK, so reading across a row holds the trunk fixed and
reading down a column holds the poses fixed. The diagonal is outlined.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from layout_check import assert_clean

COLORS = {True: "#4B2E83", False: "#C1440E"}      # same trunk / foreign trunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cross", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--iface", default="3efd_BC")
    ap.add_argument("--stem", default="cross_trunk_panel")
    a = ap.parse_args()

    c = pd.read_csv(a.cross)
    c = c[c.iface.eq(a.iface)]
    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "dockq"])
    m = m[m.dataset.eq("sabdab")][["interface", "seed", "pose", "dockq"]]
    d = c.merge(m, left_on=["iface", "pose_seed", "pose"],
                right_on=["interface", "seed", "pose"], how="left").dropna(subset=["dockq"])
    seeds = sorted(d.trunk_seed.unique(), key=lambda s: -d[d.trunk_seed.eq(s)].iptm.mean())

    fig = plt.figure(figsize=(9.6, 7.4))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.34, 5.4, 0.86])
    top.text(.008, .4, f"{a.iface}: the same poses, read against two different trunks",
             fontsize=12.5, fontweight="bold", ha="left", va="center")
    axes = mid.subplots(2, 2, sharex=True, sharey=True)
    mid.subplots_adjust(left=.105, right=.985, top=.90, bottom=.095, wspace=.14, hspace=.32)

    for i, ts in enumerate(seeds):
        for j, ps in enumerate(seeds):
            ax = axes[i][j]
            g = d[d.trunk_seed.eq(ts) & d.pose_seed.eq(ps)].sort_values("dockq")
            same = ts == ps
            ax.scatter(g.dockq, g.iptm, s=52, color=COLORS[same], alpha=.85, lw=0, zorder=3)
            pick = g.loc[g.iptm.idxmax()]
            best = g.loc[g.dockq.idxmax()]
            ax.scatter(pick.dockq, pick.iptm, s=200, facecolor="none", edgecolor="#111111",
                       lw=1.5, zorder=4)
            ax.scatter(best.dockq, best.iptm, marker="*", s=200, color="#111111", zorder=5)
            r = spearmanr(g.iptm, g.dockq).statistic
            ax.set_title(f"trunk {ts}   poses {ps}{'   (its own)' if same else '   (FOREIGN)'}\n"
                         f"rho {r:+.2f}   range {g.iptm.max() - g.iptm.min():.3f}   "
                         f"picked {pick.dockq:.3f} of {best.dockq:.3f}",
                         loc="left", fontsize=8.6, linespacing=1.5,
                         color="#111111" if same else COLORS[False])
            if same:
                for sp in ax.spines.values():
                    sp.set_linewidth(1.8)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 1:
                ax.set_xlabel("True DockQ of the pose")
            if j == 0:
                ax.set_ylabel("ipTM")
            # Shared x axis with two columns puts one panel's last tick label against the
            # next panel's first; pin the ticks short of the limit instead.
            ax.set_xlim(-.05, 1.0)
            ax.set_xticks([0, .2, .4, .6, .8])

    bot.text(.008, .95, "\n".join([
        "Rows are the trunk the confidence head was given, columns the 15 poses it was given. The diagonal, outlined, is each seed scored as generation produced it and reproduces the stored",
        "ipTM to 0.0000; the off-diagonal feeds one seed's coordinates with the other's trunk tensors, which the head accepts because the pose reaches it only through cdist on the coordinates",
        "while s_trunk and z_trunk arrive separately and are per seed. The ring is the pose the scorer picks, the star the best pose available. Both units passed the alignment assert, so they",
        "share a crop and a feature dict and the two trunks are the only thing that differs.",
    ]), fontsize=7.0, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
