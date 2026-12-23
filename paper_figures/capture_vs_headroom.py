"""Does the share of headroom a selector captures depend on how much headroom there is?

THE QUESTION THIS SETTLES. Over the whole cohort the trunk arm hands each selector more headroom
than the diffusion arm does (0.204 against 0.125), and the arms also differ in the share they
convert. Those are two different facts and they can be confused for one: if the share rises with
the amount on offer, then an arm that reaches high-headroom pools will show a higher share for
that reason alone, and the arm difference is composition rather than anything about the poses.

Matching the arms on headroom and comparing shares was the earlier attempt at this, and it has a
fault: the filter conditions on a noisy per-interface oracle estimate and then the same pools
supply the capture. This does not filter. Every interface enters both arms, and the share is
read as a function of that pool's own headroom, so the question becomes a curve rather than a
subset.

THE READING. Two curves lying on top of each other means the arms differ only in which part of
the x axis they occupy, and the arm difference is compositional. Two curves separated at the
same x means the arm matters beyond how much it offers.

BINNED BY POOL, NOT BY INTERFACE, and the share in a bin is a RATIO OF SUMS. Dividing a
near-zero selected gain by a near-zero oracle gain pool by pool gives unbounded noise that a
mean would then report as signal.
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

ARM = {"Trunk diversity": "#4B2E83", "Diffusion diversity": "#5FA8DC"}
EDGES = np.array([0, .05, .10, .15, .20, .30, 1.01])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--pinned-deeprank", required=True)
    ap.add_argument("--stem", default="capture_vs_headroom")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "iptm", "deeprank_dockq"])
    m = m[m.dataset.eq("sabdab")][["interface", "seed", "pose", "iptm", "deeprank_dockq"]]
    it = pd.read_csv(a.pinned_iptm, usecols=["iface", "seed", "sample", "iptm"]).rename(
        columns={"iface": "interface", "sample": "pose"})
    dr = pd.read_csv(a.pinned_deeprank, usecols=["pdb", "antigen", "seed", "sample",
                                                 "predicted_dockq"]).rename(
        columns={"sample": "pose", "predicted_dockq": "deeprank_dockq"})
    keys = link[["pdb", "antigen", "interface", "seed", "pose"]].drop_duplicates()
    pin = it.merge(keys, on=["interface", "seed", "pose"], how="inner").merge(
        dr, on=["pdb", "antigen", "seed", "pose"], how="left")
    d = link.merge(pd.concat([m, pin[["interface", "seed", "pose", "iptm", "deeprank_dockq"]]],
                             ignore_index=True), on=["interface", "seed", "pose"], how="left")

    # ONE ROW PER POOL, not per interface: a pool of 15 is the unit a selector acts on, and an
    # interface's pools differ in headroom from each other as much as interfaces do.
    rows = []
    for interface, g in d.groupby("interface", sort=True):
        p, f = g[g.pose.isin(PINNED_IDS)], g[g.pose.isin(MASTER_POSES)]
        pools = ([("Trunk diversity", s) for _, s in p.groupby("pose") if len(s) >= N] +
                 [("Diffusion diversity", s) for _, s in f.groupby("seed") if len(s) >= N])
        for arm, s in pools:
            base, orc = s.dockq.mean(), s.dockq.max()
            r = {"interface": interface, "arm": arm, "headroom": orc - base}
            for col, nm in (("iptm", "ipTM"), ("deeprank_dockq", "DeepRank-Ab")):
                if s[col].notna().all():
                    r[nm] = s.loc[s[col].idxmax(), "dockq"] - base
            rows.append(r)
    w = pd.DataFrame(rows).dropna()
    w["bin"] = pd.cut(w.headroom, EDGES, right=False)
    w.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)
    n_if = w.interface.nunique()
    print(f"{len(w):,} pools over {n_if} interfaces "
          f"({w.arm.value_counts().to_dict()})\n")

    fig = plt.figure(figsize=(10.8, 4.9))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.42, 3.5, 0.80])
    top.text(.008, .4, "Share of the available headroom each selector converts, by how much "
                       "headroom the pool offers",
             fontsize=12, fontweight="bold", ha="left", va="center")
    axes = mid.subplots(1, 2, sharey=True)
    mid.subplots_adjust(left=.085, right=.985, top=.86, bottom=.17, wspace=.14)

    centres = (EDGES[:-1] + np.minimum(EDGES[1:], .40)) / 2
    for ax, sel in zip(axes, ("ipTM", "DeepRank-Ab")):
        print(f"{sel}")
        print(f"  {'headroom':>14} {'trunk n':>8} {'trunk':>8} {'diff n':>7} {'diffusion':>10}")
        for arm in ARM:
            g = w[w.arm.eq(arm)]
            share, lo, hi, xs = [], [], [], []
            for k, (b, gb) in enumerate(g.groupby("bin", observed=False)):
                if len(gb) < 20:
                    share.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                    xs.append(centres[k]); continue
                s_ = gb[sel].sum() / gb.headroom.sum()
                # bootstrap the ratio of sums over pools
                idx = np.random.default_rng(0).integers(len(gb), size=(400, len(gb)))
                bs = (gb[sel].to_numpy()[idx].sum(axis=1) /
                      gb.headroom.to_numpy()[idx].sum(axis=1))
                share.append(s_); lo.append(np.percentile(bs, 2.5))
                hi.append(np.percentile(bs, 97.5)); xs.append(centres[k])
            ax.plot(xs, share, "-o", ms=4, color=ARM[arm], lw=2, label=arm, zorder=3)
            ax.fill_between(xs, lo, hi, color=ARM[arm], alpha=.18, lw=0)
        for k, (b, _) in enumerate(w[w.arm.eq("Trunk diversity")].groupby("bin", observed=False)):
            t = w[w.arm.eq("Trunk diversity") & w.bin.eq(b)]
            f_ = w[w.arm.eq("Diffusion diversity") & w.bin.eq(b)]
            if len(t) >= 20 and len(f_) >= 20:
                print(f"  {str(b):>14} {len(t):8d} {t[sel].sum()/t.headroom.sum():8.1%} "
                      f"{len(f_):7d} {f_[sel].sum()/f_.headroom.sum():10.1%}")
        ax.axhline(0, color="#444444", lw=.9)
        ax.set_title(sel, loc="left", fontsize=10.5)
        ax.set_xlabel("Headroom the pool offers (oracle minus pool mean)")
        # shared y, two columns: pin the x ticks short of the limit so one panel's last label
        # cannot sit against the next panel's first
        ax.set_xticks([0, .1, .2, .3])
        ax.set_xlim(-.02, .40)
        ax.spines[["top", "right"]].set_visible(False)
        print()
    axes[0].set_ylabel("Share of that headroom captured")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")

    bot.text(.008, .92, "\n".join([
        f"SAbDab2, {n_if} interfaces, {len(w):,} pools of 15. Every interface enters both arms and nothing is filtered: each pool is placed on the x axis by its own headroom, so the arms are",
        "compared where they overlap rather than on a matched subset. The share in a bin is the summed captured gain over the summed headroom, not the mean of per-pool ratios, which would be",
        "unbounded wherever the denominator is near zero. Bands are 95% bootstrap intervals over pools; bins holding fewer than 20 pools are dropped. Curves lying on top of each other would mean",
        "the arms differ only in which part of the axis they occupy; curves separated at the same x mean the arm matters beyond how much it offers.",
    ]), fontsize=6.9, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
