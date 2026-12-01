"""When each kind of diversity offers the SAME headroom, what does its best pose look like?

THE COHORT. Interfaces where both arms reach an oracle gain of at least 0.10 and the two gains
agree to within 0.02. On those, the two kinds of diversity put the same amount of quality on the
table, so anything that differs between their winners is not a difference in how much there was
to find. No matching, weighting or regression is involved: it is a filter on two numbers.

THE WINNER. For each interface and each arm, the pose with the highest true DockQ in that pool
-- what an oracle would select. The question is what that pose looks like on quantities that
are not DockQ: five Rosetta descriptors and the two learned scorers.

PAIRED, AND DRAWN THAT WAY. The same interface contributes a winner to both arms, so every dot
in the left bar has a partner in the right one and the line between them is that interface's
own change. A difference of means across unpaired samples of this size would be hard to read;
the pairing is the whole point of building the cohort this way.

RAW UNITS, ONE PANEL EACH. sc_value runs 0 to 1 and total_score runs into the hundreds, so a
shared axis would either flatten four panels or need a normalisation that invents a scale. Each
panel keeps its own.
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

PHYSICS = [("sc_value", "Shape fit"), ("Ab_fa_rep", "Ab clash"), ("Ag_fa_rep", "Ag clash"),
           ("dG_separated", "Binding dG"), ("total_score", "Total energy")]
SCORERS = [("iptm", "ipTM"), ("deeprank_dockq", "DeepRank-Ab")]
COLORS = {"Trunk diversity": "#4B2E83", "Diffusion diversity": "#5FA8DC"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afilter", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--pinned-deeprank", required=True)
    ap.add_argument("--min-gain", type=float, default=0.10)
    ap.add_argument("--tol", type=float, default=0.02)
    ap.add_argument("--stem", default="matched_headroom_winners")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    af = pd.read_csv(a.afilter).rename(columns={"sample": "pose"})
    d = link.merge(af, on=["pdb", "antigen", "seed", "pose"], how="inner")

    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "iptm", "deeprank_dockq"])
    m = m[m.dataset.eq("sabdab")][["interface", "seed", "pose", "iptm", "deeprank_dockq"]]
    it = pd.read_csv(a.pinned_iptm, usecols=["iface", "seed", "sample", "iptm"]).rename(
        columns={"iface": "interface", "sample": "pose"})
    dr = pd.read_csv(a.pinned_deeprank, usecols=["pdb", "antigen", "seed", "sample",
                                                 "predicted_dockq"]).rename(
        columns={"sample": "pose", "predicted_dockq": "deeprank_dockq"})
    keys = d[["pdb", "antigen", "interface", "seed", "pose"]].drop_duplicates()
    pin = it.merge(keys, on=["interface", "seed", "pose"], how="inner").merge(
        dr, on=["pdb", "antigen", "seed", "pose"], how="left")
    d = d.merge(pd.concat([m, pin[["interface", "seed", "pose", "iptm", "deeprank_dockq"]]],
                          ignore_index=True), on=["interface", "seed", "pose"], how="left")

    cols = [c for c, _ in PHYSICS] + [c for c, _ in SCORERS] + ["dockq"]
    rows = []
    for interface, g in d.groupby("interface", sort=True):
        p, f = g[g.pose.isin(PINNED_IDS)], g[g.pose.isin(MASTER_POSES)]
        tp = [s for _, s in p.groupby("pose") if len(s) >= N]          # one pool per pinned index
        dp = [s for _, s in f.groupby("seed") if len(s) >= N]          # one pool per seed
        if not tp or not dp:
            continue
        tg = np.mean([s.dockq.max() - s.dockq.mean() for s in tp])
        dg = np.mean([s.dockq.max() - s.dockq.mean() for s in dp])
        if min(tg, dg) < a.min_gain or abs(tg - dg) > a.tol:
            continue
        for arm, pools in (("Trunk diversity", tp), ("Diffusion diversity", dp)):
            win = pd.DataFrame([s.loc[s.dockq.idxmax(), cols] for s in pools]).mean()
            rows.append({"interface": interface, "arm": arm, **win.to_dict()})

    w = pd.DataFrame(rows)
    n = w.interface.nunique()
    w.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)
    print(f"{n} interfaces where both arms gain >= {a.min_gain} and agree to within {a.tol}\n")

    panels = PHYSICS + SCORERS + [("dockq", "DockQ")]
    fig = plt.figure(figsize=(14.5, 6.6))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.30, 4.9, 0.62])
    top.text(.006, .4, f"The oracle's pose in each arm, on {n} interfaces where both arms offer "
                       f"the same headroom", fontsize=12, fontweight="bold", ha="left",
             va="center")
    axes = mid.subplots(2, 4)
    mid.subplots_adjust(left=.05, right=.99, top=.92, bottom=.09, wspace=.55, hspace=.48)
    rng = np.random.default_rng(0)

    for ax, (col, label) in zip(axes.ravel(), panels):
        piv = w.pivot(index="interface", columns="arm", values=col).dropna()
        arms = ["Trunk diversity", "Diffusion diversity"]
        x = np.array([0., 1.])
        ax.bar(x, [piv[k].mean() for k in arms], width=.62,
               color=[COLORS[k] for k in arms], zorder=1, alpha=.85)
        jit = rng.uniform(-.1, .1, len(piv))
        for i, k in enumerate(arms):
            ax.scatter(x[i] + jit, piv[k], s=5, color="#222222", alpha=.45, zorder=3, lw=0)
        for j, (_, r_) in enumerate(piv.iterrows()):
            ax.plot(x + jit[j], [r_[arms[0]], r_[arms[1]]], color="#555555", lw=.3,
                    alpha=.30, zorder=2)
        dlt = piv[arms[1]].mean() - piv[arms[0]].mean()
        sd = (piv[arms[1]] - piv[arms[0]]).std(ddof=1) / np.sqrt(len(piv))
        sig = "*" if abs(dlt) > 1.96 * sd else ""
        ax.set_title(f"{label}   {dlt:+.3g}{sig}", loc="left", fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["Trunk", "Diffusion"], fontsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=7.5)
    axes.ravel()[-1].set_visible(True)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)

    bot.text(.006, .95, "\n".join([
        f"SAbDab2, {n} interfaces on which both arms reach an oracle DockQ gain of at least {a.min_gain:.2f} and the two gains agree to within {a.tol:.2f}, so neither arm had more to find. Each dot is one",
        "interface's oracle-selected pose, averaged over that arm's pools -- five pinned pose indices for trunk diversity, 15 seeds for diffusion diversity -- and the faint line joins the same interface",
        "across the two arms. Bars are means. Clash, binding and total energy are shown as Rosetta reports them, so for those a LOWER value is the better interface. The number beside each title is the",
        "diffusion mean minus the trunk mean, starred where it clears its own paired 95% interval.",
    ]), fontsize=6.9, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")
    for col, label in panels:
        piv = w.pivot(index="interface", columns="arm", values=col).dropna()
        t_, d_ = piv["Trunk diversity"], piv["Diffusion diversity"]
        se = (d_ - t_).std(ddof=1) / np.sqrt(len(piv))
        print(f"  {label:14s} trunk {t_.mean():10.4f}   diffusion {d_.mean():10.4f}   "
              f"delta {d_.mean() - t_.mean():+9.4f} +- {1.96 * se:.4f}")


if __name__ == "__main__":
    main()
