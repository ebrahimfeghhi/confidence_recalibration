"""At matched oracle gain, how much of it does ipTM actually take?

THE QUESTION. Pinning the diffusion noise showed ipTM capturing 4% of what diffusion diversity
creates against 61% of what trunk diversity creates. That comparison is not yet conclusive,
because the two axes do not offer the same oracle headroom: trunk diversity spreads DockQ much
further, and a selector ranks widely-spaced candidates more easily. A low capture fraction on
the diffusion axis could therefore just be the smaller spread talking.

THE CONTROL. Sweep the pool from 1 to 15 on each axis separately and plot SELECTED gain against
ORACLE gain rather than against pool size. Oracle gain becomes the x axis, so the two arms are
compared at equal headroom everywhere along it instead of at one hand-picked pool size. If ipTM
ranks both kinds of diversity equally well the curves coincide; if it is blind to diffusion the
diffusion curve is flatter at every x. Reading the vertical gap at the diffusion arm's endpoint
answers "shrink the seed count until the oracle gains match, then compare".

    arm A, trunk only      k = 1..15 seeds, one PINNED pose index -> noise identical across seeds
    arm B, diffusion only  p = 1..15 poses, one seed              -> trunk identical across poses

Both on the same interfaces, each against its own one-candidate baseline. Arm A repeats over its
5 pinned indices, arm B over its 15 seeds; curves are the mean and bands the range across those
repeats. y = x is perfect selection.

TIES. The selector takes the first candidate to reach the running best ipTM, matching
figure2_iptm_15poses' stable argsort.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["Mean DockQ", "Acceptable or better", "Medium or better"]
THRESHOLDS = [None, .23, .49]
PINNED_IDS = np.arange(200, 205)
MASTER_POSES = np.array([*range(5), *range(100, 110)])
N = 15
DRAWS = 300


def running_pick(quality, score):
    """[draw, k] DockQ of the first candidate holding the best ipTM among the first k+1."""
    prev = np.concatenate([np.full((len(score), 1), -np.inf),
                           np.maximum.accumulate(score, axis=1)[:, :-1]], axis=1)
    lead = np.maximum.accumulate(np.where(score > prev, np.arange(score.shape[1]), -1), axis=1)
    return np.take_along_axis(quality, lead, axis=1)


def accumulate(q, s, order, out, r):
    """Add one repeat's [metric, selector, pool] curve, averaged over draws, into out[r]."""
    qq, ss = q[order], s[order]
    oracle, selected = np.maximum.accumulate(qq, axis=1), running_pick(qq, ss)
    assert (oracle >= selected - 1e-9).all()
    for m, thr in enumerate(THRESHOLDS):
        for j, v in enumerate((selected, oracle)):
            out[r, m, j] += (v if thr is None else v >= thr).mean(axis=0)


def load(pinned_dockq, pinned_iptm, master):
    dq = pd.read_csv(pinned_dockq, usecols=["iface", "seed", "sample", "dockq"])
    it = pd.read_csv(pinned_iptm, usecols=["iface", "seed", "sample", "iptm"])
    pin = dq.merge(it, on=["iface", "seed", "sample"], how="inner")
    pin = pin[pin["sample"].isin(PINNED_IDS)].rename(columns={"iface": "interface",
                                                              "sample": "pose"})
    pin = pin.dropna(subset=["dockq", "iptm"])

    cols = ["dataset", "interface", "seed", "pose", "pose_set", "dockq", "iptm"]
    fre = pd.read_csv(master, usecols=cols)
    keep = fre.dataset.eq("sabdab") & (
        (fre.pose_set.eq("orig") & fre.pose.between(0, 4)) |
        (fre.pose_set.eq("regen") & fre.pose.between(100, 109)))
    fre = fre[keep].drop(columns=["dataset", "pose_set"]).dropna(subset=["dockq", "iptm"])
    return pin, fre


def cohort_of(pin, fre):
    """Interfaces with 15 seeds x 5 pinned poses AND 15 seeds x all 15 master poses."""
    a = pin.groupby(["interface", "seed"]).pose.nunique().eq(len(PINNED_IDS))
    a = a.groupby("interface").sum()
    b = fre.groupby(["interface", "seed"]).pose.nunique().eq(N)
    b = b.groupby("interface").sum()
    shared = sorted(set(a[a >= N].index) & set(b[b >= N].index))
    return shared


def compute(pin, fre, cohort):
    rng = np.random.default_rng(20261202)
    trunk = np.zeros((len(PINNED_IDS), len(METRICS), 2, N))
    diff = np.zeros((N, len(METRICS), 2, N))
    pin_g = {k: v for k, v in pin[pin.interface.isin(cohort)].groupby("interface")}
    fre_g = {k: v for k, v in fre[fre.interface.isin(cohort)].groupby("interface")}
    for interface in cohort:
        p, f = pin_g[interface], fre_g[interface]
        seeds = np.sort(p.seed.unique())[:N]

        # ARM A: fix the pinned pose, scale seeds. One shared seed permutation per draw.
        order = np.argsort(rng.random((DRAWS, N)), axis=1)
        for r, pose in enumerate(PINNED_IDS):
            row = p[p.pose.eq(pose)].set_index("seed").reindex(seeds)
            assert row.dockq.notna().all(), f"{interface} pinned pose {pose} short a seed"
            accumulate(row.dockq.to_numpy(), row.iptm.to_numpy(), order, trunk, r)

        # ARM B: fix the seed, scale poses. One shared pose permutation per draw.
        order = np.argsort(rng.random((DRAWS, N)), axis=1)
        fseeds = np.sort(f.seed.unique())[:N]
        for r, seed in enumerate(fseeds):
            row = f[f.seed.eq(seed)].set_index("pose").reindex(MASTER_POSES)
            assert row.dockq.notna().all(), f"{interface} seed {seed} short a pose"
            accumulate(row.dockq.to_numpy(), row.iptm.to_numpy(), order, diff, r)
    return trunk / len(cohort), diff / len(cohort)


def tidy(trunk, diff):
    rows = []
    for name, a in [("Trunk diversity", trunk), ("Diffusion diversity", diff)]:
        gain = a - a[:, :, :, :1]
        for m, metric in enumerate(METRICS):
            for k in range(N):
                o, s = gain[:, m, 1, k], gain[:, m, 0, k]
                rows.append((name, metric, k + 1, o.mean(), s.mean(),
                             o.min(), o.max(), s.min(), s.max(),
                             a[:, m, 1, k].mean(), a[:, m, 0, k].mean()))
    return pd.DataFrame(rows, columns=["arm", "metric", "pool", "oracle_gain", "selected_gain",
                                       "oracle_lo", "oracle_hi", "selected_lo", "selected_hi",
                                       "oracle_abs", "selected_abs"])


def plot(df, cohort, stem="trunk_vs_diffusion_selectability"):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 4.15))
    fig.subplots_adjust(left=.062, right=.995, top=.845, bottom=.225, wspace=.265)
    titles = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)",
              "Medium or better (DockQ ≥ 0.49)"]
    # Neither colour should read as a verdict: trunk diversity is not "good" and diffusion
    # diversity is not "bad", they are two places the same quality comes from.
    colors = {"Trunk diversity": "#4B2E83", "Diffusion diversity": "#5FA8DC"}
    for col, (ax, metric) in enumerate(zip(axes, METRICS)):
        ax.set_title(titles[col], loc="left", fontsize=9, pad=7)
        top = df[df.metric.eq(metric)].oracle_gain.max() * 1.06
        ax.plot([0, top], [0, top], lw=.7, color="#9A9A9A", ls=(0, (1.6, 1.8)), zorder=1)
        # Sits ABOVE the diagonal, the one region no curve can enter.
        ax.text(top * .50, top * .54, "perfect selection", fontsize=6.6, color="#8A8A8A",
                ha="center", va="bottom", rotation=45, rotation_mode="anchor")
        ends = {}
        for name, color in colors.items():
            d = df.query("metric == @metric and arm == @name").sort_values("pool")
            x, y = d.oracle_gain.to_numpy(), d.selected_gain.to_numpy()
            ax.fill_between(x, d.selected_lo, d.selected_hi, color=color, alpha=.20, lw=0,
                            zorder=2)
            ax.plot(x, y, color=color, lw=1.7, zorder=4)
            ax.plot(x[-1], y[-1], "o", ms=3.4, color=color, zorder=5)
            ends[name] = (x, y)
        # THE MATCHED READING: at the diffusion arm's endpoint, how much higher is trunk?
        xd, yd = ends["Diffusion diversity"]
        xt, yt = ends["Trunk diversity"]
        xm = xd[-1]
        ym = np.interp(xm, xt, yt)
        ax.plot([xm, xm], [yd[-1], ym], lw=.9, color="#3A3A3A", zorder=6)
        for yy in (yd[-1], ym):
            ax.plot([xm - top * .012, xm + top * .012], [yy, yy], lw=.9, color="#3A3A3A",
                    zorder=6)
        lab = f"{ym - yd[-1]:+.3f}" if col == 0 else f"{100 * (ym - yd[-1]):+.1f} pp"
        txt = ax.annotate(lab, xy=(xm, (ym + yd[-1]) / 2), xytext=(-7, 0),
                          textcoords="offset points", ha="right", va="center",
                          fontsize=7.8, color="#2A2A2A", zorder=8)
        txt.set_path_effects([pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])
        ax.set_xlabel("Oracle gain over one candidate")
        if col == 0:
            ax.set_ylabel("ipTM-selected gain")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    handles = [Line2D([], [], lw=1.9, color=c, label=n) for n, c in colors.items()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.995, 1.0), ncol=2,
               frameon=False, fontsize=8, handlelength=2.2, columnspacing=1.4)
    fig.text(.062, .955, "What ipTM takes from each kind of diversity, at matched oracle gain",
             weight="bold", fontsize=10.6)
    structures = len({i.split("_")[0] for i in cohort})
    fig.text(.062, .085,
             f"SAbDab2, {len(cohort):,} interfaces across {structures} structures. Each curve sweeps its pool from 1 to 15 candidates: trunk varies seeds at one\n"
             f"pinned pose index (identical diffusion noise), diffusion varies poses within one seed (identical trunk). Bands span the 5 pinned indices and\n"
             f"the 15 seeds respectively. The bracket is the extra DockQ that trunk diversity yields at the same oracle gain.",
             fontsize=7.05, linespacing=1.55, va="top")
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pinned-dockq", type=Path, required=True)
    ap.add_argument("--pinned-iptm", type=Path, required=True)
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--stem", default="trunk_vs_diffusion_selectability")
    a = ap.parse_args()
    pin, fre = load(a.pinned_dockq, a.pinned_iptm, a.master)
    cohort = cohort_of(pin, fre)
    if not cohort:
        raise SystemExit("no interface satisfies both arms")
    trunk, diff = compute(pin, fre, cohort)
    df = tidy(trunk, diff)
    df.to_csv(HERE / f"{a.stem}.csv", index=False)
    plot(df, cohort, a.stem)
    print(f"{len(cohort)} interfaces, {len({i.split('_')[0] for i in cohort})} structures")
    for metric in METRICS:
        d = df[df.metric.eq(metric) & df.pool.eq(N)].set_index("arm")
        t, b = d.loc["Trunk diversity"], d.loc["Diffusion diversity"]
        curve = df.query("metric == @metric and arm == 'Trunk diversity'").sort_values("pool")
        matched = np.interp(b.oracle_gain, curve.oracle_gain, curve.selected_gain)
        print(f"  {metric:22s} oracle gain: trunk {t.oracle_gain:+.4f}  diffusion "
              f"{b.oracle_gain:+.4f} | selected: trunk {t.selected_gain:+.4f}  diffusion "
              f"{b.selected_gain:+.4f} | AT MATCHED ORACLE trunk {matched:+.4f} vs "
              f"{b.selected_gain:+.4f} = {matched - b.selected_gain:+.4f}")
