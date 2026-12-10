"""Seed scaling with the diffusion noise pinned, against the same curve with it free.

WHAT THIS SEPARATES. A seed in Protenix moves two things at once: the trunk, and the diffusion
noise drawn on top of it. Figure 2A's one-pose-per-seed curve therefore measures both, and the
rise from 1 to 15 seeds cannot be attributed to either. The pinned run re-ran diffusion on the
SAME 15 cached trunks (seeds 500000-500014) with the diffusion seed held at 555000, so pose
index 200..204 carries byte-identical initial noise, churn noise, augmentation rotation and
translation at every seed. Scaling seeds along a fixed pinned index therefore varies the TRUNK
ALONE, and the gap to the free-noise curve is what the diffusion draw was contributing.

WHY FIVE CURVES PER ARM, NOT ONE. Figure 2A picks a random original pose per seed, which mixes
noise across the seed axis and is the thing being controlled here. Instead each arm holds the
pose index FIXED and scales seeds, giving five curves per arm -- pinned 200..204 and free 0..4.
The two arms then differ in exactly one respect: along a pinned index the noise is identical at
every seed, along a free index it is not. The five are averaged and their spread is drawn, so
the band is the estimator's own repeat-to-repeat spread rather than a bootstrap.

PAIRING. Both arms are restricted to the interfaces and seeds present in both, and a draw's
seed permutation is shared, so at every k the two arms see the same trunks in the same order.

TIES. The selector takes the first seed to reach the running best ipTM, not the last, matching
figure2_iptm_15poses' stable argsort.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["Mean DockQ", "Acceptable or better", "Medium or better"]
THRESHOLDS = [None, .23, .49]
PINNED_IDS = np.arange(200, 205)
FREE_IDS = np.arange(0, 5)
DRAWS = 300


def load_pinned(dockq_csv, iptm_csv):
    dq = pd.read_csv(dockq_csv, usecols=["iface", "seed", "sample", "dockq"])
    it = pd.read_csv(iptm_csv, usecols=["iface", "seed", "sample", "iptm"])
    d = dq.merge(it, on=["iface", "seed", "sample"], how="inner")
    d = d[d["sample"].isin(PINNED_IDS)].rename(columns={"iface": "interface", "sample": "pose"})
    return d.dropna(subset=["dockq", "iptm"])


def load_free(master):
    cols = ["dataset", "structure", "interface", "seed", "pose", "pose_set", "dockq", "iptm"]
    d = pd.read_csv(master, usecols=cols)
    d = d[d.dataset.eq("sabdab") & d.pose_set.eq("orig") & d.pose.isin(FREE_IDS)]
    return d.drop(columns=["dataset", "pose_set", "structure"]).dropna(subset=["dockq", "iptm"])


def build_cohort(pinned, free, nseeds):
    """Interfaces whose seeds carry all five poses in BOTH arms, and the shared seed list."""
    def complete(frame, ids):
        f = frame[frame.pose.isin(ids)]
        full = f.groupby(["interface", "seed"]).pose.transform("nunique").eq(len(ids))
        return f[full].groupby("interface").seed.apply(lambda s: set(s))
    a, b = complete(pinned, PINNED_IDS), complete(free, FREE_IDS)
    cohort = {}
    for interface in a.index.intersection(b.index):
        shared = np.array(sorted(a[interface] & b[interface]))
        if len(shared) >= nseeds:
            cohort[interface] = shared[:nseeds]
    return cohort


def running_pick(quality, score):
    """[draw, k] DockQ of the first seed holding the best ipTM among the first k+1 seeds."""
    prev = np.concatenate([np.full((len(score), 1), -np.inf),
                           np.maximum.accumulate(score, axis=1)[:, :-1]], axis=1)
    lead = np.maximum.accumulate(np.where(score > prev, np.arange(score.shape[1]), -1), axis=1)
    return np.take_along_axis(quality, lead, axis=1)


def arm(frame, pose_ids, cohort, nseeds, perms):
    """[pose index, metric, selector, k] averaged over interfaces and draws."""
    out = np.zeros((len(pose_ids), len(METRICS), 2, nseeds))
    for interface, seeds in cohort.items():
        site = frame[frame.interface.eq(interface)]
        order = perms[interface]
        for pi, pose in enumerate(pose_ids):
            row = site[site.pose.eq(pose)].set_index("seed").reindex(seeds)
            assert row.dockq.notna().all(), f"{interface} pose {pose} is short a seed"
            q = row.dockq.to_numpy()[order]
            s = row.iptm.to_numpy()[order]
            oracle = np.maximum.accumulate(q, axis=1)
            selected = running_pick(q, s)
            assert (oracle >= selected - 1e-9).all()
            for m, thr in enumerate(THRESHOLDS):
                for j, v in enumerate((selected, oracle)):
                    out[pi, m, j] += (v if thr is None else v >= thr).mean(axis=0)
    return out / len(cohort)


def compute(pinned, free, nseeds):
    cohort = build_cohort(pinned, free, nseeds)
    if not cohort:
        raise ValueError(f"no interface has {nseeds} seeds with all five poses in both arms")
    rng = np.random.default_rng(20261201)
    perms = {i: np.argsort(rng.random((DRAWS, nseeds)), axis=1) for i in cohort}
    return (arm(pinned, PINNED_IDS, cohort, nseeds, perms),
            arm(free, FREE_IDS, cohort, nseeds, perms), cohort)


def tidy(pin, fre, nseeds):
    rows = []
    for name, a in [("Pinned noise", pin), ("Free noise", fre)]:
        for m, metric in enumerate(METRICS):
            for j, sel in enumerate(["ipTM-selected", "Oracle"]):
                for k in range(nseeds):
                    v = a[:, m, j, k]
                    rows.append((name, metric, sel, k + 1, v.mean(), v.min(), v.max(), *v))
    return pd.DataFrame(rows, columns=["arm", "metric", "selector", "seeds", "mean", "lo", "hi",
                                       *[f"pose{i}" for i in range(5)]])


def plot(df, cohort, nseeds, stem="figure2_pinned_noise"):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.15))
    fig.subplots_adjust(left=.062, right=.93, top=.72, bottom=.25, wspace=.46)
    titles = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)", "Medium or better (DockQ ≥ 0.49)"]
    colors = {"Oracle": "#62656A", "ipTM-selected": "#155B89"}
    styles = {"Free noise": "-", "Pinned noise": (0, (3.1, 2.1))}
    for col, (ax, metric) in enumerate(zip(axes, METRICS)):
        ax.set_title(titles[col], loc="left", fontsize=9, pad=8)
        for sel, color in colors.items():
            end = {}
            for name, style in styles.items():
                d = df.query("arm == @name and metric == @metric and selector == @sel"
                             ).sort_values("seeds")
                x, y = d.seeds.to_numpy(), d["mean"].to_numpy()
                ax.fill_between(x, d.lo, d.hi, color=color, alpha=.11, lw=0, zorder=0)
                ax.plot(x, y, color=color, ls=style, lw=1.6,
                        zorder=3 if name == "Pinned noise" else 2)
                end[name] = y[-1]
            gap = end["Free noise"] - end["Pinned noise"]
            ax.plot([nseeds + .13, nseeds + .45, nseeds + .45, nseeds + .13],
                    [end["Pinned noise"], end["Pinned noise"], end["Free noise"],
                     end["Free noise"]], lw=.85, color=color, clip_on=False)
            ax.text(nseeds + .68, (end["Pinned noise"] + end["Free noise"]) / 2,
                    f"{gap:+.3f}" if col == 0 else f"{100 * gap:+.1f} pp",
                    color=color, ha="left", va="center", fontsize=8, clip_on=False)
        ax.set(xlabel="Number of seeds", xlim=(1, nseeds), xticks=[1, 5, 10, nseeds][:None])
        if col:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    handles = [Line2D([], [], lw=1.8, color=colors[s], ls=styles[n], label=f"{s}, {n.lower()}")
               for s in ["Oracle", "ipTM-selected"] for n in ["Pinned noise", "Free noise"]]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.99, 1.0), ncol=2,
               frameon=False, handlelength=2.6, columnspacing=1.2, fontsize=8)
    fig.text(.062, .945, "Seed scaling with the diffusion noise pinned", weight="bold",
             fontsize=11)
    structures = len({i.split("_")[0] for i in cohort})
    fig.text(.062, .05,
             f"SAbDab2, {len(cohort):,} interfaces across {structures} structures, one pose per "
             f"seed. Pinned holds the diffusion seed at 555000 so pose index 200-204 carries "
             f"identical noise at every seed; free uses original poses 0-4. Curves average the "
             f"five pose indices, bands span their range. Brackets show free minus pinned at "
             f"{nseeds} seeds (pp = percentage points).", fontsize=7.1, wrap=True)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pinned-dockq", type=Path, required=True)
    p.add_argument("--pinned-iptm", type=Path, required=True)
    p.add_argument("--master", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=15)
    p.add_argument("--stem", default="figure2_pinned_noise")
    a = p.parse_args()
    pin_frame = load_pinned(a.pinned_dockq, a.pinned_iptm)
    free_frame = load_free(a.master)
    pin, fre, cohort = compute(pin_frame, free_frame, a.seeds)
    df = tidy(pin, fre, a.seeds)
    df.to_csv(HERE / f"{a.stem}.csv", index=False)
    plot(df, cohort, a.seeds, a.stem)
    print(f"{len(cohort)} interfaces, "
          f"{len({i.split('_')[0] for i in cohort})} structures, {a.seeds} seeds")
    for name in ["Pinned noise", "Free noise"]:
        d = df.query("arm == @name and metric == 'Mean DockQ' and seeds == @a.seeds")
        print(f"  {name:12s} at {a.seeds} seeds: "
              + "  ".join(f"{r.selector} {r['mean']:.4f}" for _, r in d.iterrows()))
