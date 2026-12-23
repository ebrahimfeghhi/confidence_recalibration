"""Within-draw changes in ipTM-selected quality as poses are added to fixed seeds.

The ipTM twin of deeprank_pose_gains_by_seed.py: same draws, same interfaces, same accumulation,
only the score column differs. Both import sampled_interfaces from figure2_iptm_15poses, which
keeps an interface only if it carries 15 seeds that each have all 15 poses, so the two panels are
drawn on the same physical draws wherever an interface appears in both.

The endpoints are checked against figure2_iptm_15poses.csv rather than trusted: seeds=k at one
pose per seed must reproduce that file's panel 2A, and 15 seeds at p poses must reproduce its
panel 2B. Those are the curves the paper already shows, so a disagreement means this script and
Figure 2 are not describing the same experiment.
"""
import argparse
from pathlib import Path

from figure2_iptm_15poses import HERE, N, DRAWS, METRICS, sampled_interfaces
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = [1, 5, 10, 15]
STEM = "iptm_pose_gains_by_seed"
SCORE = "iptm"


def compute(master):
    totals = np.zeros((DRAWS, len(SEEDS), N, len(METRICS)))
    sites = 0
    structures = set()
    for pdb, ids, dockq, priority, ordered in sampled_interfaces(master, SCORE):
        # The smallest priority identifies the top ipTM pose. Ties resolve to the lower seed then
        # the lower sample, exactly as in Figure 2 and in the shipped eval.
        best_seeds = np.minimum.accumulate(priority[ids], axis=1)[:, np.array(SEEDS) - 1, :]
        winners = np.minimum.accumulate(best_seeds, axis=2)
        quality = dockq[ordered[winners]]
        totals[..., 0] += quality
        totals[..., 1] += quality >= .23
        totals[..., 2] += quality >= .49
        sites += 1
        structures.add(pdb)
    if not sites:
        raise ValueError("no interface carries 15 seeds with 15 poses each")
    means = totals / sites
    gains = means - means[:, :, :1, :]
    stats = np.stack([means.mean(axis=0), gains.mean(axis=0),
                      *np.quantile(gains, [.025, .975], axis=0)], axis=-1)
    rows = [(s, p + 1, m, *stats[i, p, j]) for i, s in enumerate(SEEDS)
            for p in range(N) for j, m in enumerate(METRICS)]
    df = pd.DataFrame(rows, columns=["seeds", "poses_per_seed", "metric",
                                     "absolute_mean", "gain", "gain_p025", "gain_p975"])

    # ---- the two endpoints Figure 2 already publishes --------------------------------------
    ref = pd.read_csv(HERE / "figure2_iptm_15poses.csv")
    ref = ref[ref.selector.eq("ipTM-selected")]
    a = ref[ref.panel.eq("2A") & ref["count"].isin(SEEDS)].set_index(["count", "metric"])
    got = df[df.poses_per_seed.eq(1)].set_index(["seeds", "metric"]).reindex(a.index)
    np.testing.assert_allclose(got.absolute_mean, a["mean"], atol=1e-12, rtol=0)
    b = ref[ref.panel.eq("2B")].set_index(["count", "metric"])
    got = df[df.seeds.eq(15)].set_index(["poses_per_seed", "metric"]).reindex(b.index)
    np.testing.assert_allclose(got.absolute_mean, b["mean"], atol=1e-12, rtol=0)
    return df, sites, len(structures)


def plot(df, sites, structures, axes=None):
    """Draw the three gain panels. Standalone unless `axes` hands in three axes to draw on, in
    which case the caller owns the figure, its heading, legend and caption, and gets the handles."""
    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    embedded = axes is not None
    if not embedded:
        fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.25))
        fig.subplots_adjust(left=.077, right=.984, top=.71, bottom=.26, wspace=.36)
        fig.text(.077, .925, "ipTM selection as poses are added", fontsize=13, weight="bold")
    colors = ["#235b94", "#228267", "#ac6417", "#784e84"]
    styles = ["-", "--", "-.", ":"]
    for i, (metric, ax) in enumerate(zip(METRICS, axes)):
        for seeds, color, style in zip(SEEDS, colors, styles):
            v = df[df.seeds.eq(seeds) & df.metric.eq(metric)].sort_values("poses_per_seed")
            y = v.gain if i == 0 else v.gain * 100
            ax.plot(v.poses_per_seed, y, ls=style, lw=1.9, color=color,
                    label=f"{seeds} seed" if seeds == 1 else f"{seeds} seeds")
        ax.axhline(0, color="#85898e", lw=.65, zorder=0)
        ax.set(xlabel="Poses per seed", xlim=(1, 15.1), xticks=[1, 5, 10, 15])
        ax.set_title(["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)",
                      "Medium or better (DockQ ≥ 0.49)"][i], loc="left", fontsize=9, pad=9)
        ax.set_ylabel("Change in mean DockQ" if i == 0 else "Change (percentage points)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    low = min(axes[1].get_ylim()[0], axes[2].get_ylim()[0])
    high = max(axes[1].get_ylim()[1], axes[2].get_ylim()[1])
    for ax in axes[1:]:
        ax.set_ylim(low, high)
    if embedded:
        return axes[0].get_legend_handles_labels()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.99, .991), frameon=False, ncol=4, columnspacing=1.1, fontsize=8)
    fig.text(.077, .053, f"Gain is relative to one pose on the same seeds. Lines are means over "
                         f"{DRAWS} paired draws on {sites:,} SAbDab2 interfaces "
                         f"({structures} structures).", fontsize=7.4, color="#41474c")
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return axes[0].get_legend_handles_labels()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    df, sites, structures = compute(parser.parse_args().master)
    df.to_csv(HERE / f"{STEM}.csv", index=False)
    plot(df, sites, structures)
    print(f"{sites:,} interfaces, {structures} structures, {DRAWS} draws")
    print(df[df.poses_per_seed.eq(15)].pivot(index="seeds", columns="metric", values="gain"))
