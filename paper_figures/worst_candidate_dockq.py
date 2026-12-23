"""Lowest ground-truth DockQ per interface in the Protenix Figure 2 draws."""
import argparse
from pathlib import Path

from figure2_iptm_15poses import DRAWS, HERE, N, sampled_interfaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute(master):
    depths = (1, N)
    totals = np.zeros((len(depths), DRAWS, N))
    seed_counts = np.arange(1, N + 1)
    sites = 0
    structures = set()
    for pdb, ids, quality, _, _ in sampled_interfaces(master, "iptm"):
        for i, depth in enumerate(depths):
            seed_minima = quality[ids[:, :, :depth]].min(axis=2)
            totals[i] += np.minimum.accumulate(seed_minima, axis=1)
        structures.add(pdb)
        sites += 1
    if sites == 0:
        raise ValueError("No complete interfaces in the Figure 2 cohort")
    draws = totals / sites
    assert (np.diff(draws, axis=2) <= 1e-12).all()
    assert (draws[1] <= draws[0] + 1e-12).all()
    rows = []
    for depth, values in zip(depths, draws):
        low, high = np.quantile(values, [.025, .975], axis=0)
        rows.extend(zip([depth] * N, seed_counts, values.mean(axis=0), low, high))
    df = pd.DataFrame(rows, columns=["poses_per_seed", "seeds", "mean_min_dockq", "draw_p025", "draw_p975"])
    benchmark = pd.read_csv(HERE / "figure2_values.csv")
    one = benchmark.query("seeds == 1 and poses_per_seed == 1 and metric == 'Mean DockQ'")
    np.testing.assert_allclose(df.mean_min_dockq.iloc[0], one["mean"], atol=1e-12, rtol=0)
    return df, sites, len(structures)


def plot(df, sites, structures):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for depth, color, style, label in [(1, "#1c638e", "--", "1 original pose per seed"),
                                       (N, "#ad591e", "-", "All 15 poses per seed")]:
        d = df[df.poses_per_seed.eq(depth)]
        ax.fill_between(d.seeds, d.draw_p025, d.draw_p975, color=color, alpha=.13, linewidth=0)
        ax.plot(d.seeds, d.mean_min_dockq, color=color, ls=style, lw=2, label=label)
    ax.set(xlim=(1, N), xticks=[1, 3, 5, 10, 15], xlabel="Number of seeds",
           ylabel="Lowest DockQ per interface (mean)")
    ax.set_title("Quality of the worst pose in each pool", loc="left", weight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(.015, .016, f"{sites:,} SAbDab2 interfaces · {structures} structures · Shading spans the middle 95% of 300 draws.", fontsize=8)
    fig.subplots_adjust(left=.15, right=.97, top=.875, bottom=.22)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"worst_candidate_dockq.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    df, sites, structures = compute(parser.parse_args().master)
    df.to_csv(HERE / "worst_candidate_dockq.csv", index=False)
    plot(df, sites, structures)
    print(sites, structures, df[df.seeds.isin([1, 15])].to_string(index=False))
