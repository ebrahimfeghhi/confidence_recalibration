"""Mean ground-truth DockQ of all candidates in the Protenix Figure 2 draws."""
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
            seed_means = quality[ids[:, :, :depth]].mean(axis=2)
            totals[i] += seed_means.cumsum(axis=1) / seed_counts
        structures.add(pdb)
        sites += 1
    if sites == 0:
        raise ValueError("No complete interfaces in the Figure 2 cohort")
    draws = totals / sites
    rows = []
    for depth, values in zip(depths, draws):
        low, high = np.quantile(values, [.025, .975], axis=0)
        rows.extend(zip([depth] * N, seed_counts, values.mean(axis=0), low, high))
    df = pd.DataFrame(rows, columns=["poses_per_seed", "seeds", "mean_dockq", "draw_p025", "draw_p975"])
    benchmark = pd.read_csv(HERE / "figure2_values.csv")
    one = benchmark.query("seeds == 1 and poses_per_seed == 1 and metric == 'Mean DockQ'")
    np.testing.assert_allclose(df.mean_dockq.iloc[0], one["mean"], atol=1e-12, rtol=0)
    return df, sites, len(structures)


def plot(df, sites, structures):
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for depth, color, style, label in [(1, "#1c638e", "--", "1 original pose per seed"),
                                       (N, "#ad591e", "-", "All 15 poses per seed")]:
        d = df[df.poses_per_seed.eq(depth)]
        ax.fill_between(d.seeds, d.draw_p025, d.draw_p975, color=color, alpha=.13, linewidth=0)
        ax.plot(d.seeds, d.mean_dockq, color=color, ls=style, lw=2, label=label)
    ax.set(xlim=(1, N), xticks=[1, 3, 5, 10, 15], xlabel="Number of seeds",
           ylabel="Mean DockQ across all poses")
    ax.set_title("Average quality of the sampled poses", loc="left", weight="bold", pad=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.text(.015, .016, f"{sites:,} SAbDab2 interfaces · {structures} structures · Shading spans the middle 95% of 300 draws.", fontsize=8)
    fig.subplots_adjust(left=.15, right=.97, top=.875, bottom=.22)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"mean_candidate_dockq.{ext}", dpi=240, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    df, sites, structures = compute(parser.parse_args().master)
    df.to_csv(HERE / "mean_candidate_dockq.csv", index=False)
    plot(df, sites, structures)
    print(sites, structures, df[df.seeds.isin([1, 15])].to_string(index=False))
