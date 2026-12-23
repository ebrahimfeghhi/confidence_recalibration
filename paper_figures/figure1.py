"""Generate Figure 1 from extra_training/training/fold/abag_all_results.csv.

Run python paper_figures/figure1.py. Requires numpy, pandas and matplotlib.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASETS = [("sabdab", "SAbDab2", 15), ("pxm", "PXMeter", 100), ("foldbench", "FoldBench", 100)]
KEY = ["dataset", "structure", "interface", "seed", "pose"]
SCORES = ["Oracle mean", "ipTM mean", "Oracle acceptable", "ipTM acceptable", "Oracle medium", "ipTM medium"]
DRAWS = 300
BOOTSTRAPS = 5000


def read_poses(path):
    data = pd.read_csv(path, usecols=KEY + ["dockq", "iptm", "pose_set"])
    data = data.loc[data.pose_set.eq("orig") & data.pose.isin(range(5))].drop_duplicates()
    if data.duplicated(KEY).any() or not np.isfinite(data[["dockq", "iptm"]]).all().all():
        raise ValueError("Conflicting pose records or missing scores")
    return data.sort_values(KEY)


def summarize_sites(data, budget):
    rng = np.random.default_rng(20261128)
    rows = []
    for (structure, interface), poses in data.groupby(["structure", "interface"], sort=True):
        complete = poses[poses.groupby("seed").pose.transform("size").eq(5)]
        q = complete.dockq.to_numpy().reshape(-1, 5)
        if len(q) < budget:
            continue
        iptm = complete.iptm.to_numpy().reshape(-1, 5)
        # Compute the best pose per seed first; ties retain the first sample.
        best_score = iptm.max(axis=1)
        selected = q[np.arange(len(q)), iptm.argmax(axis=1)]
        best_quality = q.max(axis=1)
        if len(q) == budget:
            seeds = np.arange(budget)[None, :]
        else:
            seeds = np.sort(rng.random((DRAWS, len(q))).argsort(axis=1)[:, :budget], axis=1)
        oracle = best_quality[seeds].max(axis=1)
        winning_seed = seeds[np.arange(len(seeds)), best_score[seeds].argmax(axis=1)]
        pick = selected[winning_seed]
        assert np.all(oracle >= pick)
        rows.append([structure, interface, oracle.mean(), pick.mean(),
                     (oracle >= .23).mean(), (pick >= .23).mean(),
                     (oracle >= .49).mean(), (pick >= .49).mean()])
    return pd.DataFrame(rows, columns=["structure", "interface", *SCORES])


def cluster_intervals(sites, columns=SCORES):
    # Sample structures uniformly and keep all their interfaces on every draw.
    grouped = sites.groupby("structure")[columns]
    sums, counts = grouped.sum().to_numpy(), grouped.size().to_numpy()
    draws = np.random.default_rng(13571).integers(len(counts), size=(BOOTSTRAPS, len(counts)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]
    return np.quantile(estimates, [.025, .975], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT.parent / "extra_training/training/fold/abag_all_results.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = read_poses(args.input)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True)
    fig.subplots_adjust(left=.055, right=.99, top=.73, bottom=.15, wspace=.17)
    summary = []
    for ax, (key, name, budget) in zip(axes, DATASETS):
        sites = summarize_sites(data[data.dataset.eq(key)], budget)
        values = sites[SCORES].mean().to_numpy()
        low, high = cluster_intervals(sites)
        for i, metric in enumerate(SCORES):
            summary.append([name, len(sites), sites.structure.nunique(), budget, metric, values[i], low[i], high[i]])
        x = np.array([0, .40, 1.04, 1.44, 2.08, 2.48])
        bars = ax.bar(x, values, width=.37, color=["#374e63", "#168079"]*3, zorder=2)
        ax.errorbar(x, values, [values-low, high-values], fmt="none", color="#253849", capsize=2, lw=1, zorder=3)
        for i, xpos in enumerate(x):
            label = f"{values[i]:.3f}" if i < 2 else f"{values[i]:.1%}"
            ax.text(xpos, high[i]+.028, label, ha="center", size=8.3, weight="bold")
        ax.set_title(f"{name}\n{len(sites):,} interfaces  ·  {budget} seeds", size=11, pad=10)
        ax.set_xticks([.20, 1.24, 2.28], ["Mean DockQ", "DockQ ≥ 0.23", "DockQ ≥ 0.49"], fontsize=10)
        ax.set_ylim(0, 1.09)
        ax.set_yticks([0, .25, .50, .75, 1])
        ax.grid(axis="y", color="#dde4e8", linewidth=.8, zorder=0)
        ax.spines[["left","top","right"]].set_visible(False)
        ax.spines["bottom"].set_color("#a7b3bb")
        ax.tick_params(length=0, labelsize=9)
    fig.legend([bars[0],bars[1]], ["Best available pose (oracle)", "Pose selected by ipTM"],
               loc="upper center", ncol=2, frameon=False, fontsize=11)
    fig.savefig(args.output_dir / "figure1.png", dpi=190, facecolor="white")
    pd.DataFrame(summary, columns=["dataset","interfaces","structures","seeds","metric","estimate","ci_low","ci_high"]).to_csv(
        args.output_dir / "figure1_values.csv", index=False)


if __name__ == "__main__":
    main()
