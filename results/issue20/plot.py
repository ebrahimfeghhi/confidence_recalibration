"""Plot paired per-input gains against continuous Train antigen similarity."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

from analyze import BINS, CHECKPOINTS, METRICS, SIMILARITY


def plot(source, destination):
    frame = pd.read_csv(source)
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, sharey="col")
    titles = ("Within-seed Spearman", "Within-seed top-1 DockQ", "Pooled top-1 DockQ")
    labels = ("Full head 1e-3\nEpoch 4", "Full head 1e-4\nEpoch 2", "Triangle LoRA\nEpoch 1")
    colors = ("#507086", "#387C97", "#8961AE")
    for row, (checkpoint, label) in enumerate(zip(CHECKPOINTS, labels)):
        subset = frame.loc[frame.checkpoint.eq(checkpoint)]
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            ax.spines[["right", "top"]].set_visible(False)
            ax.axhline(0, color="#404751", linewidth=1, zorder=1)
            for split in (.5, .7):
                ax.axvline(split, color="#B5BDC7", linewidth=.8, linestyle="--", zorder=0)
            for category, color in zip(BINS, colors):
                points = subset.loc[subset.tm_bin.eq(category)].dropna(subset=[metric])
                ax.scatter(points[SIMILARITY], points[metric], alpha=.32, s=13,
                           color=color, linewidths=0, zorder=2)
                ax.scatter(points[SIMILARITY].median(), points[metric].mean(), s=62,
                           marker="D", color=color, edgecolor="white", linewidth=.8, zorder=3)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            if row == 0:
                ax.set_title(titles[col], fontsize=12, loc="left", pad=12)
            if col == 0:
                ax.set_ylabel(label, fontsize=10, labelpad=12)
    fig.suptitle("Fine-tuning gains by Val antigen similarity to Train", x=.092, y=.979,
                 ha="left", fontsize=19, fontweight="bold")
    fig.text(.092, .929, "Fine-tuned minus shipped on the same uncropped poses",
             fontsize=11, color="#384457")
    fig.supxlabel("Best screened antigen TM-score", x=.55, y=.066, fontsize=11)
    fig.text(.55, .025, "Dots are individual Val inputs. Diamonds are bin means at median TM-score.",
             ha="center", fontsize=10, color="#384457")
    fig.subplots_adjust(left=.12, right=.98, bottom=.13, top=.865, wspace=.29, hspace=.19)
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.source, args.destination)
