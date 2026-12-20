"""Summarize matched PAE losses with input-level paired bootstrap intervals."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


KEYS = ("crop_e12", "crop_e15", "full_e12", "full_e15")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    shards = sorted(args.data.glob("rank*.jsonl"))
    rows = [json.loads(line) for file in shards for line in file.read_text().splitlines()]
    if len(shards) != 4 or len(rows) != 200 or len({r["input_id"] for r in rows}) != 200:
        raise ValueError("Expected four completed shards with 200 distinct inputs")
    for row in rows:
        if (len(set(row["crop_tokens"])) != 256 or min(row["crop_tokens"]) < 0
                or max(row["crop_tokens"]) >= row["tokens"] or row["tokens"] <= 256
                or any(len(row[key]) != 30 for key in KEYS)):
            raise ValueError(f"Incorrect matched pose or crop count for {row['input_id']}")

    scores = np.asarray([[row[key] for key in KEYS] for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("The results contain non-finite scores")
    item_means = scores.mean(axis=2)
    crop12, crop15, full12, full15 = item_means.T
    crop_delta = crop15 - crop12
    full_delta = full15 - full12
    changes = np.asarray([crop_delta, full_delta, full_delta - crop_delta]).T
    rng = np.random.default_rng(12152026)
    indices = rng.integers(len(rows), size=(10000, len(rows)))
    interval = np.quantile(changes[indices].mean(axis=1), [.025, .975], axis=0)
    estimates = changes.mean(axis=0)
    means = item_means.mean(axis=0)
    labels = ("Cropped context", "Full context", "Full minus cropped")
    for key, value in zip(KEYS, means):
        print(f"{key}: {value:.6f}")
    for label, value, lo, hi in zip(labels, estimates, *interval):
        print(f"{label}: {value:+.6f} [{lo:+.6f}, {hi:+.6f}]")

    ink, gray = "#182132", "#536174"
    colors = ("#257771", "#2962a3", "#735393")
    fig, (levels, deltas) = plt.subplots(1, 2, figsize=(10.3, 4.6))
    fig.subplots_adjust(left=.085, right=.975, top=.72, bottom=.19, wspace=.37)
    fig.text(.075, .92, "How input context affects PAE", fontsize=20, fontweight="bold", color=ink)
    fig.text(.075, .84, "200 Train inputs · 6,000 poses · the same residue pairs in both contexts",
             fontsize=10, color=gray)
    levels.set(title="Mean PAE loss", xticks=(12, 15), xlabel="Checkpoint epoch", xlim=(11.5, 15.5))
    for start, label, color in zip((0, 2), labels, colors):
        levels.plot([12, 15], means[start:start + 2], "o-", c=color, label=label, lw=1.8)
    levels.legend(loc="best", fontsize=8, frameon=False)
    deltas.set(title="Change from epoch 12 to 15", xticks=range(3),
               xticklabels=("Cropped", "Full", "Full minus\ncropped"))
    deltas.axhline(0, color="#8c99a8", lw=1, ls="--")
    for x, (estimate, color) in enumerate(zip(estimates, colors)):
        error = np.abs(interval[:, x] - estimate)[:, None]
        deltas.errorbar(x, estimate, yerr=error, fmt="o", c=color, capsize=4)
    fig.text(.58, .051, "95% paired intervals across Train inputs", fontsize=8.5, color=gray)
    for ax in (levels, deltas):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a9b7c6")
        ax.tick_params(length=0, pad=6, labelsize=9, colors=gray)
        ax.title.set_color(ink)
        ax.grid(axis="y", color="#e5eaf0", lw=.75)
        ax.set_axisbelow(True)
    fig.savefig(args.figure, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
