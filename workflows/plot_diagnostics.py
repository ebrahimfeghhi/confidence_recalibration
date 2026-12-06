"""Plot paired checkpoint differences with bootstrap intervals over blueprints."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter
import numpy as np

ARMS = {
    "shipped": ("Shipped", "#64748b"),
    "lam0": ("λ = 0", "#5048a0"),
    "lam0.1": ("λ = 0.1", "#23767b"),
    "lam1.0": ("λ = 1.0", "#b2582d"),
    "pair-drop20": ("Trunk pair dropout (20%)", "#80578e"),
}
PANELS = {
    "rank": ("Ranking and selection", "Change from shipped  ·  higher is better", (
        ("spearman", "Within-seed Spearman"),
        ("selected_dockq", "Selected DockQ"),
        ("acceptable_023", "Fraction above DockQ 0.23"),
        ("acceptable_049", "Fraction above DockQ 0.49"),
    )),
    "centred": ("Centred PAE diagnostics", "Change from shipped", (
        ("centred_corr", "Pearson r"), ("centred_r2", "R²"), ("sd_ratio", "Predicted / true SD"),
    )),
    "loss": ("PAE losses", "Percent change from shipped  ·  lower is better", (
        ("pae_loss_mean", "Standard PAE"), ("centred_pae", "Centred PAE"),
    )),
}


def read_pairs(path):
    arms = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            key = row["structure"]
            if row["arm"] not in ARMS:
                raise ValueError(f"Unknown checkpoint arm {row['arm']}")
            target = arms.setdefault(row["arm"], {})
            if key in target:
                raise ValueError(f"Multiple rows for {row['arm']}/{key}; plot the per-structure table")
            target[key] = row
    base_rows = next(iter(arms.values()), {})
    paired = sorted(base_rows)
    if not paired or any(rows.keys() != base_rows.keys() for rows in arms.values()):
        raise ValueError("All checkpoints must cover the same blueprints")
    for pdb in paired:
        memberships = {(arm_rows[pdb].get("seed"), arm_rows[pdb].get("n_blueprints"))
                       for arm_rows in arms.values()}
        if len(memberships) != 1:
            raise ValueError(f"Checkpoint cohorts differ for {pdb}")
    return paired, arms


def interval(paired, values, arm, reference, metric, draws, seed):
    difference = np.asarray([float(values[arm][key][metric]) -
                             float(values[reference][key][metric]) for key in paired])
    difference = difference[np.isfinite(difference)]
    if not len(difference):
        raise ValueError(f"No matched values for {arm}/{metric}")
    rng = np.random.default_rng(seed)
    sampled_means = difference[rng.integers(len(difference), size=(draws, len(difference)))].mean(1)
    low, high = np.quantile(sampled_means, (.025, .975))
    return difference.mean(), low, high, len(difference)


def plot(path, stem, draws, seed, reference):
    paired, values = read_pairs(path)
    reference = reference or "shipped"
    if reference not in values:
        raise ValueError(f"Reference arm {reference} is missing")
    comparisons = [(arm, *ARMS[arm]) for arm in ARMS if arm in values and arm != reference]
    if not comparisons:
        raise ValueError("At least two arms are required")
    reference_label = ARMS[reference][0]
    min_pairs = len(paired)
    structure_table = "n_blueprints" in values[reference][paired[0]]
    subtitle = f"Epoch 10   ·   {len(paired)} matched blueprints   ·   30 uncropped poses each"
    if structure_table:
        blueprint_count = sum(int(values[reference][pdb]["n_blueprints"]) for pdb in paired)
        subtitle = (f"Epoch 10   ·   {len(paired)} matched structures   ·   {blueprint_count:,} blueprints"
                    "   ·   30 uncropped poses each")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#132339", "axes.labelcolor": "#334155",
                         "xtick.color": "#334155", "ytick.color": "#334155",
                         "pdf.fonttype": 42}):
        fig, axes = plt.subplot_mosaic([["rank", "centred"], ["rank", "loss"]],
                                       figsize=(13, 6.9))
        wide_legend = any(arm == "pair-drop20" for arm, _, _ in comparisons)
        fig.subplots_adjust(left=.20, right=.972, bottom=.15, top=.74 if wide_legend else .77,
                            wspace=.69, hspace=.86)
        fig.suptitle("How fine-tuning changed confidence-head performance",
                     x=.05, y=.955, ha="left", fontsize=21, fontweight="bold")
        fig.text(.05, .885, subtitle,
                 ha="left", fontsize=11.5, color="#475569")
        fig.legend([Line2D([0], [0], color=color, marker="o", lw=2)
                    for _, _, color in comparisons], [label for _, label, _ in comparisons],
                   loc="upper right", bbox_to_anchor=(.98, .86 if wide_legend else .92),
                   frameon=False, ncol=len(comparisons))
        for panel, (title, xlabel, metrics) in PANELS.items():
            ax = axes[panel]
            y = np.arange(len(metrics))[::-1]
            bounds = [0.]
            ax.axvline(0, color="#778599", lw=1.2, zorder=1)
            offsets = np.linspace(.19, -.19, len(comparisons))
            for offset, (arm, _, color) in zip(offsets, comparisons):
                for row, (metric, _) in enumerate(metrics):
                    effect, lower, upper, n = interval(paired, values, arm, reference, metric, draws, seed)
                    min_pairs = min(min_pairs, n)
                    if panel == "loss":
                        baseline = np.mean([float(values[reference][key][metric]) for key in paired])
                        effect, lower, upper = (100 * v / baseline for v in (effect, lower, upper))
                    bounds.extend((lower, upper))
                    y_at = y[row] + offset
                    ax.hlines(y_at, lower, upper, lw=2, color=color, zorder=3)
                    ax.scatter(effect, y_at, s=36, color=color, edgecolor="white",
                               linewidth=.55, zorder=4)
                    print(f"{arm:8} {metric:19} {effect:+.5f} "
                          f"[{lower:+.5f}, {upper:+.5f}] ({n} paired)")
            pad = max(.003, .08 * (max(bounds) - min(bounds)))
            ax.set_xlim(min(bounds) - pad, max(bounds) + pad)
            ax.set_ylim(-.48, len(metrics) - .52)
            ax.set_yticks(y, [label for _, label in metrics])
            ax.set_title(title, loc="left", fontweight="bold", fontsize=14, pad=12)
            ax.set_xlabel(xlabel.replace("shipped", reference_label), labelpad=8, fontsize=10.5)
            if panel == "rank":
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            if panel == "loss":
                ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            ax.grid(axis="x", color="#e3e9f0")
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#c8d2df")
        note = "Dots are mean paired changes. Bars show 95% paired bootstrap intervals."
        if min_pairs < len(paired):
            note += f" Spearman uses {min_pairs} structures with defined ranks."
        fig.text(.05, .045, note, ha="left", fontsize=10.2, color="#475569")
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
        fig.savefig(stem.with_suffix(".png"), dpi=180, facecolor="white")
        plt.close(fig)


def plot_absolute(path, stem, draws, seed):
    paired, values = read_pairs(path)
    arms = [arm for arm in ARMS if arm in values]
    labels = [ARMS[arm][0] for arm in arms]
    colors = [ARMS[arm][1] for arm in arms]
    titles = {"centred_corr": "Centred Pearson r", "centred_r2": "Centred R²",
              "sd_ratio": "Predicted / true PAE SD",
              "pae_loss_mean": "Standard PAE loss", "centred_pae": "Centred PAE loss"}
    metrics = [(metric, titles.get(metric, label))
               for _, _, entries in PANELS.values() for metric, label in entries]
    actual = values[arms[0]][paired[0]]
    if "n_blueprints" in actual:
        n = sum(int(values[arms[0]][key]["n_blueprints"]) for key in paired)
        cohort = f"{len(paired)} matched training structures   ·   {n:,} blueprints"
    else:
        cohort = f"{len(paired)} matched blueprints"

    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": "#132339", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(3, 3, figsize=(13, 8.5 if len(arms) > 3 else 8.1))
        fig.subplots_adjust(left=.175 if "pair-drop20" in arms else .115, right=.98,
                            bottom=.115, top=.79, wspace=.35, hspace=.78)
        fig.suptitle("Epoch-10 confidence-head diagnostics", x=.05, y=.945, ha="left",
                     fontsize=22, fontweight="bold")
        fig.text(.05, .878, f"{cohort}   ·   30 uncropped poses each",
                 fontsize=11.5, color="#475569")
        y = np.arange(len(arms))[::-1]
        min_pairs = len(paired)
        for panel, (ax, (metric, title)) in enumerate(zip(axes.flat, metrics)):
            matrix = np.asarray([[float(values[arm][key][metric]) for key in paired] for arm in arms])
            matrix = matrix[:, np.isfinite(matrix).all(axis=0)]
            count = matrix.shape[1]
            if count == 0:
                raise ValueError(f"No matched values for {metric}")
            min_pairs = min(min_pairs, count)
            rng = np.random.default_rng(seed)
            sample = rng.integers(count, size=(draws, count))
            centres = matrix.mean(axis=1)
            bounds = np.quantile(matrix[:, sample].mean(axis=-1), (.025, .975), axis=1)
            for j, (arm, mean, color, pos) in enumerate(zip(arms, centres, colors, y)):
                lo, hi = bounds[:, j]
                ax.hlines(pos, lo, hi, color=color, linewidth=2.1, zorder=3)
                ax.scatter(mean, pos, color=color, s=31, edgecolor="white", linewidth=.5, zorder=4)
                print(f"{arm:11} {metric:19} {mean:+.5f} [{lo:+.5f}, {hi:+.5f}] ({count} paired)")
            lo, hi = bounds.min(), bounds.max()
            margin = max(1e-4, .09 * (hi - lo))
            ax.set_xlim(lo - margin, hi + margin)
            ax.set_ylim(-.55, len(arms) - .45)
            ax.set_yticks(y, labels if panel % 3 == 0 else [""] * len(arms))
            ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=8)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            if metric.startswith("acceptable_"):
                ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
            ax.grid(axis="x", color="#e3e9f0")
            ax.set_axisbelow(True)
            ax.tick_params(axis="both", length=0, labelsize=9.5, colors="#334155")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#c8d2df")
        note = "Bars show 95% structure-bootstrap intervals for each mean. Lower is better for both PAE losses."
        if min_pairs < len(paired):
            note += f" Spearman uses {min_pairs} structures with defined ranks."
        fig.text(.05, .04, note, fontsize=9.8, color="#475569")
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
        fig.savefig(stem.with_suffix(".png"), dpi=180, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--by-blueprint", type=Path)
    data.add_argument("--by-structure", type=Path)
    parser.add_argument("--stem", required=True, type=Path, help="output filename without extension")
    parser.add_argument("--reference", choices=ARMS,
                        help="plot paired changes from this head (default: original metric units)")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    source = args.by_structure or args.by_blueprint
    if args.reference:
        plot(source, args.stem, args.draws, args.seed, args.reference)
    else:
        plot_absolute(source, args.stem, args.draws, args.seed)


if __name__ == "__main__":
    main()
