"""Publish the completed epochs of one DockQ training arm."""

import argparse
from collections import defaultdict
import csv
import math
from pathlib import Path
import re


LOSS_LABELS = {
    "dockq_percentile_mse": "DockQ percentile MSE",
    "pae_loss": "Standard PAE loss",
    "loss": "Weighted training objective",
}
ROUNDS_PER_EPOCH = 10


def read_history(runs, prefix, through=None):
    history = []
    for run in sorted(runs.glob(f"{prefix}-e[0-9]*")):
        trajectory = run / "trajectory.csv"
        if not trajectory.is_file():
            continue
        closed = {}
        for path in run.glob("head_ep*_step*.pt"):
            match = re.fullmatch(r"head_ep(\d+)_step(\d+)\.pt", path.name)
            if match is not None and (run / f"resume_ep{match[1]}.pt").is_file():
                epoch = int(match[1])
                if through is None or epoch <= through:
                    closed[epoch] = int(match[2])
        batches = defaultdict(dict)
        with trajectory.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("step_ok") != "1":
                    continue
                epoch, step = int(row["epoch"]), int(row["step"])
                if epoch not in closed or step > closed[epoch]:
                    continue
                count = int(row["batch_n"])
                values = {key: float(row[f"batch_{key}"]) for key in LOSS_LABELS if row.get(f"batch_{key}")}
                values["targets_per_pose"] = float(row["batch_dockq_visible_per_pose"])
                if (count <= 0 or step in batches[epoch] or "dockq_percentile_mse" not in values
                        or not all(math.isfinite(value) for value in values.values())):
                    raise ValueError(f"Invalid loss row in {run.name} at epoch {epoch}, step {step}")
                batches[epoch][step] = count, values
        for epoch, rows in sorted(batches.items()):
            if max(rows) != closed[epoch]:
                continue
            poses = sum(count for count, _ in rows.values())
            targets = round(sum(count * values["targets_per_pose"] for count, values in rows.values()))
            summary = {"epoch": epoch, "updates": len(rows), "poses": poses, "targets": targets}
            for key in LOSS_LABELS:
                if all(key in values for _, values in rows.values()):
                    summary[key] = sum(count * values[key] for count, values in rows.values()) / poses
            history.append(summary)
    history.sort(key=lambda row: row["epoch"])
    if not history or len({row["epoch"] for row in history}) != len(history):
        raise ValueError("Expected exactly one loss summary per completed epoch")
    if through is not None and history[-1]["epoch"] != through:
        raise ValueError(f"Epoch {through} is still missing its final loss update")
    return history


def write_loss_table(table, history):
    temporary = table.with_suffix(".tmp")
    fields = ["epoch", "updates", "poses", "targets", *LOSS_LABELS, "midpoint_mse"]
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(table)


def full_epoch_history(history):
    passes = []
    for end in range(ROUNDS_PER_EPOCH, len(history) + 1, ROUNDS_PER_EPOCH):
        block = history[end - ROUNDS_PER_EPOCH:end]
        if [row["epoch"] for row in block] != list(range(end - ROUNDS_PER_EPOCH + 1, end + 1)):
            raise ValueError(f"Incomplete training rounds in full epoch {end // ROUNDS_PER_EPOCH}")
        summary = {"epoch": end // ROUNDS_PER_EPOCH,
                   **{key: sum(row[key] for row in block) for key in ("updates", "poses", "targets")}}
        for key in (*LOSS_LABELS, "midpoint_mse"):
            if all(key in row for row in block):
                summary[key] = math.fsum(row[key] * row["poses"] for row in block) / summary["poses"]
        passes.append(summary)
    return passes


def render(history, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    destination.mkdir(parents=True, exist_ok=True)
    write_loss_table(destination / "training_loss.csv", history)
    history = full_epoch_history(history)
    write_loss_table(destination / "training_loss_by_epoch.csv", history)
    if not history:
        return
    metrics = tuple(LOSS_LABELS) if "pae_loss" in history[-1] else ("dockq_percentile_mse",)
    fig, axes = plt.subplots(1, len(metrics), squeeze=False,
                             figsize=(5.25 * len(metrics), 3.7), layout="constrained")
    for ax, key in zip(axes[0], metrics, strict=True):
        x, y = zip(*[(row["epoch"], row[key]) for row in history if key in row], strict=True)
        ax.plot(x, y, marker="o", markersize=4, color="#087d7b", lw=1.8, label="Trained head")
        if key == "dockq_percentile_mse":
            reference = [(row["epoch"], row["midpoint_mse"]) for row in history if "midpoint_mse" in row]
            if reference:
                ax.plot(*zip(*reference, strict=True), color="#64748b", linestyle="--", marker=".",
                        label="Constant 0.5 on matched targets")
                ax.legend(frameon=False, fontsize=8)
        if len(x) <= 10:
            for epoch, loss in zip(x, y, strict=True):
                ax.annotate(f"{loss:.4f}", (epoch, loss), xytext=(0, 7),
                            textcoords="offset points", ha="center", fontsize=8)
        ax.set_title(LOSS_LABELS[key], loc="left", fontweight="bold")
        ax.set_xlabel("Epoch (one full pose pass)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.grid(axis="y", color="#e2e8f0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.14 if len(x) <= 2 else .04, y=.25)
    plot = destination / "training_loss.png"
    temporary = plot.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=175, facecolor="white")
    plt.close(fig)
    temporary.replace(plot)


def publish(runs, prefix, destination, through):
    history = read_history(runs, prefix, through)
    reference = destination.parent / "dockq_midpoint_reference.csv"
    if reference.is_file():
        with reference.open(newline="") as stream:
            targets = {int(row["epoch"]): row for row in csv.DictReader(stream)}
        for row in history:
            expected = targets.get(row["epoch"])
            if expected and all(row[key] == int(expected[key]) for key in ("poses", "targets")):
                row["midpoint_mse"] = float(expected["midpoint_mse"])
    render(history, destination)
    for row in history[-2:]:
        values = ", ".join(f"{LOSS_LABELS[key]} {row[key]:.6g}" for key in LOSS_LABELS if key in row)
        print(f"Epoch {row['epoch']} training loss ({row['poses']:,} poses): {values}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--through", type=int)
    args = parser.parse_args()
    publish(args.runs, args.prefix, args.out, args.through)


if __name__ == "__main__":
    main()
