"""Render matched uncropped loss and pooled-seed selection results."""

from collections import defaultdict
import fcntl
import json
import math
from pathlib import Path
import re

from diagnose import key
from recompute_results459_iptm import csv_rows


METRICS = {
    "spearman": "Spearman across seeds",
    "selected_dockq": "Mean selected DockQ",
    "acceptable_023": "Fraction above DockQ 0.23",
    "acceptable_049": "Fraction above DockQ 0.49",
    "first_acceptable": "Mean first acceptable rank ↓",
}
ARMS = {
    "baseline": ("DockQ only", "#087d7b"),
    "parity": ("PAE + DockQ at parity", "#6354a8"),
    "tenfold": ("PAE + DockQ at 10× parity", "#b25820"),
}
ROUNDS_PER_EPOCH = 10


def read_predictions(plans):
    rows = {}
    for plan in plans:
        predictions = plan.with_name(plan.name.replace("plan_", "scores_", 1))
        expected_rows = list(csv_rows(plan))
        expected = {key(row): row for row in expected_rows}
        scored = list(csv_rows(predictions))
        found = {key(row): row for row in scored}
        if (len(found) != len(scored) or len(expected) != len(expected_rows)
                or expected.keys() != found.keys() or rows.keys() & found.keys()):
            raise ValueError(f"Unexpected pose or interface identities in {predictions}")
        for identity, row in found.items():
            planned = expected[identity]
            if (any(row[name] != planned[name] for name in ("a", "b", "dockq", "shipped"))
                    or not math.isfinite(float(row["predicted"]))):
                raise ValueError(f"Prediction disagrees with the evaluation plan at {identity}")
        rows.update(found)
    return rows


def evaluate_losses(rows, master):
    groups = defaultdict(list)
    remaining = set(rows)
    for target in csv_rows(master):
        identity = key(target)
        if identity not in rows:
            continue
        scored = rows[identity]
        if identity not in remaining:
            raise ValueError(f"Duplicate percentile target at {identity}")
        if (sorted(target["dockq_chains"].split("+")) != sorted((scored["a"], scored["b"]))
                or float(target["dockq"]) != float(scored["dockq"])):
            raise ValueError(f"Percentile target has different interface data at {identity}")
        percentile = float(target["dockq_percentile"])
        if not 0 <= percentile <= 1:
            raise ValueError(f"Invalid DockQ percentile at {identity}")
        groups[identity[:2]].append((identity[2], float(scored["predicted"]), percentile))
        remaining.remove(identity)
    if remaining or not groups:
        raise ValueError(f"Missing DockQ percentile targets for {len(remaining)} evaluation rows")
    n_poses = 0
    loss, midpoint = [], []
    for group in groups.values():
        poses = len({pose for pose, _, _ in group})
        n_poses += poses
        loss.append(poses * math.fsum((predicted - target) ** 2 for _, predicted, target in group) / len(group))
        midpoint.append(poses * math.fsum((.5 - target) ** 2 for _, _, target in group) / len(group))
    return dict(poses=n_poses, targets=len(rows), dockq_percentile_mse=math.fsum(loss) / n_poses,
                midpoint_mse=math.fsum(midpoint) / n_poses)


def render(suite, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    history = {}
    for arm in ARMS:
        records = [(int(path.parents[1].name.removeprefix("ep")) / ROUNDS_PER_EPOCH,
                    json.loads(path.read_text()))
                   for path in (suite / arm).glob(f"ep*/{split}/checkpoint_report.json")]
        if records:
            history[arm] = sorted(records)
    if not history:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), layout="constrained")
    labels = {**METRICS, "dockq_percentile_mse": "DockQ percentile MSE"}
    legend_handles = {}
    for ax, (name, title) in zip(axes.flat, labels.items(), strict=True):
        is_loss = name == "dockq_percentile_mse"
        reference_name = "Constant 0.5" if is_loss else "Shipped iPTM"
        for arm, records in history.items():
            label, color = ARMS[arm]
            pairs = [(epoch, report["loss"][name] if is_loss else report["pooled"][name]["trained"])
                     for epoch, report in records]
            pairs = [(epoch, value) for epoch, value in pairs if value is not None]
            if pairs:
                line, = ax.plot(*zip(*pairs, strict=True), color=color, marker="o", markersize=4,
                                lw=1.8, label=label)
                legend_handles[label] = line
        references = {report["loss"]["midpoint_mse"] if is_loss else report["pooled"][name]["shipped"]
                      for records in history.values() for _, report in records}
        references.discard(None)
        if len(references) > 1:
            raise ValueError(f"Reference changed on the fixed {split} cohort for {name}")
        if references:
            legend_handles[reference_name] = ax.axhline(references.pop(), c="#64748b", ls=":" if is_loss else "--",
                                                       lw=1.4, label=reference_name)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_xlabel("Epoch (one full pose pass)")
        ticks = sorted({epoch for records in history.values() for epoch, _ in records})
        if len(ticks) <= 10:
            ax.set_xticks(ticks)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        ax.grid(axis="y", color="#e2e8f0")
        ax.spines[["top", "right"]].set_visible(False)
    display = "Validation" if split == "holdout" else "Train"
    fig.suptitle(f"{display} · uncropped poses, pooled seeds", fontweight="bold", fontsize=17)
    fig.legend(legend_handles.values(), legend_handles.keys(), loc="outside lower center",
               ncols=len(legend_handles), frameon=False)
    destination = suite / "reports" / f"{display.lower()}_checkpoint_metrics.png"
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=175, facecolor="white")
    plt.close(fig)
    temporary.replace(destination)


def publish_checkpoint_report(data, output, summarize):
    directory = Path(output).parent
    if (not re.fullmatch(r"scores_gpu\d+\.csv", Path(output).name)
            or directory.name not in ("train", "holdout")
            or not re.fullmatch(r"ep\d+", directory.parent.name)
            or directory.parents[1].name not in ARMS):
        return
    suite = directory.parents[2]
    with (suite / "checkpoint_reports.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plans = sorted(directory.glob("plan_gpu*.csv"))
        if not plans or any(not plan.with_name(plan.name.replace("plan_", "scores_", 1)).is_file()
                            for plan in plans):
            return
        report_path = directory / "checkpoint_report.json"
        if not report_path.is_file():
            rows = read_predictions(plans)
            losses = evaluate_losses(rows, data / "analysis/results459_chain_pair_iptm.csv")
            results = summarize(rows.values())
            shipped = summarize([{**row, "predicted": row["shipped"]} for row in rows.values()])
            pooled = {}
            for metric in METRICS:
                field = f"pooled.{metric}"
                pooled[metric] = dict(trained=results[field]["dockq_percentile"],
                                      shipped=shipped[field]["shipped"], complexes=results[field]["complexes"])
            temporary = report_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(dict(loss=losses, pooled=pooled), indent=2, allow_nan=False) + "\n")
            temporary.replace(report_path)
        render(suite, directory.name)
        print(f"Checkpoint loss and pooled-seed metrics published for {directory.parent.name} "
              f"{directory.name}", flush=True)
