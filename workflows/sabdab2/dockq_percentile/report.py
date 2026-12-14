"""Compare the trained percentile score and cached shipped iPTM on identical poses."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_metrics import INTERFACE, selection_metrics


def summarize(path, counts):
    scores = pd.read_csv(path, keep_default_na=False)
    within = ["input_id", *INTERFACE, "seed"]
    unique_pose = [*within, "sample_id"]
    score_columns = ["dockq", "dockq_percentile", "predicted_percentile", "shipped_iptm"]
    if (len(scores) != counts["scored_interface_poses"] or scores.duplicated(unique_pose).any()
            or not scores["sample_id"].between(0, 29).all()
            or not scores.groupby(within).size().eq(30).all()
            or not scores.groupby(within[:-1]).size().eq(150).all()
            or not np.isfinite(scores[score_columns]).all().all()):
        raise ValueError(f"Incomplete or invalid scored candidate pools in {path}")

    result = {**counts, "scored_inputs": int(scores["input_id"].nunique())}
    for label, column in (("shipped", "shipped_iptm"), ("fine_tuned", "predicted_percentile")):
        result[label] = {"pooled": selection_metrics(scores, column)}
        ordered = scores.sort_values([*within, column, "sample_id"],
                                     ascending=[True]*len(within) + [False, True])
        ranks = ordered.groupby(within, sort=False).cumcount() + 1
        top = ordered.loc[ranks.eq(1)].set_index(within)["dockq"]
        acceptable = ordered.loc[ordered["dockq"].gt(.23), within].copy()
        acceptable["rank"] = ranks.loc[acceptable.index]
        first = acceptable.drop_duplicates(within).set_index(within)["rank"]
        rankings = scores.groupby(within)[["dockq", column]].rank(method="average")
        by = [scores[key] for key in within]
        centered = rankings - rankings.groupby(by).transform("mean")
        numerator = (centered["dockq"] * centered[column]).groupby(by).sum()
        denominator = np.sqrt(centered["dockq"].pow(2).groupby(by).sum()
                              * centered[column].pow(2).groupby(by).sum())
        metrics = pd.DataFrame({
            "selected_mean_dockq": top,
            "fraction_above_dockq_0.23": top.gt(.23),
            "fraction_above_dockq_0.49": top.gt(.49),
            "average_first_acceptable_rank": first,
            "within_seed_spearman": numerator.div(denominator),
        })
        result[label]["within_seed"] = (metrics.groupby(level=within[:-1]).mean()
                                         .groupby(level=["input_id", "instance"]).mean()
                                         .groupby(level="input_id").mean().mean().to_dict())
    for name, error in (
        ("uncropped_percentile_mse", (scores.predicted_percentile - scores.dockq_percentile).pow(2)),
        ("midpoint_percentile_mse", (scores.dockq_percentile - .5).pow(2)),
    ):
        result[name] = float(scores.assign(error=error).groupby(within)["error"].mean()
                             .groupby(level=within[:-1]).mean().groupby(level=["input_id", "instance"]).mean()
                             .groupby(level="input_id").mean().mean())
    output = Path(path).with_suffix(".json")
    partial = output.with_suffix(".json.part")
    partial.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    partial.replace(output)
    return result


def write_summary(output):
    train = json.loads((output / "training.json").read_text())
    sections = (("Train (random 500)", "train_random500_epoch01.json"), ("Val", "val_epoch01.json"))
    results = [(cohort, json.loads((output / source).read_text())) for cohort, source in sections]
    lines = [
        "# SAbDab2 full-head DockQ percentile, epoch 1",
        "",
        "Initialized from shipped Protenix and fitted for one full pass over the five Train seeds. "
        f"The run uses a 768-token crop ({train.get('crop_mode', 'reference')}) and the rotating-reference "
        "schedule, zero-initialized "
        "attention pooling, raw-output percentile MSE, and AdamW. "
        f"Learning rates are {train['head_lr']:.1g} for pretrained weights and {train['readout_lr']:.1g} "
        f"for the new readout, with {train['warmup_updates']} linear warmup updates.",
        "",
        f"Cropped training MSE was {train['cropped_training_mse']:.6f} across "
        f"{train['scored_targets']:,} of {train['available_targets']:,} interface targets. "
        f"The unchanged crop omitted every scored pair for {train['poses_without_visible_targets']:,} of "
        f"{train['poses']:,} scheduled poses.",
        "",
        "Each scored reference interface has 150 uncropped poses (five seeds × 30 poses). "
        "Within-seed ranking uses 30 candidates at a time and averages metrics across seeds. "
        "Pooled ranking uses all 150 candidates. Both scorers use the same OST-assigned chain pair "
        "on each pose. Interface metrics are averaged within reference, then over references of the "
        "same model input, with equal weight per input. First acceptable rank starts at 1 and averages "
        "groups with at least one pose above DockQ 0.23.",
        "",
        "| Cohort | Ranking | Scorer | Mean top-1 DockQ | Top-1 > 0.23 | Top-1 > 0.49 | Spearman | First acceptable rank ↓ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cohort, result in results:
        for scope, name, spearman in (("within_seed", "Within seed", "within_seed_spearman"),
                                      ("pooled", "Pooled", "spearman_across_seeds")):
            for scorer, title in (("shipped", "Shipped iPTM"), ("fine_tuned", "DockQ percentile")):
                scores = result[scorer][scope]
                lines.append(f"| {cohort} | {name} | {title} | {scores['selected_mean_dockq']:.4f} | "
                             f"{scores['fraction_above_dockq_0.23']:.2%} | {scores['fraction_above_dockq_0.49']:.2%} | "
                             f"{scores[spearman]:.4f} | {scores['average_first_acceptable_rank']:.2f} |")
    lines.extend(("", "| Cohort | Scored inputs | Percentile MSE | Constant 0.5 MSE |",
                  "| --- | ---: | ---: | ---: |"))
    for cohort, result in results:
        lines.append(f"| {cohort} | {result['scored_inputs']:,}/{result['distinct_inputs']:,} | "
                     f"{result['uncropped_percentile_mse']:.6f} | {result['midpoint_percentile_mse']:.6f} |")
    path = output / "summary.md"
    partial = path.with_suffix(".part")
    partial.write_text("\n".join(lines) + "\n")
    partial.replace(path)
