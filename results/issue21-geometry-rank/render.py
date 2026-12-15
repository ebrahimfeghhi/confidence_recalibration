"""Render a shareable issue report from the summary and trajectory CSVs."""

import argparse
import csv
import json
from pathlib import Path
import re


LABELS = {
    "pooled_dockq": ("Pooled", "Mean top-1 DockQ"), "pooled_gt23": ("Pooled", "Top-1 DockQ > 0.23"),
    "pooled_gt49": ("Pooled", "Top-1 DockQ > 0.49"), "pooled_rho": ("Pooled", "Spearman"),
    "within_dockq": ("Within seed", "Mean top-1 DockQ"),
    "within_gt23": ("Within seed", "Top-1 DockQ > 0.23"),
    "within_gt49": ("Within seed", "Top-1 DockQ > 0.49"), "within_rho": ("Within seed", "Spearman"),
}


def number(value, digits=4, signed=False):
    return f"{float(value):{'+' if signed else ''}.{digits}f}".replace("-", "−")


def ci(bounds, scale=1, digits=4, suffix=""):
    return f"[{number(bounds[0]*scale, digits, True)}, {number(bounds[1]*scale, digits, True)}]{suffix}"


def line(cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def render(out, work):
    a = json.loads((out / "analysis.json").read_text())
    decision, fit, cache = (a[k] for k in ("decision", "fit", "cache"))
    scopes = a["validation"]
    with (out / "scorecard.csv").open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["ci95"] = json.loads(row["ci95"])
        row.update({k: float(row[k]) for k in ("anchor", "reranked", "delta")})
    keyed = {(r["cohort"], r["metric"]): r for r in rows}
    with (out / "trajectory.csv").open() as f:
        trajectory = list(csv.DictReader(f))
    val, train = keyed["val-best", "pooled_dockq"], keyed["train500-best", "pooled_dockq"]
    last = keyed.get(("val-final", "pooled_dockq"), val)
    epoch = decision["best_epoch"]
    crosses = "includes zero" if val["ci95"][0] <= 0 <= val["ci95"][1] else "excludes zero"
    final_statement = (
        "The selected checkpoint is epoch 12." if epoch == 12 else
        f"At epoch 12, top-1 DockQ was {number(last['reranked'])}, a change of {number(last['delta'], signed=True)} "
        f"with a paired 95% interval of {ci(last['ci95'])}."
    )
    text = [
        "## Bottom line",
        "",
        f"Epoch **{epoch}** had the highest pooled Val mean top-1 DockQ. Across the same 150 poses per input, "
        f"the reranker changed mean DockQ from **{number(val['anchor'])}** to **{number(val['reranked'])}** "
        f"({number(val['delta'], signed=True)}, paired 95% interval {ci(val['ci95'])}, which {crosses}). "
        f"{final_statement}",
        "",
        "## Run and coverage",
        "",
        f"Commit `{fit['commit']}`, with the frozen manifest "
        "`fa98b5c78a91b36be84d937306c526f3dcef84bb19a37b902e57e86b3d09da2e`. "
        f"One 12-epoch fit with {decision['train_inputs']:,} Train inputs across {cache['train_groups']} merged groups "
        f"and {decision['batch_size']} complete inputs per update. FP32 AdamW used betas (0.9, 0.999), "
        "epsilon 1e-8, weight decay 0.01, gradient clipping at 1, cosine LR 3e-4 to 3e-5 with no warmup, "
        "dropout 0.1 and seed 42. Input loss weights used inverse square root of group size. "
        "The correction multiplier was 1. Each input used five seeds × 30 uncropped poses. "
        "The saved scores are finite for all candidates. "
        f"Val had 364 inputs, with 363 scorable across {scopes['val-best']['groups']} merged groups. "
        "The remaining Val input had no native-contact interface with a DockQ label. "
        f"The random-500 diagnostic had 500 scorable inputs across {scopes['train500-best']['groups']} merged groups. "
        "Train and Val groups were disjoint. Official Test remained outside this run.",
        "",
        "## Scorecard",
        "",
        "Differences are reranked minus anchor. Threshold differences and their intervals are in percentage points. "
        "The 95% intervals use 10,000 paired merged-group resamples and do not adjust for checkpoint selection. "
        "Within-seed rankings use 150-pose context.",
        "",
    ]
    pretty = {"val-best": "Val best", "val-final": "Val final", "train500-best": "Random-500 Train"}
    for cohort, summary in scopes.items():
        text += [f"**{pretty[cohort]} · epoch {summary['epoch']}**", "",
                 line(("Scope", "Metric", "Matched n", "Anchor", "Reranked", "Δ", "Paired 95% CI")),
                 line(("---", "---", "---:", "---:", "---:", "---:", "---:"))]
        for key, (scope, metric) in LABELS.items():
            row = keyed[cohort, key]
            percent = "_gt" in key
            digits, scale, suffix = (2, 100, "%") if percent else (4, 1, "")
            text.append(line((scope, metric, row["n"], number(row["anchor"]*scale, digits) + suffix,
                              number(row["reranked"]*scale, digits) + suffix,
                              number(row["delta"]*scale, digits, True) + (" pp" if percent else ""),
                              ci(row["ci95"], scale, digits, " pp" if percent else ""))))
        rho = summary["undefined_correlations"]
        text += ["", f"Undefined Spearman groups, anchor / reranked. Pooled "
                     f"{rho['anchor_pooled_undefined']} / {rho['reranked_pooled_undefined']}. "
                     f"Within seed {rho['anchor_undefined']} / {rho['reranked_undefined']}."]
        if rho["mismatched_seed_groups"]:
            text.append(f"The common-valid-seed check used {rho['common_valid_seed_groups']:,} seed groups "
                        f"and {rho['matched_inputs']} matched inputs. Its change was "
                        f"{number(rho['delta'], signed=True)} {ci(rho['ci95'])}.")
        text.append("")
    text += ["**Baselines and headroom**", "",
             line(("Cohort", "Scope", "Random", "Anchor", "Reranked", "Oracle", "Oracle − anchor", "Gap recovered")),
             line(("---", "---", "---:", "---:", "---:", "---:", "---:", "---:"))]
    for cohort, summary in scopes.items():
        for b in summary["baselines"]:
            text.append(line((pretty[cohort], b["scope"], *(number(b[k]) for k in
                              ("random", "anchor", "reranked", "oracle", "headroom")),
                              "—" if b["percent_headroom"] is None else number(b["percent_headroom"], 2) + "%")))
    text += ["", f"At epoch {epoch}, random-500 Train gained {number(train['delta'], signed=True)} "
             f"and Val gained {number(val['delta'], signed=True)} over their respective anchors. "
             f"The Train-minus-Val gain was {number(a['train_minus_val_gain'], signed=True)}.", "",
             "**Pooled Val winner changes**", "",
             line(("Checkpoint", "Changed / scored", "Unchanged", "Better", "Worse", "Changed, equal DockQ")),
             line(("---", "---:", "---:", "---:", "---:", "---:"))]
    for cohort, stats in scopes.items():
        if cohort.startswith("val"):
            w = stats["winner"]
            text.append(line((stats["epoch"], f"{w['changed']} / {stats['scored']}", w["unchanged"],
                              w["improved"], w["worsened"], w["changed_equal"])))
    text += ["", line(("Val epoch", "Switch type", "Count", "Mean Δ among switches", "Contribution to overall Δ")),
             line(("---", "---", "---:", "---:", "---:"))]
    for cohort, stats in scopes.items():
        if not cohort.startswith("val"):
            continue
        for key, description in (("same_seed", "Same seed"), ("different_seed", "Different seed")):
            change = stats["winner"][key]
            text.append(line((stats["epoch"], description, change["count"],
                         "—" if change["mean_delta"] is None else number(change["mean_delta"], signed=True),
                         number(change["contribution"], signed=True))))
    text += ["", "## Learning curves", "",
             "The Train curves use the existing optimization forwards with dropout active and weights changing within "
             "each epoch. Val uses fixed weights and dropout off. The selected epoch and epoch 12 are marked.", "",
             "[DockQ and Spearman trajectories](training-and-validation.png) · "
             "[Centered losses](centered-loss.png) · [Paired Val DockQ changes](paired-val-dockq-changes.png) · "
             "[Epoch table](trajectory.csv)", "",
             "## Interpretation", ""]
    sens = scopes["val-best"]["cluster_sensitivity"]
    text.append(f"At the selected checkpoint, the equal-cluster top-1 estimate was "
                f"{number(sens['equal_cluster'], signed=True)}. Leaving out one group at a time gave "
                f"{number(sens['leave_one_min'], signed=True)} to {number(sens['leave_one_max'], signed=True)}. "
                "This is an exploratory check of sensitivity to cluster weighting.")
    winner = scopes["val-best"]["winner"]
    text += ["", f"Same-seed changes contributed {number(winner['same_seed']['contribution'], signed=True)} "
                f"and cross-seed changes contributed {number(winner['different_seed']['contribution'], signed=True)}. "
                "Cross-seed switches include changes in both seed and pose and cannot isolate better seed selection."]
    gt23, gt49 = (keyed["val-best", key]["delta"] for key in ("pooled_gt23", "pooled_gt49"))
    final_acceptance = keyed.get(("val-final", "pooled_gt49"), keyed["val-best", "pooled_gt49"])
    text += ["", f"At the selected checkpoint the pooled acceptance changes were {number(100*gt23, 2, True)} pp "
             f"at 0.23 and {number(100*gt49, 2, True)} pp at 0.49. "
             f"At epoch 12, the pooled 0.49 change was {number(100*final_acceptance['delta'], 2, True)} pp "
             f"{ci(final_acceptance['ci95'], 100, 2, ' pp')}.",
             "", f"At epoch {epoch}, Val centered MSE was {number(trajectory[epoch-1]['val_centered_mse'], 5)} "
             f"versus {number(trajectory[0]['val_anchor_centered_mse'], 5)} for the calibrated anchor, "
             "alongside the decrease in pooled top-1. "
             f"By epoch 12, Val centered MSE was {number(trajectory[-1]['val_centered_mse'], 5)}.",
             "", "Matched full ABAG-Rank remains pending. The earlier local results used the older split, "
             "and a complete matching PAE and ESM export is still needed.", ""]
    if val["delta"] <= 0 and keyed["val-best", "pooled_rho"]["delta"] > 0:
        text.append("Pooled Spearman improved, and pooled top-1 DockQ did not improve.")
    if val["delta"] > 0 and last["delta"] > 0:
        text.append("The next comparison I would prioritize is the matched recurrence ablation to measure how much of the gain needs support from other poses.")
    else:
        text.append("I would first inspect the changed picks with the largest DockQ losses to see where the correction overrides a good native choice.")
    text += ["", "## Cost and reproducibility", ""]
    cache_log = (work / "cache-service.log").read_text()
    values = re.findall(r"2499 cached or reused ([\d.]+) seconds", cache_log)
    extraction = f"{float(values[-1])/60:.1f} min ({2492/float(values[-1]):.2f} newly extracted inputs/s)" if values else "unavailable"
    peak_cpu = fit.get("peak_cpu_bytes")
    cpu_text = "unavailable" if peak_cpu is None else f"{peak_cpu/2**30:.1f} GiB"
    telemetry = []
    with (work / "gpu-telemetry.csv").open() as stream:
        for row in csv.reader(stream):
            try:
                telemetry.append(int(row[1]))
            except (ValueError, IndexError):
                pass
    gpu_peak = f"{max(telemetry)/1024:.1f} GiB device-wide, including the existing holder" if telemetry else "unavailable"
    text.append(f"Alderaan GPU {fit['gpu']} (RTX PRO 6000 Blackwell), Python 3.12.3, "
                "PyTorch 2.7.1+cu128, SciPy 1.17.1, NumPy 2.4.1 and Gemmi 0.6.7. "
                f"The model has {cache['params']:,} parameters and fitted anchor slope {decision['slope']:.8f}. "
                f"Cache extraction took {extraction} and produced {cache['cache_bytes']/2**30:.2f} GiB. "
                f"Fit plus evaluation took {fit['wall_seconds']/60:.1f} min. Median epoch optimization and Val times "
                f"were {a['median_fit_seconds']:.1f} s and {a['median_val_seconds']:.1f} s, and the final "
                f"random-500 pass took {decision['train500_seconds']:.1f} s. Peak host memory was {cpu_text}, "
                f"and peak GPU memory was {gpu_peak}.")
    text += ["", "The readiness audit needed a NumPy integer serialization fix. The feature cache and training "
             "revision were unchanged. GPU 7 resumed folding after the run.", "",
             f"The checkpoint folders, raw saved scores, per-input data and logs remain on Alderaan at "
             f"`{fit['output']}` and its parent.", "",
             "[Matched scorecard CSV](scorecard.csv) · [Reproducible postprocessing](report.py)", ""]
    (out / "REPORT.md").write_text("\n".join(text))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    render(args.output, args.work)
