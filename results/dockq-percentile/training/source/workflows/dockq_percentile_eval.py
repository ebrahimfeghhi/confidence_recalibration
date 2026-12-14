"""Uncropped pose selection from DockQ percentile checkpoints and verified shipped iPTM."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diagnose import expected_labels, key, spearman
from recompute_results459_iptm import EXTRAS, csv_rows, model_chain_axis

METRICS = ("spearman", "selected_dockq", "acceptable_023", "acceptable_049", "first_acceptable")


def merge_rows(plan_dir, scores):
    cohort = json.loads((plan_dir / "cohort.json").read_text())
    _, labels, _ = expected_labels(plan_dir / "plan.csv", scores,
                                   cohort["blueprints"], cohort["structures"])
    rows = []
    for row in csv_rows(scores):
        k = key(row)
        if k not in labels:
            continue
        pair, dockq = labels[k]
        shipped = float(row["iptm"])
        if not 0 <= shipped <= 1:
            raise ValueError(f"Invalid shipped iPTM for {k}")
        rows.append(dict(structure=k[0], seed=k[1], pose=k[2], interface=k[3], a=pair[0], b=pair[1],
                         dockq=dockq, shipped=shipped))
    if len(rows) != len(labels):
        raise ValueError("Could not join every evaluation row to an exact-pair shipped score")
    return rows


def write_table(path, rows):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def score_poses(model, configs, feat, s_in, s_tr, z, xyz, targets, chain_tokens, chunk_size):
    import torch
    from dockq_percentile_readout import DockQPercentileBatch

    batch = DockQPercentileBatch(targets, chain_tokens)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model.run_confidence_head(
            input_feature_dict={**feat, "dockq_percentile_batch": batch},
            s_inputs=s_in, s_trunk=s_tr, z_trunk=z, pair_mask=None, x_pred_coords=xyz,
            triangle_multiplicative=configs.triangle_multiplicative,
            triangle_attention=configs.triangle_attention, inplace_safe=False,
            use_embedding=True, chunk_size=chunk_size,
        )
    expected = [len(t) for t in targets]
    if batch.visible_by_pose != expected:
        raise ValueError(f"DockQ readout coverage {batch.visible_by_pose} differs from {expected}")
    return torch.stack(batch.predicted).float().cpu().tolist()


def score_shard(data, checkpoint, rows, output):
    import numpy as np
    import torch
    import phase_j_build_cache as BC
    import phase_j_rescore_cache as RC
    from dead_ops import skip_dead_ops_for_eval
    from dockq_percentile_readout import DockQPercentileReadout
    from dockq_percentile_targets import InterfaceTarget
    from label_index import sample_index_array
    from lean_readouts import drop_single_pathway, install

    model, configs = RC.build_model("/home/ebrahim/checkpoint", "protenix-v2", "cuda:0")
    head = model.confidence_head
    head.dockq_percentile_readout = DockQPercentileReadout(head.c_z).to("cuda:0")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    parameters = {n: p for n, p in model.named_parameters() if n.startswith("confidence_head.")}
    if state.keys() != parameters.keys():
        raise ValueError("Checkpoint does not match the DockQ percentile head")
    with torch.no_grad():
        for name, value in state.items():
            parameters[name].copy_(value)
    install(model, pae_only=True)
    drop_single_pathway(model)
    head.eval().requires_grad_(False)
    skip_dead_ops_for_eval(model, configs)
    by_unit = defaultdict(list)
    for row in rows:
        by_unit[row["structure"], int(row["seed"])].append(row)
    fold = data / "training/fold"
    result = []
    for i, ((pdb, seed), unit_rows) in enumerate(by_unit.items(), 1):
        trunk_path = fold / "trunks" / pdb / f"free_{seed}.npz"
        label_path = fold / "labels30_all857" / pdb / f"free_{seed}.npz"
        feat, s_in, s_tr, z, original, _ = RC.load_unit(str(trunk_path), "cuda:0", memmap=True)
        unit, original_ids = BC.resolve_seed_dir(
            str(fold), pdb, seed, original.cpu().numpy(), .01, .5)
        chains = model_chain_axis(feat, BC.sample_cifs(unit, pdb)[0])
        asym_id = feat["asym_id"].reshape(-1)
        raw_ids = sorted(set(asym_id.tolist()))
        chain_to_id = dict(zip(chains, raw_ids, strict=True))
        chain_tokens = {chain: torch.nonzero(asym_id == chain, as_tuple=True)[0] for chain in raw_ids}
        with np.load(label_path) as labels, np.load(trunk_path) as trunk:
            sample_ids = sample_index_array(labels)
            if len(set(sample_ids)) != len(sample_ids) or original_ids.tolist() != sample_ids[:len(original_ids)]:
                raise ValueError(f"Pose identity mismatch for {pdb}/{seed}")
            extra = BC.label_ordered_extra_poses(pdb, seed, labels, len(original_ids), EXTRAS,
                                                 roots=(str(fold),), trunk_z=trunk)
        pose_tensor = torch.cat((original, torch.as_tensor(extra, dtype=original.dtype, device=original.device)))
        row_by_pose = {pose: row for row, pose in enumerate(sample_ids)}
        by_pose = defaultdict(list)
        for row in unit_rows:
            by_pose[int(row["pose"])].append(row)
        poses = sorted(by_pose)
        for start in range(0, len(poses), 4):
            selected = poses[start:start + 4]
            targets = [tuple(InterfaceTarget(row["interface"], (chain_to_id[row["a"]], chain_to_id[row["b"]]), 0.)
                             for row in by_pose[pose]) for pose in selected]
            indices = [row_by_pose[pose] for pose in selected]
            for chunk_size in (128, 64, 32, 16):
                try:
                    values = score_poses(model, configs, feat, s_in, s_tr, z, pose_tensor[indices],
                                         targets, chain_tokens, chunk_size)
                    break
                except torch.cuda.OutOfMemoryError:
                    if chunk_size == 16:
                        raise
                    torch.cuda.empty_cache()
            aligned = (r for pose in selected for r in by_pose[pose])
            result.extend({**row, "predicted": val} for row, val in zip(aligned, values, strict=True))
        if i % 10 == 0 or i == len(by_unit):
            print(f"{i}/{len(by_unit)} blueprints", flush=True)
        del feat, s_in, s_tr, z, original, pose_tensor
    write_table(output, result)


def group_metrics(candidates, field):
    ordered = sorted(candidates, key=lambda row: (-float(row[field]), int(row["seed"]), int(row["pose"])))
    best = float(ordered[0]["dockq"])
    return dict(spearman=spearman([float(row[field]) for row in candidates],
                                  [float(row["dockq"]) for row in candidates]),
                selected_dockq=best, acceptable_023=float(best > .23), acceptable_049=float(best > .49),
                first_acceptable=next((i for i, row in enumerate(ordered, 1)
                                       if float(row["dockq"]) > .23), math.nan))


def summarize(rows):
    import statistics

    comparison = {}
    for name, fields in (("within_seed", ("structure", "seed", "interface")),
                         ("pooled", ("structure", "interface"))):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[field] for field in fields)].append(row)
        by_complex = defaultdict(list)
        for group, candidates in groups.items():
            baseline = group_metrics(candidates, "shipped")
            model = group_metrics(candidates, "predicted")
            for metric in METRICS:
                if math.isfinite(baseline[metric]) and math.isfinite(model[metric]):
                    by_complex[group[0], metric].append((baseline[metric], model[metric]))
        for metric in METRICS:
            paired = [(statistics.mean(v[0] for v in values), statistics.mean(v[1] for v in values))
                      for (_, m), values in by_complex.items() if m == metric]
            comparison[f"{name}.{metric}"] = dict(
                shipped=statistics.mean(v[0] for v in paired) if paired else None,
                dockq_percentile=statistics.mean(v[1] for v in paired) if paired else None,
                complexes=len(paired))
    return comparison


def plot_history(records, path, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Spearman", "Selected DockQ", "Acceptable > 0.23", "Acceptable > 0.49",
              "First acceptable rank")
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6))
    for grid, section in zip(axes, ("within_seed", "pooled"), strict=True):
        for ax, metric, title in zip(grid, METRICS, labels, strict=True):
            key = f"{section}.{metric}"
            baseline = [(ep, values[key]["shipped"]) for ep, values in records
                        if values[key]["shipped"] is not None]
            if baseline:
                if len({value for _, value in baseline}) == 1:
                    ax.axhline(baseline[0][1], color="#64748b", linestyle="--", label="Shipped iPTM")
                else:
                    ax.plot(*zip(*baseline, strict=True), color="#64748b", linestyle="--",
                            label="Shipped iPTM")
            xs = [ep for ep, values in records if values[key]["dockq_percentile"] is not None]
            ys = [values[key]["dockq_percentile"] for _, values in records if values[key]["dockq_percentile"] is not None]
            ax.plot(xs, ys, color="#067774", marker="o", label="DockQ percentile")
            ax.set_title(title)
            ax.set_xticks([ep for ep, _ in records])
            ax.set_xlabel("Epoch")
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("Within seed")
    axes[1, 0].set_ylabel("Pooled seeds")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle(f"DockQ percentile head · {split} pose selection")
    fig.tight_layout()
    for extension in (".png", ".pdf"):
        fig.savefig(path.with_suffix(extension), dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score_shard(args.data_root, args.checkpoint, list(csv_rows(args.rows)), args.out)
    try:
        from dockq_checkpoint_reports import publish_checkpoint_report

        publish_checkpoint_report(args.data_root, args.out, summarize)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Could not publish checkpoint report: {exc}", flush=True)


if __name__ == "__main__":
    main()
