"""Score the exact source poses on their own and the alternative Figure 3 blueprints."""

import argparse
from collections import defaultdict
import csv
import math
import os
import re
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recompute_results459_iptm import EXTRAS, FOLD, VERIFIED_SCORES, csv_rows, model_chain_axis, model_pair


def case_scores(case_path, verified_path):
    cases = list(csv_rows(case_path))
    wanted = {}
    for c in cases:
        pdb, interface, src, target = (c[k] for k in ("example", "group_pair", "S", "T"))
        if c["split"] != "train" or src == target:
            raise ValueError(f"Expected a training case with two distinct blueprints for {pdb}")
        for role in ("H", "W"):
            k = pdb, interface, src, int(c[role])
            if k in wanted:
                raise ValueError(f"Duplicate case pose {k}")
            wanted[k] = role, target, float(c[f"quality_{role}"])
    result = []
    for row in csv_rows(verified_path):
        k = row["structure"], row["interface"], row["seed"], int(row["pose"])
        if k not in wanted:
            continue
        role, target, quality = wanted.pop(k)
        pair = model_pair(row["dockq_chains"])
        score = float(row["iptm"])
        if (len(pair) != 2 or pair != model_pair(row["iptm_chains"])
                or not math.isclose(quality, float(row["dockq"]), abs_tol=5.01e-5)
                or not 0 <= score <= 1):
            raise ValueError(f"Case quality or model chain pair disagrees with the verified table: {k}")
        result.append((k[0], k[1], k[2], target, k[3], role, pair, float(row["dockq"]), score))
    if wanted or len(result) != 2 * len(cases):
        raise ValueError(f"Figure 3 cases miss {len(wanted)} exact pose labels")
    return sorted(result)


def archive(path):
    # The archived matrix rows use reference chain names. This legacy lookup is used only
    # for the archive comparison; fresh Figure 3 scoring uses the verified per-pose mapping.
    roles = defaultdict(dict)
    for row in csv_rows(FOLD / "chain_roles_all.csv"):
        roles[row["pdb"]][row["ref_chain"]] = row["model_chain"]
    cells = {}
    for row in csv_rows(path):
        if row["diagonal"] != "0":
            continue
        match = re.fullmatch(r"([0-9a-zA-Z]+)_([A-Za-z])([A-Za-z])", row["group_pair"].strip())
        if match is None:
            continue
        pdb, first, second = match.groups()
        if first not in roles[pdb] or second not in roles[pdb]:
            continue
        pair = tuple(sorted((roles[pdb][first], roles[pdb][second])))
        key = pdb, row["pose_blueprint"], row["trunk_blueprint"], int(row["pose"]), pair
        val = float(row["iptm"])
        if not 0 <= val <= 1:
            raise ValueError(f"Invalid archived Figure 3 score for {key}")
        if key in cells and abs(cells[key] - val) > 1e-6:
            raise ValueError(f"Disagreeing archived Figure 3 scores for {key}")
        cells[key] = val
    return cells


FEATURES = ("asym_id", "atom_to_token_idx", "atom_to_tokatom_idx", "has_frame")


def source_pose_bank(pdb, seed, poses):
    import numpy as np
    import torch
    import phase_j_build_cache as BC

    trunk_path = FOLD / "trunks" / pdb / f"free_{seed}.npz"
    label_path = FOLD / "labels30_all857" / pdb / f"free_{seed}.npz"
    with np.load(trunk_path) as trunk, np.load(label_path) as label:
        coordinates = trunk["ci_coordinate"]
        unit, ids = BC.resolve_seed_dir(str(FOLD), pdb, int(seed), coordinates, .01, .5)
        files = BC.sample_cifs(unit, pdb)
        features = {k: torch.from_numpy(trunk[f"ci_feat_{k}"]) for k in FEATURES}
        names = model_chain_axis(features, files[0])
        samples = list(map(int, label["sample_index"]))
        if len(set(samples)) != len(samples) or list(ids) != samples[:len(ids)]:
            raise ValueError(f"Cannot verify the original pose IDs for {pdb}/{seed}")
        extras = None
        if any(pose not in ids for pose in poses):
            extras = BC.label_ordered_extra_poses(
                pdb, int(seed), label, len(ids), EXTRAS, roots=(str(FOLD),), trunk_z=trunk)
        rows = {pose: i for i, pose in enumerate(samples)}
        xyz = {pose: coordinates[rows[pose]] if rows[pose] < len(ids)
               else extras[rows[pose] - len(ids)] for pose in poses}
    return features, names, xyz, list(ids)


def can_reuse(key, saved, src_indices, paper_path):
    import numpy as np

    pdb, src, target, pose, pair = key
    if key not in saved:
        return False
    if any((FOLD / "trunks" / pdb / f"free_{seed}.npz").stat().st_mtime
           > paper_path.stat().st_mtime for seed in (src, target)):
        return False
    if pose >= 100:
        return True
    original_labels = FOLD / "labels" / pdb / f"free_{src}.npz"
    old_order = list(range(len(src_indices)))
    if original_labels.is_file():
        with np.load(original_labels) as archive_labels:
            old_order = list(archive_labels["sample_index"][:len(src_indices)])
    return pose in old_order and old_order.index(pose) == src_indices.index(pose)


def predict(model, config, pdb, seed, poses, source_features, source_axis, coordinates):
    import numpy as np
    import torch
    import phase_j_build_cache as BC
    import phase_j_rescore_cache as RC

    path = FOLD / "trunks" / pdb / f"free_{seed}.npz"
    features, inputs, trunk, pair, original, cycles = RC.load_unit(str(path), "cuda:0", memmap=True)
    unit, _ = BC.resolve_seed_dir(str(FOLD), pdb, int(seed), original.cpu().numpy(), .01, .5)
    target_axis = model_chain_axis(features, BC.sample_cifs(unit, pdb)[0])
    if target_axis != source_axis:
        raise ValueError(f"Source pose and target trunk have different chain axes for {pdb}/{seed}")
    for k in FEATURES:
        if not torch.equal(features[k].cpu(), source_features[k]):
            raise ValueError(f"Source pose and target trunk disagree on {k} for {pdb}/{seed}")
    xyz = torch.as_tensor(np.stack([coordinates[p] for p in poses]),
                          device="cuda:0")
    scores = RC.pair_iptm_only(model, config, features, inputs, trunk, pair, xyz, cycles)
    if len(scores) != len(poses):
        raise ValueError(f"Incomplete Figure 3 confidence forward for {pdb}/{seed}")
    return {pose: row["chain_pair_iptm"].float().cpu().numpy()
            for pose, row in zip(poses, scores)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--cases", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--verified-scores", type=Path, default=VERIFIED_SCORES)
    ap.add_argument("--archived-scores", type=Path,
                    help="saved cross-blueprint scores to check for exact reuse")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--check", action="store_true", help="verify pose provenance and report reuse on CPU")
    args = ap.parse_args()
    data = args.data_root.resolve(strict=True)
    case_path = args.cases.resolve(strict=True)
    output = args.output.resolve()
    verified_path = args.verified_scores.resolve(strict=True)
    archive_path = (args.archived_scores.resolve() if args.archived_scores else
                    data / "docs/cross_blueprint_case_scores.csv")
    os.chdir(data)
    verified = case_scores(case_path, verified_path)
    old = archive(archive_path) if archive_path.is_file() else {}
    by_case = defaultdict(list)
    banks, reuse = {}, {}
    for row in verified:
        by_case[row[:4]].append(row)
    for group, rows in by_case.items():
        pdb, _, src, _ = group
        if {row[5] for row in rows} != {"H", "W"}:
            raise ValueError(f"Incomplete sibling comparison for {group}")
        bank = source_pose_bank(pdb, src, sorted({row[4] for row in rows}))
        banks[group] = bank
        for row in rows:
            key = row[0], row[2], row[3], row[4], row[6]
            if can_reuse(key, old, bank[-1], archive_path):
                reuse[key] = old[key]
    missing = len(verified) - len(reuse)
    print(f"{len(by_case)} cases, {len(reuse)} matching archived cells, {missing} new cells",
          flush=True)
    if args.check:
        return
    if args.gpu is None or output.exists():
        ap.error("choose --gpu and a new --output path")
    guard = HERE.parent / "runtime/run_logging/cards_busy.py"
    if subprocess.check_output([sys.executable, "-BI", guard, str(args.gpu), "--holder-file",
                                data / "training/runs/gpu_holder_pids"], text=True).strip() != "0":
        raise SystemExit(f"GPU {args.gpu} is occupied")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import phase_j_rescore_cache as RC

    torch.set_num_threads(1)
    model, configs = RC.build_model("/home/ebrahim/checkpoint", "protenix-v2", "cuda:0")
    ordered_keys = sorted(reuse)
    controls = ordered_keys[::max(1, len(ordered_keys) // 8)][:8]
    groups = {key: group for group, rows in by_case.items() for row in rows
              for key in [(row[0], row[2], row[3], row[4], row[6])]}
    control_errors = []
    for key in controls:
        pdb, _, target, pose, pair = key
        features, axis, coordinates, _ = banks[groups[key]]
        matrix = predict(model, configs, pdb, target, [pose], features, axis, coordinates)[pose]
        a, b = map(axis.index, pair)
        control_errors.append(abs(float(matrix[a, b]) - reuse[key]))
    if control_errors:
        max_error = max(control_errors)
        print(f"{len(control_errors)} archived forward controls, max error {max_error:.6g}",
              flush=True)
        if not all(error <= 2e-4 for error in control_errors):
            print("Archived controls disagreed. Recomputing all cross-blueprint cells.", flush=True)
            reuse.clear()

    fields = ("example", "group_pair", "role", "trunk_blueprint", "pose_blueprint",
              "pose", "diagonal", "iptm", "quality", "model_chains", "source")
    with output.open("x", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for group, rows in by_case.items():
            pdb, interface, src, target = group
            features, axis, coordinates, _ = banks[group]
            keys = [(pdb, src, target, row[4], row[6]) for row in rows]
            poses = sorted({key[3] for key in keys if key not in reuse})
            forwarded = (predict(model, configs, pdb, target, poses, features, axis, coordinates)
                         if poses else {})
            for (_, _, _, _, pose, role, pair, quality, own), key in zip(rows, keys):
                if key in reuse:
                    cross, source = reuse[key], "archived_exact_cell"
                else:
                    a, b = map(axis.index, pair)
                    cross, source = float(forwarded[pose][a, b]), "new_forward"
                if not 0 <= cross <= 1:
                    raise ValueError(f"Invalid cross-blueprint score for {key}")
                for trunk, score, provenance in ((src, own, "verified_native_score"),
                                                (target, cross, source)):
                    writer.writerow(dict(example=pdb, group_pair=interface, role=role,
                                         trunk_blueprint=trunk, pose_blueprint=src, pose=pose,
                                         diagonal=int(trunk == src), iptm=score, quality=quality,
                                         model_chains="+".join(pair), source=provenance))
    print(f"{len(verified)} diagonal and {len(verified)} cross-blueprint scores: {output}")


if __name__ == "__main__":
    main()
