"""Build tie-aware 150-pose DockQ percentiles from frozen per-seed score files."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from paths import MANIFEST, TARGETS

SEEDS = tuple(range(500000, 500005))
POSES = 30
POSE_KEYS = {(seed, pose) for seed in SEEDS for pose in range(POSES)}
INTERFACE = ("instance", "ref_chain1", "ref_chain2")


def read_input(cache, input_id, groups):
    rows = defaultdict(dict)
    if tuple(sorted(group["seed"] for group in groups)) != SEEDS:
        raise ValueError(f"{input_id} does not have the five expected seeds")
    instances = set(groups[0]["instances"])
    for group in groups:
        if set(group["instances"]) != instances:
            raise ValueError(f"{input_id} has inconsistent references across seeds")
        seed = group["seed"]
        path = cache / f"{input_id}-s{seed}/interface_scores.csv"
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != group["score_sha256"]:
            raise ValueError(f"{path} differs from the frozen manifest")
        model_pairs = defaultdict(set)
        seen_instances = set()
        for row in csv.DictReader(io.StringIO(content.decode())):
            if row["instance"] not in instances:
                continue
            pose = int(row["sample_id"])
            if row["input_id"] != input_id or int(row["seed"]) != seed or not 0 <= pose < POSES:
                raise ValueError(f"{path} has an invalid pose key")
            key = tuple(row[field] for field in INTERFACE)
            seen_instances.add(row["instance"])
            if (seed, pose) in rows[key]:
                raise ValueError(f"Repeated pose/interface key in {path}: {key}, {pose}")
            if row["status"] == "no_native_contact":
                if row["dockq"]:
                    raise ValueError(f"Unexpected DockQ for a no-contact interface in {path}")
                rows[key][seed, pose] = None
                continue
            if row["status"] != "scored" or not 0 <= float(row["dockq"]) <= 1:
                raise ValueError(f"Unverified DockQ in {path}: {key}, {pose}")
            pair = tuple(sorted((row["model_chain1"], row["model_chain2"])))
            interfaces = model_pairs[row["instance"], pose]
            if not pair[0] or pair[0] == pair[1] or pair in interfaces:
                raise ValueError(f"Invalid one-to-one model pair at {path}: {key}, {pose}, {pair}")
            interfaces.add(pair)
            rows[key][seed, pose] = float(row["dockq"])
        if seen_instances != instances:
            raise ValueError(f"Missing reference rows in {path}")
    keys, targets = [], []
    excluded = 0
    for key, values in sorted(rows.items()):
        if values.keys() != POSE_KEYS:
            raise ValueError(f"Incomplete pose pool for {input_id}/{key}: {len(values)}/150")
        quality = [values[seed, pose] for seed in SEEDS for pose in range(POSES)]
        if all(value is None for value in quality):
            excluded += 1
            continue
        if any(value is None for value in quality):
            raise ValueError(f"Inconsistent contact status for {input_id}/{key}")
        keys.append(key)
        targets.append((rankdata(quality, method="average") - 1) / (len(quality) - 1))
    return keys, targets, excluded


def main():
    metadata = MANIFEST.read_bytes()
    manifest = json.loads(metadata)
    groups_by_input = defaultdict(list)
    for group in manifest["groups"]:
        if group["split"] not in {"train", "val"}:
            raise ValueError("This run only supports Train and Val input rows")
        groups_by_input[group["input_id"]].append(group)
    cache = Path(manifest["release"]) / "fold_preflight/train_generation/cache"
    TARGETS.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    for index, (input_id, groups) in enumerate(sorted(groups_by_input.items()), 1):
        keys, targets, excluded = read_input(cache, input_id, groups)
        np.savez(TARGETS / f"{input_id}.npz", keys=np.asarray(keys).reshape(-1, 3),
                 values=np.asarray(targets, dtype=np.float32).reshape(-1, len(SEEDS), POSES))
        summary = counts[groups[0]["split"]]
        if any(group["split"] != groups[0]["split"] for group in groups):
            raise ValueError(f"The splits share input {input_id}")
        summary.update(inputs=1, scored_interfaces=len(keys), no_contact_interfaces=excluded)
        if index % 500 == 0:
            print(f"Verified {index:,}/{len(groups_by_input):,} inputs", flush=True)
    report = {"manifest_sha256": hashlib.sha256(metadata).hexdigest(),
              "poses_per_interface": len(POSE_KEYS), "counts": counts}
    partial = TARGETS / ".coverage.json"
    partial.write_text(json.dumps(report, indent=2) + "\n")
    partial.replace(TARGETS / "coverage.json")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
