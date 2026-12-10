"""Draft a validation fold from the published SAbDab2 antibody–antigen groups."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import random


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def group_examples(train):
    roots = {row["ab_ag_cluster"]: row["ab_ag_cluster"] for row in train}

    def root(cluster):
        while roots[cluster] != cluster:
            cluster = roots[cluster]
        return cluster

    links = {}
    for row in train:
        cluster = row["ab_ag_cluster"]
        for field in ("pdb_id", "input_id"):
            neighbour = links.setdefault((field, row[field]), cluster)
            roots[root(cluster)] = root(neighbour)
    grouped = {}
    for row in train:
        grouped.setdefault(root(row["ab_ag_cluster"]), []).append(row)
    return list(grouped.values())


def feature_counts(rows, published):
    counts = Counter()
    for row in rows:
        meta = published[row["instance"]]
        tokens = int(row["tokens_nominal"])
        length = next(bound for bound in (384, 512, 768, 1024, 1500, float("inf")) if tokens <= bound)
        for field, value in (("length", length), ("method", meta["method"]), ("type", meta["type"])):
            counts[field, value] += 1
    return counts


def draft(groups, published, target, seed):
    # A whole group larger than the target has to stay in training.
    candidates = [group for group in groups if len(group) <= target]
    pool_counts = sum((feature_counts(group, published) for group in candidates), Counter())
    pool_size = sum(map(len, candidates))
    if pool_size < target:
        raise ValueError("Too few examples to make a validation split")
    rng = random.Random(seed)
    best = None
    for _ in range(1000):
        ordered = candidates.copy()
        rng.shuffle(ordered)
        chosen = []
        count = 0
        for group in ordered:
            size = len(group)
            if count + size <= target + 25:
                chosen.append(group)
                count += size
            if count >= target:
                break
        if count < target:
            continue
        combined = [row for group in chosen for row in group]
        observed = feature_counts(combined, published)
        distance = sum(abs(observed[key] / count - total / pool_size)
                       for key, total in pool_counts.items()) / 6
        score = distance + abs(count - target) / target
        if best is None or score < best[0]:
            best = (score, combined)
    if best is None:
        raise ValueError("No whole-group candidate at the requested size")
    return best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    prep = args.release / "fold_preflight"
    instances = prep / "msa_only_jobs" / "instances.csv"
    scope = prep / "train_generation" / "run_scope.json"
    split = args.release / "splits_final" / "abag_split.csv"
    limit = json.loads(scope.read_text())["max_input_tokens"]
    published = {row["INSTANCE"]: row for row in records(split)}
    train, test = [], []
    for row in records(instances):
        official = published[row["instance"]]
        if not row["ab_ag_cluster"] or any(a != b for a, b in (
            (row["split"], official["ab_ag_split"]),
            (row["pdb_id"], official["PDB_ID"].removeprefix("pdb_0000")),
            (row["ab_ag_cluster"], official["ab_ag_cluster"]),
        )):
            raise ValueError(f"Staged example disagrees with the release: {row['instance']}")
        if row["split"] == "test":
            test.append(row)
        elif row["split"] == "train" and int(row["tokens_nominal"]) <= limit:
            train.append(row)
    groups = group_examples(train)
    val = draft(groups, published, args.target, args.seed)
    val_ids = {row["instance"] for row in val}
    remaining = [row for row in train if row["instance"] not in val_ids]
    for field in ("instance", "pdb_id", "input_id", "ab_ag_cluster"):
        parts = [{row[field] for row in partition} for partition in (remaining, val, test)]
        if any(parts[i] & parts[j] for i,j in ((0,1),(0,2),(1,2))):
            raise ValueError(f"Split leakage in {field}")

    def report(rows):
        sizes = Counter(row["ab_ag_cluster"] for row in rows)
        return {"examples": len(rows), "pdb_entries": len({row["pdb_id"] for row in rows}),
                "inputs": len({row["input_id"] for row in rows}), "oxford_clusters": len(sizes),
                "largest_cluster": max(sizes.values())}

    args.output.mkdir(parents=True, exist_ok=True)
    pdb_file = args.output / "val-pdbs.txt"
    pdb_file.write_text("".join(f"{pdb}\n" for pdb in sorted({row["pdb_id"] for row in val})))
    summary = {"status": "draft", "target_examples": args.target, "seed": args.seed,
               "max_input_tokens": limit, "independent_training_groups": len(groups),
               "train": report(remaining), "val": report(val), "official_test": report(test),
               "source_sha256": {str(p.relative_to(args.release)): sha256(p.read_bytes()).hexdigest()
                                 for p in (instances, scope, split)}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
