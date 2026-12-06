"""Evaluate saved heads on fixed blueprints and join by the OST model chains."""

import argparse
from collections import defaultdict
import csv
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recompute_results459_iptm import MANIFESTS, VERIFIED_SCORES, csv_rows, digest

ARMS = {
    "shipped": None,
    "lam0": "training/runs/psuwh4/head_ep10_step6570.pt",
    "lam0.1": "training/runs/aew5x4/head_ep10_step6570.pt",
    "lam1.0": "training/runs/4atrhq/head_ep10_step6570.pt",
}
PAIR_DROPOUT_ARM = "pair-drop20"
POSE_IDS = {*range(5), *range(100, 110), *range(200, 215)}
PAE_COLUMNS = ("pae_loss_mean", "centred_pae", "centred_corr", "centred_r2", "sd_ratio")
SELECTION_COLUMNS = ("spearman", "selected_dockq", "acceptable_023", "acceptable_049")


def key(row):
    return row["structure"], row["seed"], int(row["pose"]), row["interface"]


def expected_labels(plan, scores, expected_blueprints=200, expected_structures=None):
    if expected_structures is None:
        expected_structures = expected_blueprints
    groups = defaultdict(set)
    for row in csv_rows(plan):
        structure, seed, pose, interface = key(row)
        group = structure, seed, interface
        if pose in groups[group]:
            raise ValueError(f"Duplicate plan row: {key(row)}")
        groups[group].add(pose)
    units = {group[:2] for group in groups}
    if (len(units) != expected_blueprints or len({pdb for pdb, _ in units}) != expected_structures
            or any(poses != POSE_IDS for poses in groups.values())):
        raise ValueError(f"Expected {expected_blueprints} blueprints across {expected_structures} structures "
                         "with all 30 poses per interface")

    remaining = {group[:2] + (pose, group[2]) for group in groups for pose in POSE_IDS}
    labels, absent = {}, defaultdict(set)
    for row in csv_rows(scores):
        k = key(row)
        if (k[0], k[1], k[3]) not in groups or k[2] not in POSE_IDS:
            continue
        if k not in remaining:
            raise ValueError(f"Duplicate DockQ row: {k}")
        remaining.remove(k)
        if row["iptm_status"] == "no_native_interface":
            absent[k[:2] + (k[3],)].add(k[2])
            continue
        chains = tuple(sorted(row["dockq_chains"].split("+")))
        score = float(row["dockq"])
        if (len(chains) != 2 or not chains[0] or chains[0] == chains[1] or not 0 <= score <= 1
                or chains != tuple(sorted(row["iptm_chains"].split("+")))):
            raise ValueError(f"Unverified DockQ model chain pair: {k}")
        labels[k] = chains, score
    if remaining or any(poses != POSE_IDS for poses in absent.values()):
        raise ValueError(f"Incomplete DockQ coverage: {len(remaining)} missing rows, "
                         "no-native-interface exclusions must cover an entire group")
    return units, labels, absent


def spearman(xs, ys):
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        ranked = [0.0] * len(order)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and values[order[j]] == values[order[i]]:
                j += 1
            for k in order[i:j]:
                ranked[k] = (i + j + 1) / 2
            i = j
        return ranked

    return (statistics.correlation(ranks(xs), ranks(ys))
            if len(set(xs)) > 1 and len(set(ys)) > 1 else math.nan)


def selection_by_interface(path, arm, units, labels):
    needed = {k[:3] + (chains,) for k, (chains, _) in labels.items()}
    iptm = {}
    for row in csv_rows(path):
        chains = tuple(sorted((row["model_chain_a"], row["model_chain_b"])))
        k = row["structure"], row["seed"], int(row["pose"]), chains
        score = float(row["iptm"])
        if (row["arm"] != arm or k[:2] not in units or k[2] not in POSE_IDS
                or not chains[0] or chains[0] == chains[1] or not 0 <= score <= 1):
            raise ValueError(f"Invalid ipTM row in {path}: {k}")
        if k in needed:
            if k in iptm:
                raise ValueError(f"Duplicate ipTM cell in {path}: {k}")
            iptm[k] = score
    missing = needed - iptm.keys()
    if missing:
        raise ValueError(f"{len(missing)} missing OST-matched ipTM cells in {path}, "
                         f"including {min(missing)}")

    groups = defaultdict(list)
    for (pdb, seed, pose, interface), (chains, dq) in labels.items():
        groups[pdb, seed, interface].append((pose, iptm[pdb, seed, pose, chains], dq))
    for (pdb, seed, interface), poses in sorted(groups.items()):
        pose, score, dockq = max(poses, key=lambda r: (r[1], -r[0]))
        yield dict(arm=arm, structure=pdb, seed=seed, interface=interface,
                   spearman=spearman([r[1] for r in poses], [r[2] for r in poses]),
                   selected_pose=pose, selected_iptm=score, selected_dockq=dockq,
                   acceptable_023=int(dockq > .23), acceptable_049=int(dockq > .49))


def mean_by_structure(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["structure"]].append(row)
    return [dict(arm=blueprints[0]["arm"], structure=pdb, n_blueprints=len(blueprints),
                 n_rank_blueprints=sum(math.isfinite(row["spearman"]) for row in blueprints),
                 **{name: mean(row[name] for row in blueprints)
                    for name in PAE_COLUMNS + SELECTION_COLUMNS})
            for pdb, blueprints in sorted(groups.items())]


def summarize(out, units, labels, excluded, arms):
    selections = {arm: list(selection_by_interface(out / f"iptm_{arm}.csv", arm, units, labels))
                  for arm in arms}
    undefined_ranks = {(row["structure"], row["seed"], row["interface"])
                       for rows in selections.values() for row in rows
                       if not math.isfinite(row["spearman"])}
    unit_rows, structure_rows, means = [], [], []
    for arm in arms:
        metrics = {}
        for row in csv_rows(out / f"pae_{arm}.csv"):
            unit = row["structure"], row["seed"]
            if (row["arm"] != arm or unit not in units or unit in metrics
                    or int(row["n_pose"]) != 30 or row["pae_pair_scope"] != "all_valid_pairs"):
                raise ValueError(f"Invalid PAE metrics for {arm}/{unit}")
            metrics[unit] = {name: float(row[name]) for name in PAE_COLUMNS}
        if metrics.keys() != units or any(not math.isfinite(value) for row in metrics.values()
                                           for value in row.values()):
            raise ValueError(f"Incomplete or nonfinite PAE metrics for {arm}")
        by_unit = defaultdict(list)
        for row in selections[arm]:
            by_unit[row["structure"], row["seed"]].append(row)
        rows_for_arm = []
        for (pdb, seed), values in sorted(metrics.items()):
            scores_for_unit = by_unit.get((pdb, seed), ())
            ranks = [row["spearman"] for row in scores_for_unit
                     if (pdb, seed, row["interface"]) not in undefined_ranks]
            rows_for_arm.append(dict(arm=arm, structure=pdb, seed=seed, **values,
                                     n_interfaces=len(scores_for_unit),
                                     spearman=mean(ranks),
                                     **{name: mean(row[name] for row in scores_for_unit)
                                        for name in SELECTION_COLUMNS if name != "spearman"}))
        structures = mean_by_structure(rows_for_arm)
        unit_rows.extend(rows_for_arm)
        structure_rows.extend(structures)
        means.append(dict(arm=arm, n_blueprints=len(rows_for_arm),
                          n_selection_blueprints=len(by_unit),
                          n_interfaces=len(selections[arm]), n_no_native_interface=len(excluded),
                          **{name: mean(row[name] for row in structures)
                             for name in PAE_COLUMNS + SELECTION_COLUMNS}))

    products = [("by_blueprint.csv", unit_rows),
                ("by_interface.csv", [row for arm in arms for row in selections[arm]]),
                ("summary.csv", means)]
    if len(structure_rows) < len(unit_rows):
        products.append(("by_structure.csv", structure_rows))
    for filename, rows in products:
        with (out / filename).open("x", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print((out / "summary.csv").read_text(), end="")


def mean(values):
    finite = [value for value in values if math.isfinite(value)]
    return statistics.mean(finite) if finite else math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "run", "summarize"))
    parser.add_argument("--data-root", required=True, type=Path,
                        help="extra_training directory containing the cached poses and checkpoints")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--plan", type=Path, default=MANIFESTS / "diag200_plan.csv")
    parser.add_argument("--expected-blueprints", type=int, default=200,
                        help="required number of structure–seed pairs (default: 200)")
    parser.add_argument("--expected-structures", type=int,
                        help="required number of distinct structures (defaults to --expected-blueprints)")
    parser.add_argument("--verified-scores", type=Path, default=VERIFIED_SCORES)
    parser.add_argument("--gpu", type=int, help="physical GPU index, required for run")
    parser.add_argument("--arms", nargs="+", choices=[*ARMS, PAIR_DROPOUT_ARM],
                        help="checkpoints to run or summarize (default: the four original heads)")
    parser.add_argument("--pair-dropout-checkpoint", type=Path,
                        help="epoch-10 head for the trunk-pair dropout arm")
    args = parser.parse_args()
    data = args.data_root.resolve(strict=True)
    out = args.output_dir.resolve()
    plan = args.plan.resolve(strict=True)
    verified = args.verified_scores.resolve(strict=True)
    score_digest = digest(verified)
    if args.expected_blueprints < 1:
        parser.error("--expected-blueprints must be positive")
    if args.expected_structures is not None and not 1 <= args.expected_structures <= args.expected_blueprints:
        parser.error("--expected-structures must be between 1 and --expected-blueprints")
    units, labels, excluded = expected_labels(plan, verified, args.expected_blueprints, args.expected_structures)
    if digest(verified) != score_digest:
        raise ValueError("Verified DockQ file changed during input validation")
    print(f"DockQ CSV SHA-256: {score_digest}", flush=True)
    print(f"{len(units)} blueprints across {len({pdb for pdb, _ in units})} structures, "
          f"{len(labels)} verified DockQ rows, "
          f"{len(excluded)} no-native-interface groups", flush=True)
    if args.stage == "check":
        return
    checkpoints = dict(ARMS)
    if args.pair_dropout_checkpoint is not None:
        checkpoints[PAIR_DROPOUT_ARM] = args.pair_dropout_checkpoint.resolve(strict=True)
    arms = args.arms or list(checkpoints)
    if len(set(arms)) != len(arms):
        parser.error("--arms must name distinct checkpoints")
    if args.stage == "run":
        if PAIR_DROPOUT_ARM in arms and PAIR_DROPOUT_ARM not in checkpoints:
            parser.error("running pair-drop20 requires --pair-dropout-checkpoint")
        if args.gpu is None:
            parser.error("run requires --gpu")
        for arm in arms:
            ckpt = checkpoints[arm]
            if ckpt:
                (data / ckpt).resolve(strict=True)
            products = (f"pae_{arm}.csv", f"iptm_{arm}.csv", f"{arm}.log")
            if any((out / filename).exists() for filename in products):
                raise SystemExit(f"Output for {arm} already exists in {out}")
        out.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), LAYERNORM_TYPE="openfold",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        for arm in arms:
            ckpt = checkpoints[arm]
            busy = subprocess.check_output([
                sys.executable, "-BI", HERE / "runtime/run_logging/cards_busy.py",
                str(args.gpu), "--holder-file", data / "training/runs/gpu_holder_pids"
            ], text=True).strip()
            if busy != "0":
                raise SystemExit(f"GPU {args.gpu} has another job")
            command = [sys.executable, "-BI", HERE / "diag200_forward.py", "--plan", plan,
                       "--arm", arm, "--out-metrics", out / f"pae_{arm}.csv",
                       "--out-iptm", out / f"iptm_{arm}.csv"]
            if ckpt:
                command.extend(("--ckpt", data / ckpt))
            log = out / f"{arm}.log"
            print(f"Evaluating {arm} on GPU {args.gpu}. Log at {log}", flush=True)
            with log.open("x") as fh:
                subprocess.run(command, cwd=data, env=env, stdout=fh, stderr=subprocess.STDOUT,
                               check=True)
        if set(arms) != set(checkpoints):
            return
    summarize(out, units, labels, excluded, arms)


if __name__ == "__main__":
    main()
