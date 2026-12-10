"""Validate and publish the live SAbDab2 training interface-score CSV."""

from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

from generate import (DISK_RESERVE, FAILURES, GEN, LOCKS, OUTPUT, POSES, PREP, WORK,
                      active_input_limit, free_quota, job_key, lock, planned_jobs,
                      read_planned_job, score_fold)

from score_cuda_poses import expected_interfaces, native_contacts, read_native_contacts, rows


COLUMNS = [
    "input_id", "instance", "seed", "sample_id", "ref_chain1", "ref_chain2",
    "model_chain1", "model_chain2", "dockq", "iptm", "status", "mapping_method",
]
MASTER = GEN / "sabdab2_train_interface_scores.csv"
NATIVE = GEN / "native_contacts"
UPDATE_SECONDS = 120


def inventory():
    plans = {job_key(entry): entry for entry in planned_jobs()}
    reference_data = PREP / "scoring_references"
    references = {
        row["instance"]: Path(row["scoring_cif"])
        for row in rows(reference_data / "instances.csv") if row["split"] == "train"
    }
    if {name for plan in plans.values() for name in plan["instances"]} != references.keys():
        raise ValueError("Fold and reference plans cover different training instances")
    input_limit = active_input_limit()
    if input_limit is not None:
        plans = {key: plan for key, plan in plans.items() if plan["tokens"] <= input_limit}
        in_scope = {name for plan in plans.values() for name in plan["instances"]}
        references = {name: reference for name, reference in references.items() if name in in_scope}
    chain_sequences = {}
    for plan in plans.values():
        input_id = plan["input_id"]
        if input_id not in chain_sequences:
            sequences = read_planned_job(plan)["sequences"]
            chain_sequences[input_id] = {e["proteinChain"]["id"][0]: e["proteinChain"]["sequence"]
                                         for e in sequences}
    chain_rows = defaultdict(list)
    for row in rows(reference_data / "chains.csv"):
        if row["instance"] in references:
            chain_rows[row["instance"]].append(row)
    chains = {name: expected_interfaces(chain_rows[name]) for name in references}
    planned_chains = defaultdict(dict)
    for row in rows(PREP / "msa_only_jobs" / "chain_roles.csv"):
        name = row["instance"]
        if name in references:
            planned_chains[name][row["reference_label_chain"]] = row["model_chain"]
    for plan in plans.values():
        sequences = chain_sequences[plan["input_id"]]
        plan["equivalent_chains"] = len(set(sequences.values())) != len(sequences)
        plan["allowed_chains"] = {}
        for name in plan["instances"]:
            correspondence = planned_chains[name]
            if set(correspondence.values()) != sequences.keys() or len(correspondence) != len(sequences):
                raise ValueError(f"Invalid planned chain correspondence for {name}")
            plan["allowed_chains"][name] = {
                ref: {model for model, sequence in sequences.items() if sequence == sequences[original]}
                for ref, original in correspondence.items()
            }
    return plans, references, chains


def validated_rows(path, plan, chains, native, receipt_path=None):
    receipt_path = receipt_path or path.parent / "verified.json"
    receipt = json.loads(receipt_path.read_text())
    for key, expected in (("input_id", plan["input_id"]), ("input_sha256", plan["input_sha256"]), ("seed", plan["seed"]),
                          ("instances", plan["instances"]), ("poses", POSES)):
        if receipt.get(key) != expected:
            raise ValueError(f"Fold receipt mismatch for {key}")
    expected_keys = {
        (name, sample, pair) for name in plan["instances"] for pair in chains[name]
        for sample in range(POSES)
    }
    mappings = defaultdict(dict)
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames not in (COLUMNS, COLUMNS[:-1]):
            raise ValueError("Unexpected score CSV columns")
        result = []
        for row in reader:
            if None in row or row["input_id"] != plan["input_id"] or int(row["seed"]) != plan["seed"]:
                raise ValueError("Score row does not belong to the seed bundle")
            name, sample = row["instance"], int(row["sample_id"])
            ref_pair = (row["ref_chain1"], row["ref_chain2"])
            pair = frozenset(ref_pair)
            key = (name, sample, pair)
            if key not in expected_keys or tuple(sorted(ref_pair)) != ref_pair:
                raise ValueError(f"Unexpected or duplicate score row {name}/{sample}/{ref_pair}")
            expected_keys.remove(key)
            model_pair = (row["model_chain1"], row["model_chain2"])
            scores = (row["dockq"], row["iptm"])
            method = row.setdefault("mapping_method", "")
            if pair in native[name]:
                if (row["status"] != "scored" or not all(model_pair)
                        or not all(0 <= float(score) <= 1 for score in scores)):
                    raise ValueError(f"Missing or invalid native-interface score {name}/{sample}/{ref_pair}")
                if plan["equivalent_chains"] and method != "max_total_dockq":
                    raise ValueError(f"Identical copies need joint DockQ scoring for {name}/{sample}")
                mapping = mappings[(name, sample)]
                allowed = plan["allowed_chains"][name]
                if any(model not in allowed[ref] for ref, model in zip(ref_pair, model_pair)):
                    raise ValueError(f"Mapping crosses distinct input sequences in {name}/{sample}/{ref_pair}")
                if any(mapping.setdefault(ref, model) != model for ref, model in zip(ref_pair, model_pair)):
                    raise ValueError(f"Conflicting chain assignments {name}/{sample}")
            elif row["status"] != "no_native_contact" or any((*model_pair, *scores, method)):
                raise ValueError(f"Scores recorded against a noncontacting native pair {name}/{sample}/{ref_pair}")
            result.append(row)
    if expected_keys:
        raise ValueError(f"Incomplete seed bundle ({len(expected_keys)} missing score rows)")
    if any(len(set(mapping.values())) != len(mapping) for mapping in mappings.values()):
        raise ValueError("A pose assigned more than one reference chain to the same predicted chain")
    return result


def publish(plans, references, chains, sources):
    native = {name: read_native_contacts(NATIVE / f"{name}.json", reference)
              for name, reference in references.items()}
    ready = pending = invalid = total_rows = scored_rows = 0
    if free_quota() < DISK_RESERVE:
        raise RuntimeError("Home quota reserve reached before publishing scores")
    with NamedTemporaryFile("w", newline="", dir=GEN, prefix=".scores-", delete=False) as output:
        candidate = Path(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            for path in sources:
                plan = plans[path.parent.name]
                if any(native[name] is None for name in plan["instances"]):
                    pending += 1
                    continue
                try:
                    bundle = validated_rows(path, plan, chains, native)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    print(f"Bundle needs repair {path.parent.name}: {error}", flush=True)
                    invalid += 1
                    continue
                writer.writerows(bundle)
                ready += 1
                total_rows += len(bundle)
                scored_rows += sum(row["status"] == "scored" for row in bundle)
            if not ready:
                print("No bundles passed publication checks yet", flush=True)
                return
            output.flush()
            os.fsync(output.fileno())
            candidate.replace(MASTER)
        finally:
            candidate.unlink(missing_ok=True)
    print(f"Published {total_rows:,} rows ({scored_rows:,} scored) from {ready:,}/{len(plans):,} "
          f"seed bundles, with {pending} awaiting native-contact checks and {invalid} awaiting repair", flush=True)


def watch():
    plans, references, chains = inventory()
    last_signature = None
    with lock(LOCKS / "score_master.lock", blocking=False) as acquired:
        if not acquired:
            raise RuntimeError("The master CSV already has a publisher")
        while True:
            sources = sorted(path for path in OUTPUT.glob("*/interface_scores.csv") if path.parent.name in plans)
            signature = tuple((path, path.stat().st_mtime_ns) for path in sources)
            current = (signature, NATIVE.stat().st_mtime_ns if NATIVE.is_dir() else None)
            if current != last_signature:
                publish(plans, references, chains, sources)
                last_signature = current
            time.sleep(UPDATE_SECONDS)


def backfill(repair=True):
    os.environ["OST_TASKSET"] = "46-47" if repair else "50"
    from ost_dockq import invoke

    plans, references, chains = inventory()
    failed = [OUTPUT / path.name.removesuffix(".score.json") / "interface_scores.csv"
              for path in FAILURES.glob("*.score.json")]
    legacy_scores = sorted(path for path in set(OUTPUT.glob("*/interface_scores.csv")).union(failed)
                           if path.parent.name in plans)
    repaired = 0
    checked = {}
    with TemporaryDirectory(prefix="native-contact-audit-", dir=WORK) as scratch:
        scratch = Path(scratch)
        names = sorted({name for path in legacy_scores for name in plans[path.parent.name]["instances"]})
        for index, name in enumerate(names, 1):
            try:
                checked[name] = native_contacts(NATIVE / f"{name}.json", references[name],
                                                scratch / f"{name}.json", invoke)
            except (OSError, RuntimeError, ValueError, KeyError) as error:
                print(f"Native-contact audit still needed for {name}: {error}", flush=True)
            if index % 50 == 0 or index == len(names):
                print(f"Checked native-contact definitions for {index}/{len(names)} references", flush=True)
        if not repair:
            return
        for index, path in enumerate(legacy_scores, 1):
            job = path.parent.name
            plan = plans[job]
            try:
                if any(name not in checked for name in plan["instances"]):
                    raise RuntimeError("Native-contact inventory unavailable")
                try:
                    validated_rows(path, plan, chains, checked)
                except (OSError, ValueError, TypeError, KeyError) as error:
                    print(f"Repairing {job}: {error}", flush=True)
                    with lock(LOCKS / f"{job}.score.lock") as acquired:
                        if not acquired:
                            raise RuntimeError(f"Unable to lock {job}")
                        receipt_path = path.parent / "verified.json"
                        receipt = json.loads(receipt_path.read_text())
                        with TemporaryDirectory(prefix="score-repair-", dir=WORK) as folder:
                            candidate = score_fold(path.parent, receipt, Path(folder), "46-47")
                            validated_rows(candidate, plan, chains, checked, receipt_path)
                            candidate.replace(path)
                        (FAILURES / f"{job}.score.json").unlink(missing_ok=True)
                    repaired += 1
            except (OSError, ValueError, RuntimeError, TypeError, KeyError, subprocess.SubprocessError) as error:
                (FAILURES / f"{job}.score.json").write_text(json.dumps(
                    {"job": job, "stage": "master backfill", "error": str(error)}
                ) + "\n")
                print(f"Bundle remains unresolved {job}: {error}", flush=True)
            if index % 25 == 0 or index == len(legacy_scores):
                print(f"Audited {index}/{len(legacy_scores)} pre-existing seed bundles; repaired {repaired}",
                      flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["backfill"]:
        backfill()
    elif sys.argv[1:] == ["native-only"]:
        backfill(repair=False)
    else:
        watch()
