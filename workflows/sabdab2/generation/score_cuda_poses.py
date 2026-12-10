"""Join DockQ and chain-pair iPTM through OST's pose-specific mapping."""

import argparse
from collections import defaultdict
import csv
from itertools import permutations, product
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def expected_interfaces(chains):
    antibodies = [r["reference_label_chain"] for r in chains if r["role"] in {"heavy", "light"}]
    antigens = [r["reference_label_chain"] for r in chains if r["role"] == "antigen"]
    pairs = {frozenset((a, b)) for a in antibodies for b in antigens}
    if not pairs or any(len(pair) != 2 for pair in pairs):
        raise ValueError("Invalid antibody–antigen chain inventory")
    return pairs


def read_native_contacts(cache, reference):
    version = reference.stat()
    if not cache.is_file():
        return None
    report = json.loads(cache.read_text())
    if report["reference"] != [str(reference), version.st_size, version.st_mtime_ns]:
        return None
    return {frozenset(pair) for pair in report["interfaces"]}


def native_contacts(cache, reference, result, invoke):
    cached = read_native_contacts(cache, reference)
    if cached is not None:
        return cached
    version = reference.stat()
    if not invoke(reference, reference, result):
        raise RuntimeError(f"OST could not establish the native interfaces for {reference.name}")
    pairs = json.loads(result.read_text()).get("dockq_reference_interfaces")
    if not isinstance(pairs, list) or any(
        not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
        or any(not isinstance(chain, str) or not chain for chain in pair) for pair in pairs
    ):
        raise ValueError(f"OST did not report the native contact inventory for {reference.name}")
    after = reference.stat()
    if (version.st_size, version.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Reference changed while scoring {reference.name}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=cache.parent, delete=False) as stream:
        partial = Path(stream.name)
        json.dump({"reference": [str(reference), version.st_size, version.st_mtime_ns],
                   "interfaces": pairs}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(cache)
    return {frozenset(pair) for pair in pairs}


def restrict_to_pair(source, destination, pair):
    import gemmi

    document = gemmi.cif.read_file(str(source))
    atoms = document.sole_block().find_mmcif_category("_atom_site.")
    chain_column = list(atoms.tags).index("_atom_site.label_asym_id")
    for index in reversed(range(len(atoms))):
        if str(atoms[index][chain_column]) not in pair:
            atoms.remove_row(index)
    document.write_file(str(destination))


def score_verified_pairs(model, reference, targets, chain_map, result, invoke, parse):
    """For a uniquely sequence-matched complex, score pairs OST could not map globally."""
    interfaces = {}
    for index, target in enumerate(sorted(tuple(sorted(t)) for t in targets)):
        model_pair = [chain_map[chain] for chain in target]
        reference_subset = result.with_suffix(f".pair{index}.reference.cif")
        model_subset = result.with_suffix(f".pair{index}.model.cif")
        pair_result = result.with_suffix(f".pair{index}.json")
        restrict_to_pair(reference, reference_subset, target)
        restrict_to_pair(model, model_subset, model_pair)
        explicit_map = [f"{chain}:{match}" for chain, match in zip(target, model_pair, strict=True)]
        if not invoke(model_subset, reference_subset, pair_result, chain_map=explicit_map):
            raise RuntimeError(f"OST could not score the sequence-matched pair {target} in {model.name}")
        matches = {
            frozenset(pair.split(",")): (pair.split(","), values)
            for pair, values in parse(pair_result).items()
        }
        key = frozenset(target)
        if key not in matches:
            raise ValueError(f"OST did not return the sequence-matched pair {target} in {model.name}")
        order, measured = matches[key]
        if dict(zip(order, measured["model_chains"], strict=True)) != dict(zip(target, model_pair, strict=True)):
            raise ValueError(f"OST returned a different pair from its explicit mapping in {model.name}")
        interfaces[key] = order, measured
    return interfaces


def equivalent_chain_mappings(release, instance, native_chains):
    """Use the original input correspondence and permute only sequence-identical copies."""
    if not native_chains:
        return []
    jobs = release / "fold_preflight/msa_only_jobs"
    roles = [row for row in rows(jobs / "chain_roles.csv") if row["instance"] == instance]
    planned = {row["reference_label_chain"]: row["model_chain"] for row in roles}
    input_id, = {row["input_id"] for row in roles}
    job, = json.loads((jobs / "protenix" / f"{input_id}-final-updated.json").read_text())
    groups = defaultdict(list)
    for entry in job["sequences"]:
        protein = entry["proteinChain"]
        model_chain, = protein["id"]
        if protein["count"] != 1:
            raise ValueError(f"Unexpected multiplicity in {input_id}")
        groups[protein["sequence"]].append(model_chain)
    all_model_chains = {chain for group in groups.values() for chain in group}
    if len(planned) != len(roles) or set(planned.values()) != all_model_chains or not native_chains <= planned.keys():
        raise ValueError(f"Invalid baked-in chain correspondence for {instance}")
    repeated = [group for group in groups.values() if len(group) > 1]
    if not repeated:
        return []
    candidates = []
    for ordering in product(*(permutations(group) for group in repeated)):
        swaps = {before: after for group, order in zip(repeated, ordering, strict=True)
                 for before, after in zip(group, order, strict=True)}
        candidates.append({ref: swaps.get(model, model) for ref, model in planned.items()})
    return candidates


def best_joint_mapping(model, reference, targets, candidates, interfaces, result, invoke, parse):
    """Compare candidate maps using the sum of DockQ over all requested native interfaces."""
    measured = {}
    for target, (order, score) in interfaces.items():
        if target in targets:
            assignment = dict(zip(order, score["model_chains"], strict=True))
            model_pair = tuple(assignment[chain] for chain in sorted(target))
            measured[target, model_pair] = order, score
    best = None
    for index, mapping in enumerate(candidates):
        keys = {target: (target, tuple(mapping[ref] for ref in sorted(target))) for target in targets}
        needed = {target for target, key in keys.items() if key not in measured}
        if needed:
            extra = score_verified_pairs(model, reference, needed, mapping,
                                         result.with_suffix(f".mapping{index}.json"), invoke, parse)
            measured.update({keys[target]: value for target, value in extra.items()})
        matched = {target: measured[key] for target, key in keys.items()}
        total = math.fsum(score["dockq"] for _, score in matched.values())
        if best is None or total > best[0]:
            best = total, mapping, matched
    return best[1], best[2]


def main(release, instance, cache_index, output):
    os.environ.setdefault("OST_TASKSET", "40-41")
    from ost_dockq import _identity_chain_map, invoke, parse

    root = release / "fold_preflight" / "scoring_references"
    reference, = (row for row in rows(root / "instances.csv") if row["instance"] == instance)
    chains = [row for row in rows(root / "chains.csv") if row["instance"] == instance]
    expected_pairs = expected_interfaces(chains)
    reference_cif = Path(reference["scoring_cif"])
    cache = json.loads(cache_index.read_text())
    output.mkdir(parents=True)
    native_directory = root.parent / "train_generation/native_contacts"
    native = native_contacts(native_directory / f"{instance}.json", reference_cif,
                             output / "reference_contacts.json", invoke)
    native_targets = expected_pairs & native
    native_chains = set().union(*native_targets)
    equivalents = equivalent_chain_mappings(release, instance, native_chains)
    first_pose = Path(cache["poses"][0]["pose_cif"])
    sequence_map = dict(pair.split(":", 1) for pair in _identity_chain_map(
        reference_cif, first_pose, min_ident=1.0
    ))
    scores = []
    for pose in cache["poses"]:
        sample = pose["sample_id"]
        result = output / f"sample{sample:02d}_ost.json"
        model = Path(pose["pose_cif"])
        success = invoke(model, reference_cif, result)
        raw = json.loads(result.read_text()) if success else {}
        by_ref = raw.get("ref_to_model_chain_mapping", raw.get("chain_mapping"))
        interfaces = {
            frozenset(pair.split(",")): (pair.split(","), values)
            for pair, values in parse(result).items()
        } if success else {}
        mapping_valid = isinstance(by_ref, dict) and len(set(by_ref.values())) == len(by_ref)
        mapping_method = "ost_global"
        if equivalents:
            by_ref, interfaces = best_joint_mapping(
                model, reference_cif, native_targets, equivalents, interfaces, result, invoke, parse
            )
            mapping_valid = True
            mapping_method = "max_total_dockq"
        elif native_chains and native_chains <= sequence_map.keys():
            if (not mapping_valid or not native_targets <= interfaces.keys()
                    or any(by_ref.get(chain) != sequence_map[chain] for chain in native_chains)):
                interfaces = score_verified_pairs(
                    model, reference_cif, native_targets, sequence_map, result, invoke, parse
                )
                by_ref = sequence_map
                mapping_valid = True
                mapping_method = "unique_sequence"
        if native_targets and not mapping_valid:
            raise ValueError(f"OST did not supply a one-to-one chain mapping in sample {sample}")
        confidence = json.loads(Path(pose["summary_confidences"]).read_text())
        axes = confidence["chain_pair_iptm_chain_ids"]
        matrix = confidence["chain_pair_iptm"]
        for target in sorted(expected_pairs, key=lambda x: tuple(sorted(x))):
            names = sorted(target)
            score = dict(instance=instance, seed=cache["seed"], sample_id=sample,
                         ref_chain1=names[0], ref_chain2=names[1],
                         model_chain1="", model_chain2="", dockq="", iptm="", status="no_native_contact",
                         mapping_method="")
            if target in native:
                if target not in interfaces:
                    raise ValueError(f"Missing DockQ for native interface {instance}/{sample}/{names}")
                order, measured = interfaces[target]
                mapping = dict(zip(order, measured["model_chains"], strict=True))
                if any(mapping[c] != by_ref.get(c) for c in names):
                    raise ValueError(f"Interface and OST chain mapping disagree in sample {sample}")
                a, b = (mapping[c] for c in names)
                dockq = measured["dockq"]
                iptm = matrix[axes.index(a)][axes.index(b)]
                if not (math.isfinite(dockq) and math.isfinite(iptm)):
                    raise ValueError(f"Non-finite interface score in sample {sample}")
                score.update(model_chain1=a, model_chain2=b, dockq=dockq, iptm=iptm, status="scored",
                             mapping_method=mapping_method)
            scores.append(score)
    with (output / "interface_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(scores)
    print(f"{sum(score['status'] == 'scored' for score in scores)} of {len(scores)} "
          f"interface rows scored for {instance}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("instance")
    parser.add_argument("cache_index", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.release.resolve(), args.instance, args.cache_index, args.output)
