"""Audit reference-to-model chain identity and repair uniquely contradicted score pairs."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import islice
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "runtime/eval")]
from recompute_results459_iptm import (
    EXTRAS, FOLD, WORK, csv_rows, digest, model_chain_axis, model_pair, number, row_key,
    write_json,
)


def reference_profiles(path):
    import gemmi
    from phase_j_fill_scores import AA

    profiles = defaultdict(list)
    for chain in gemmi.read_structure(str(path))[0]:
        for residue in chain:
            info = gemmi.find_tabulated_residue(residue.name)
            letter = info.one_letter_code.upper() if info else ""
            if letter in AA:
                profiles[residue.subchain].append((residue.label_seq, letter))
    return profiles


def exact_segment(profile, model_sequence):
    if any(index is None for index, _ in profile):
        return "".join(letter for _, letter in profile) in model_sequence
    start = profile[0][0]
    positions = [(index - start, letter) for index, letter in profile]
    if min(i for i, _ in positions) < 0 or len({i for i, _ in positions}) != len(positions):
        return False
    length = max(i for i, _ in positions) + 1
    return any(all(model_sequence[offset + index] == letter for index, letter in positions)
               for offset in range(len(model_sequence) - length + 1)
               if model_sequence[offset] == positions[0][1])


def injective_mappings(candidates):
    names = sorted(candidates, key=lambda chain: len(candidates[chain]))

    def search(index, mapping, taken):
        if index == len(names):
            yield mapping
            return
        chain = names[index]
        for model in candidates[chain] - taken:
            yield from search(index + 1, {**mapping, chain: model}, taken | {model})

    mappings = list(islice(search(0, {}, set()), 1025))
    if len(mappings) > 1024:
        raise ValueError("Too many sequence-compatible assignments for an exhaustive audit")
    return mappings


def audit(source):
    from phase_j_fill_scores import cov_ident, seqs

    requested = defaultdict(set)
    for row in csv_rows(source):
        if row["iptm_status"] != "no_native_interface":
            requested[row["structure"]].add((row["interface"], row["dockq_chains"]))

    repairs = {}
    for pdb, pairs in sorted(requested.items()):
        ref = Path("training/refs") / f"{pdb}.cif"
        templates = sorted((FOLD / "poses" / pdb).glob(
            f"500000-*/predictions/{pdb}_sample_0.cif"))
        sequences = [seqs(path, False) for path in templates]
        if not sequences or any(s != sequences[0] for s in sequences):
            raise ValueError(f"Cannot establish a stable model chain sequence for {pdb}")
        model = sequences[0]
        profiles = reference_profiles(ref)
        exact, candidates = {}, {}
        for name, profile in profiles.items():
            exact[name] = {chain for chain, seq in model.items() if exact_segment(profile, seq)}
            observed = "".join(letter for _, letter in profile)
            candidates[name] = exact[name] or {
                chain for chain, seq in model.items() if cov_ident(observed, seq) >= .90}
        assignments = injective_mappings({ref: names for ref, names in candidates.items() if names})
        for interface, saved_pair in sorted(pairs):
            a, b = interface.rsplit("_", 1)[1]
            matches = {(mapping[a], mapping[b]) for mapping in assignments
                       if a in mapping and b in mapping}
            if not matches:
                raise ValueError(f"No compatible assignment for {interface}/{saved_pair}")
            if model_pair(saved_pair) in {tuple(sorted(pair)) for pair in matches}:
                continue
            if len(matches) != 1:
                raise ValueError(f"Contradicted pair is ambiguous for {interface}: {matches}")
            x, y = next(iter(matches))
            if x not in exact[a] or y not in exact[b]:
                raise ValueError(f"Replacement lacks exact sequence evidence for {interface}")
            repairs[pdb, interface, saved_pair] = {a: x, b: y}
    return repairs


def score_unit(item, scratch, matrix_work):
    import numpy as np
    import torch
    import ost_dockq
    import phase_j_build_cache as BC
    from phase_j_fill_scores import write_subset
    from dockq_poses_extra import substitute

    (pdb, seed), repairs = item
    trunk_path = FOLD / "trunks" / pdb / f"free_{seed}.npz"
    label_path = FOLD / "labels30_all857" / pdb / f"free_{seed}.npz"
    ref_path = Path("training/refs") / f"{pdb}.cif"
    folder = scratch / pdb / seed
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(trunk_path) as trunk, np.load(label_path) as labels:
        coords = trunk["ci_coordinate"]
        unit, ids = BC.resolve_seed_dir(str(FOLD), pdb, int(seed), coords, .01, .5)
        original = {int(Path(path).stem.rsplit("_sample_", 1)[1]): Path(path)
                    for path in BC.sample_cifs(unit, pdb)}
        if set(original) != set(ids):
            raise ValueError(f"Original CIFs disagree with the trunk for {pdb}/{seed}")
        template = original[min(original)]
        features = {k: torch.from_numpy(trunk[f"ci_feat_{k}"])
                    for k in ("asym_id", "atom_to_token_idx")}
        chain_axis = model_chain_axis(features, template)
        samples = list(map(int, labels["sample_index"]))
        if len(set(samples)) != len(samples) or samples[:len(ids)] != ids.tolist():
            raise ValueError(f"Labels disagree with original poses for {pdb}/{seed}")
        extras = (BC.label_ordered_extra_poses(pdb, int(seed), labels, len(ids), EXTRAS,
                                                roots=(str(FOLD),), trunk_z=trunk)
                  if any(pose not in original for (pose, _) in repairs) else None)
    pose_row = {pose: row for row, pose in enumerate(samples)}
    matrices = []
    for directory in ("matrices", "matrices_supplement"):
        path = matrix_work / directory / f"{pdb}_{seed}.json"
        if path.is_file():
            record = json.loads(path.read_text())
            if record["chains"] != chain_axis or (record["structure"], record["seed"]) != (pdb, seed):
                raise ValueError(f"Unexpected matrix provenance in {path}")
            matrices.append((path, record["matrices"]))

    resolved = {}
    with TemporaryDirectory(prefix="poses-", dir=folder) as temporary:
        tmp = Path(temporary)
        for (pose, interface), (mapping, previous) in sorted(repairs.items()):
            pair = tuple(sorted(mapping.values()))
            i, j = (chain_axis.index(chain) for chain in pair)
            model = original.get(pose)
            if model is not None:
                iptm_path = model.with_name(
                    model.stem.replace("_sample_", "_summary_confidence_sample_") + ".json")
                matrix = json.loads(iptm_path.read_text())["chain_pair_iptm"]
            else:
                row = pose_row[pose] - len(ids)
                if row < 0:
                    raise ValueError(f"Unattributed extra pose {pdb}/{seed}/{pose}")
                model = tmp / f"{pdb}_{seed}_sample_{pose}.cif"
                if not model.exists():
                    substitute(str(template), extras[row], str(model))
                hits = [(path, data[str(pose)]) for path, data in matrices if str(pose) in data]
                if len(hits) != 1:
                    raise ValueError(f"Expected one cached matrix for {pdb}/{seed}/{pose}")
                iptm_path, matrix = hits[0]
            iptm = number(matrix[i][j])
            if iptm is None or not 0 <= iptm <= 1 or abs(iptm - matrix[j][i]) > 1e-6:
                raise ValueError(f"Malformed ipTM cell {iptm_path}/{pair}")

            stem = f"{interface}_{pose}"
            small_ref, small_model = tmp / f"{stem}_ref.cif", tmp / f"{stem}_model.cif"
            write_subset(ref_path, set(mapping), str(small_ref), True)
            write_subset(model, set(pair), str(small_model), True)
            raw, staged = folder / f"{stem}.json", tmp / f"{stem}.json"
            if not ost_dockq.invoke(small_model, small_ref, staged,
                                    chain_map=[f"{ref}:{chain}" for ref, chain in mapping.items()]):
                raise ValueError(f"Pinned OST scoring failed for {pdb}/{seed}/{pose}/{interface}")
            doc = json.loads(staged.read_text())
            result = ost_dockq.interface(ost_dockq.parse(staged), *mapping)
            if (doc.get("chain_mapping") != mapping or result is None
                    or set(result["model_chains"]) != set(pair) or not 0 <= result["dockq"] <= 1):
                raise ValueError(f"OST returned a different mapping for {pdb}/{seed}/{pose}/{interface}")
            os.replace(staged, raw)
            resolved[pdb, seed, pose, interface] = dict(
                dockq=result["dockq"], dockq_chains="+".join(pair), dockq_chains_known="1",
                dockq_source=str(raw), iptm=iptm, iptm_chains="+".join(pair), iptm_mean="",
                iptm_source=str(iptm_path), iptm_status="verified_sequence_pinned")
            write_json(folder / f"{stem}_verified.json",
                       dict(mapping=mapping, previous=previous,
                            scores=resolved[pdb, seed, pose, interface]))
    return resolved


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "repair"))
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--matrix-work-dir", type=Path, default=WORK)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    allowed = sorted(os.sched_getaffinity(0))
    os.environ.setdefault("OST_TASKSET", ",".join(map(str, allowed[:args.workers])))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source_hash = digest(args.input)
    repairs = audit(args.input)
    units = defaultdict(dict)
    for row in csv_rows(args.input):
        pdb, seed, pose, interface = row_key(row)
        mapping = repairs.get((pdb, interface, row["dockq_chains"]))
        if mapping:
            previous = {field: row[field] for field in ("dockq", "iptm", "dockq_chains", "dockq_source")}
            units[pdb, seed][pose, interface] = mapping, previous
    count = sum(map(len, units.values()))
    print(f"{count} rows have contradicted pairs across {len(repairs)} chain-pair assignments",
          flush=True)
    if args.stage == "audit":
        if repairs:
            for (pdb, interface, saved), mapping in sorted(repairs.items()):
                print(f"{pdb} {interface}: {saved} → {mapping}")
        return

    if args.output is None or args.work_dir is None or args.workers < 1:
        parser.error("repair requires --output, --work-dir and a positive --workers")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    if not repairs:
        raise SystemExit("The requested input already passes the sequence audit")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    patch = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        def rescore(unit):
            return score_unit(unit, args.work_dir, args.matrix_work_dir)

        for i, batch in enumerate(pool.map(rescore, units.items()), 1):
            patch.update(batch)
            if i % 20 == 0:
                print(f"{i}/{len(units)} blueprints rescored", flush=True)
    if len(patch) != count or digest(args.input) != source_hash:
        raise ValueError("Input or planned repair coverage changed")

    tmp = args.output.with_suffix(".tmp")
    with args.input.open(newline="") as src, tmp.open("x", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, reader.fieldnames)
        writer.writeheader()
        for row in reader:
            row.update(patch.get(row_key(row), {}))
            writer.writerow(row)
    if digest(args.input) != source_hash:
        raise ValueError("Input changed during write")
    os.replace(tmp, args.output)
    print(f"Rescored {len(patch)} DockQ values and matched ipTM cells: {args.output}", flush=True)


if __name__ == "__main__":
    main()
