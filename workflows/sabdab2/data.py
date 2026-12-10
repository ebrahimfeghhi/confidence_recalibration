"""Prepare reference atoms and read bounded crops from the SAbDab2 seed cache."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import permutations, product
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from tempfile import NamedTemporaryFile
import zipfile

import gemmi
import numpy as np
import torch
from scipy.spatial import cKDTree


SEEDS = tuple(range(500000, 500005))
POSES = 30
LABEL_VERSION = 2
MODEL_HEAD_FIELDS = ("asym_id", "has_frame", "atom_to_token_idx", "atom_to_tokatom_idx",
                     "distogram_rep_atom_mask", "is_ligand")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def checked_model_input(path, input_id, input_sha256):
    job, = json.loads(path.read_text())
    payload = json.dumps(job["sequences"], sort_keys=True, separators=(",", ":")).encode("ascii")
    if job["name"] != input_id or hashlib.sha256(payload).hexdigest() != input_sha256:
        raise ValueError(f"Model input changed after the fold plan was created: {input_id}")
    return job


def atomic_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        temp = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def dataset_paths(release):
    prep = release / "fold_preflight"
    return prep / "msa_only_jobs", prep / "train_generation"


def inventories(release):
    jobs, generation = dataset_paths(release)
    records = {r["instance"]: r for r in read_csv(jobs / "instances.csv") if r["split"] == "train"}
    roles = defaultdict(dict)
    for row in read_csv(jobs / "chain_roles.csv"):
        name = row["instance"]
        if name in records:
            if row["input_id"] != records[name]["input_id"]:
                raise ValueError(f"Model input/chain inventory disagree for {name}")
            roles[name][row["reference_label_chain"]] = (row["model_chain"], row["role"])
    plan = {}
    with (generation / "train_plan.jsonl").open() as lines:
        for line in lines:
            entry = json.loads(line)
            plan[entry["input_id"]] = entry
    if {name for entry in plan.values() for name in entry["instances"]} != records.keys():
        raise ValueError("Generation and training manifests cover different instances")
    return records, roles, plan


def atomic_observations(file):
    block = gemmi.cif.read(str(file)).sole_block()
    columns = ("label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id", "label_alt_id",
               "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "pdbx_PDB_model_num")
    observations = defaultdict(list)
    atoms = block.find("_atom_site.", columns)
    if not len(atoms):
        raise ValueError(f"No atom records in {file}")
    model_number = atoms[0][-1]
    for row in atoms:
        chain, pos, residue, atom, alt, x, y, z, occupancy, model = tuple(row)
        if model != model_number or pos in {".", "?"}:
            continue
        occ = float(occupancy) if occupancy not in {".", "?"} else 1.0
        if occ > 0:
            coordinates = tuple(map(float, (x, y, z)))
            if not np.isfinite(coordinates).all():
                raise ValueError(f"Nonfinite observed coordinates in {file}")
            observations[gemmi.cif.as_string(chain), int(pos)].append(
                (gemmi.cif.as_string(residue), gemmi.cif.as_string(atom), alt, occ, coordinates))
    return block, observations


def one_letter(residue):
    letter = gemmi.find_tabulated_residue(residue).one_letter_code.upper()
    return letter if letter in "ACDEFGHIKLMNPQRSTVWY" else "X"


def observed_atoms(rows):
    known = {residue for residue, _, _, _, _ in rows}
    if len(known) > 1:
        # A microheterogeneous residue has multiple alternatives. Keep the
        # most occupied residue/altloc together instead of mixing side chains.
        totals = defaultdict(float)
        for residue, _, alt, occupancy, _ in rows:
            totals[residue, alt] += occupancy
        residue = max(totals, key=lambda key: (totals[key], key[1] == "A"))[0]
        rows = [row for row in rows if row[0] == residue]
    alternatives = defaultdict(float)
    for _, _, alt, occupancy, _ in rows:
        if alt not in {".", "?"}:
            alternatives[alt] += occupancy
    chosen = max(alternatives, key=lambda alt: (alternatives[alt], alt == "A"), default=".")
    result = {}
    for residue, atom, alt, occupancy, coordinates in rows:
        if alt in {".", "?", chosen}:
            if atom not in result or occupancy > result[atom][0]:
                result[atom] = occupancy, coordinates
    return one_letter(rows[0][0]), {name: xyz for name, (_, xyz) in result.items()}


def align_positions(block, chain, observed, model_sequence):
    compatible = lambda a, b: a == b or "X" in (a, b)
    if all(1 <= pos <= len(model_sequence) and compatible(letter, model_sequence[pos - 1])
           for pos, (letter, _) in observed.items()):
        return {pos: pos for pos in observed}
    from Bio.Align import PairwiseAligner

    entities = {gemmi.cif.as_string(row[0]): row[1]
                for row in block.find("_struct_asym.", ["id", "entity_id"])}
    entity = entities[chain]
    declared = {int(n): one_letter(mon) for ent, n, mon in
                block.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]) if ent == entity}
    if not declared:
        for ent, raw in block.find("_entity_poly.", ["entity_id", "pdbx_seq_one_letter_code"]):
            if ent == entity:
                letters = re.sub(r"\s+", "", gemmi.cif.as_string(raw)).upper()
                letters = re.sub(r"\(([A-Z0-9]+)\)", lambda match: one_letter(match[1]), letters)
                if letters and letters.isalpha():
                    declared = dict(enumerate(letters, 1))
                break
    if declared and observed.keys() <= declared.keys():
        positions = sorted(declared)
        sequence = "".join(declared[pos] for pos in positions)
        offset = sequence.find(model_sequence)
        if offset >= 0 and sequence.find(model_sequence, offset + 1) < 0:
            contained = {pos: i - offset + 1 for i, pos in enumerate(positions)
                         if offset <= i < offset + len(model_sequence) and pos in observed
                         and compatible(observed[pos][0], model_sequence[i - offset])}
            if contained:
                return contained
    else:
        positions = list(range(min(observed), max(observed) + 1))
        sequence = "".join(observed[pos][0] if pos in observed else "X" for pos in positions)
    aligner = PairwiseAligner(mode="global", match_score=3, mismatch_score=-4,
                             open_gap_score=-9, extend_gap_score=-0.1, wildcard="X")
    alignments = iter(aligner.align(sequence, model_sequence))

    def mapping(alignment):
        matches = {}
        for (a, b), (c, d) in zip(*alignment.aligned, strict=True):
            for i, j in zip(range(a, b), range(c, d), strict=True):
                pos = positions[i]
                if pos in observed and compatible(observed[pos][0], model_sequence[j]):
                    matches[pos] = j + 1
        return matches

    first = mapping(next(alignments))
    stable = set(first.items())
    # Only supervise residues with the same placement across optimal alignments.
    for index, alternative in enumerate(alignments, 1):
        stable.intersection_update(mapping(alternative).items())
        if index >= 128:
            position_index = {pos: i for i, pos in enumerate(positions)}
            # For a highly repetitive alignment, keep only positions anchored
            # by a unique, exactly matching sequence window.
            anchored = set()
            for pos, target in stable:
                i, j = position_index[pos], target - 1
                width = min(i, j, len(sequence) - i - 1, len(model_sequence) - j - 1, 8)
                if width >= 3:
                    motif = sequence[i-width:i+width+1]
                    if ("X" not in motif and motif == model_sequence[j-width:j+width+1]
                            and model_sequence.find(motif) == model_sequence.rfind(motif) == j-width
                            and sequence.find(motif) == sequence.rfind(motif) == i-width):
                        anchored.add((pos, target))
            stable = anchored
            break
    if not stable:
        raise ValueError(f"No resolved residues align to reference chain {chain}")
    return dict(stable)


def prepare_input(task):
    entry, references, roles, output = task
    from protenix.data.inference.json_to_feature import SampleDictToFeatures

    input_id = entry["input_id"]
    job = checked_model_input(Path(entry["job"]), input_id, entry["input_sha256"])
    native, atoms, _tokens = SampleDictToFeatures(job).get_feature_dict()
    arrays = {k: np.asarray(native[k]) for k in
              ("frame_atom_index", "has_frame", "pae_rep_atom_mask", "atom_to_token_idx",
               "atom_to_tokatom_idx", "asym_id", "is_ligand")}
    arrays["distogram_rep_atom_mask"] = np.asarray(atoms.distogram_rep_atom_mask, dtype=np.int64)
    keys = np.column_stack((atoms.chain_id, atoms.res_id, atoms.res_name, atoms.atom_name))
    arrays["atom_keys"] = keys
    arrays["input_sha256"] = np.asarray(entry["input_sha256"])
    expected = {s["proteinChain"]["id"][0]: s["proteinChain"]["sequence"] for s in job["sequences"]}
    if set(keys[:, 0]) != expected.keys():
        raise ValueError(f"Unexpected generated chain IDs for {input_id}")
    atomic_npz(output / "inputs" / f"{input_id}.npz", **arrays)
    for ref in references:
        instance = ref["instance"]
        file = Path(ref["scoring_reference_cif"])
        block, observations = atomic_observations(file)
        chain_roles = roles[instance]
        coords = np.zeros((len(atoms), 3), dtype=np.float32)
        mask = np.zeros(len(atoms), dtype=bool)
        for ref_chain, (model_chain, _) in chain_roles.items():
            observed = {pos: observed_atoms(vals) for (chain, pos), vals in observations.items()
                        if chain == ref_chain}
            if not observed:
                continue
            indices = align_positions(block, ref_chain, observed, expected[model_chain])
            native_atoms = {(at_res, atom): xyz for pos, at_res in indices.items()
                            for atom, xyz in observed[pos][1].items()}
            for idx in np.flatnonzero(keys[:, 0] == model_chain):
                xyz = native_atoms.get((int(keys[idx, 1]), keys[idx, 3]))
                if xyz is not None:
                    coords[idx] = xyz
                    mask[idx] = True
        if not mask[arrays["pae_rep_atom_mask"].astype(bool)].any():
            raise ValueError(f"No usable reference coordinates for {instance}")
        atomic_npz(output / "references" / f"{instance}.npz", coords=coords, mask=mask,
                   input_sha256=np.asarray(entry["input_sha256"]), version=np.asarray(LABEL_VERSION))
    return input_id, len(references)


def prepare_labels(release, output, workers):
    records, roles, plans = inventories(release)
    tasks = [
        (plan, [records[name] for name in plan["instances"]],
         {name: roles[name] for name in plan["instances"]}, output)
        for plan in plans.values() if not all(
            (output / "references" / f"{name}.npz").is_file() for name in plan["instances"]
        ) or not (output / "inputs" / f'{plan["input_id"]}.npz').is_file()
    ]
    bad = {}
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Bound the number of Python objects waiting to serialize to worker processes.
        for offset in range(0, len(tasks), 2 * workers):
            batch = tasks[offset:offset + 2 * workers]
            futures = [pool.submit(prepare_input, task) for task in batch]
            for task, future in zip(batch, futures, strict=True):
                try:
                    _, added = future.result()
                    count += added
                except Exception as exc:
                    bad[task[0]["input_id"]] = str(exc)
                    print(f'Label preflight failed for {task[0]["input_id"]}: {exc}', flush=True)
            if offset % (20 * workers) == 0:
                print(f"Prepared {count} reference labels, {len(bad)} inputs needing repair", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "label_preflight_failures.json").write_text(json.dumps(bad, indent=2) + "\n")
    print(f"Prepared {count} reference labels, {len(bad)} inputs needing repair", flush=True)
    return not bad


def npy_memmap(path, key):
    """Map one stored array in a restored NPZ without copying the pair tensor."""
    try:
        with zipfile.ZipFile(path) as zf:
            info = zf.getinfo(key + ".npy")
        if info.compress_type != zipfile.ZIP_STORED:
            return None
        total = os.path.getsize(path)
        with open(path, "rb") as fh:
            fh.seek(info.header_offset)
            hdr = fh.read(30)
            if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
                return None
            n_name, n_extra = struct.unpack("<HH", hdr[26:30])
            data0 = info.header_offset + 30 + n_name + n_extra
            fh.seek(data0)
            ver = np.lib.format.read_magic(fh)
            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}.get(tuple(ver))
            if reader is None:
                return None
            shape, fortran, dtype = reader(fh)
            off = fh.tell()
        if fortran or dtype.hasobject:
            return None
        n = 1
        for d in shape:
            n *= int(d)
        if n == 0 or off + n * dtype.itemsize > total:
            return None
        if (off - data0) + n * dtype.itemsize != info.file_size:
            return None
        return np.memmap(path, dtype=dtype, mode="c", offset=off, shape=tuple(shape))
    except Exception:
        # The caller rejects malformed, unsupported, or incomplete stored members.
        return None

def decode_bundle(generation, bundle):
    receipt = json.loads((bundle / "verified.json").read_text())
    # Linux closes this anonymous buffer when the cropped tensors are ready.
    # There is no persistent uncompressed cache or scratch filesystem copy.
    decoded = os.fdopen(os.memfd_create("sabdab2-unit"), "w+b")
    try:
        with subprocess.Popen(["zstd", "-qdc", str(bundle / "trunk.npz.shuffle.zst")],
                              stdout=subprocess.PIPE) as compressor:
            try:
                subprocess.run([str(generation / "trunk_archive_shuffle"), "decode"],
                               stdin=compressor.stdout, stdout=decoded, check=True)
            finally:
                compressor.stdout.close()
            if compressor.wait():
                raise RuntimeError(f"Compressed seed archive is invalid: {bundle.name}")
        if decoded.tell() != receipt["trunk_raw_bytes"]:
            raise ValueError(f"Restored trunk size differs for {bundle.name}")
        decoded.seek(0)
        if hashlib.file_digest(decoded, "sha256").hexdigest() != receipt["trunk_raw_sha256"]:
            raise ValueError(f"Restored trunk digest differs for {bundle.name}")
        decoded.seek(0)
        return decoded, receipt
    except BaseException:
        decoded.close()
        raise


def published_coverage(generation):
    coverage = defaultdict(int)
    with (generation / "sabdab2_train_interface_scores.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            coverage[row["instance"], int(row["seed"])] += 1
    return coverage


def freeze_manifest(release, labels, val_pdbs, output, max_train_tokens=None, native_contact_only=False):
    records, roles, plan = inventories(release)
    _, generation = dataset_paths(release)
    scope = generation / "run_scope.json"
    run_limit = json.loads(scope.read_text())["max_input_tokens"] if scope.is_file() else None
    run_over_cap = set()
    if run_limit is not None:
        run_over_cap = {name for name, row in records.items() if plan[row["input_id"]]["tokens"] > run_limit}
        records = {name: row for name, row in records.items() if name not in run_over_cap}
    picked = set(val_pdbs)
    eligible = {row["pdb_id"] for row in records.values()}
    if not picked or not picked <= eligible:
        raise ValueError(f"Choose validation PDB IDs from SAbDab2 train within the run scope: {sorted(picked - eligible)}")
    if max_train_tokens is not None and max_train_tokens < 1:
        raise ValueError("The training token limit must be positive")
    val_inputs = {row["input_id"] for row in records.values() if row["pdb_id"] in picked}
    units = defaultdict(list)
    excluded = []
    over_cap = []
    no_contact = []
    pending_native = []
    for name, row in records.items():
        split = "val" if row["pdb_id"] in picked else "train"
        if split == "train":
            if row["input_id"] in val_inputs:
                excluded.append(name)
                continue
            if max_train_tokens is not None and plan[row["input_id"]]["tokens"] > max_train_tokens:
                over_cap.append(name)
                continue
            if native_contact_only:
                cache = generation / "native_contacts" / f"{name}.json"
                if not cache.is_file():
                    pending_native.append(name)
                    continue
                native = json.loads(cache.read_text())
                reference = Path(row["scoring_reference_cif"])
                version = reference.stat()
                if native["reference"] != [str(reference), version.st_size, version.st_mtime_ns]:
                    pending_native.append(name)
                    continue
                antigen = {chain for chain, (_, role) in roles[name].items() if role == "antigen"}
                antibody = roles[name].keys() - antigen
                if not any((a in antigen and b in antibody) or (b in antigen and a in antibody)
                           for a, b in native["interfaces"]):
                    no_contact.append(name)
                    continue
        for seed in SEEDS:
            units[split, row["input_id"], seed].append(name)
    if pending_native:
        raise ValueError(f"{len(pending_native)} training examples await native-contact checks")
    coverage = published_coverage(generation)
    pending = []
    groups = []
    for (split, ident, seed), names in sorted(units.items()):
        bundle = generation / "cache" / f"{ident}-s{seed}"
        score_file = bundle / "interface_scores.csv"
        missing = [name for name in names if not (labels / "references" / f"{name}.npz").is_file()
                   or coverage[name, seed] != POSES * pair_count(roles[name])]
        if missing or not score_file.is_file() or not (labels / "inputs" / f"{ident}.npz").is_file():
            pending.append((ident, seed))
            continue
        digest = hashlib.sha256(score_file.read_bytes()).hexdigest()
        # Large alias families may span several updates, but a task still reads
        # the shared compressed trunk only once for all of its reference examples.
        for start in range(0, len(names), 10):
            groups.append({"split": split, "input_id": ident, "seed": seed,
                           "instances": names[start:start + 10], "score_sha256": digest})
    if pending:
        raise ValueError(f"{len(pending)}/{len(units)} seed groups await folds, labels, or published scores")
    if not any(group["split"] == "train" for group in groups):
        raise ValueError("No training examples remain after excluding validation aliases")
    summary = {"release": str(release), "labels": str(labels), "val_pdbs": sorted(picked),
               "train_aliases_excluded": sorted(excluded),
               "run_max_input_tokens": run_limit, "run_examples_over_cap": sorted(run_over_cap),
               "max_train_tokens": max_train_tokens, "train_examples_over_cap": sorted(over_cap),
               "native_contact_only": native_contact_only,
               "train_examples_without_native_contact": sorted(no_contact), "groups": groups}
    with NamedTemporaryFile("w", dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(summary, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(temp, output)
        finally:
            temp.unlink(missing_ok=True)
    return summary


def pair_count(roles):
    antigen = sum(role == "antigen" for _, role in roles.values())
    return antigen * (len(roles) - antigen)


def pose_permutations(keys, candidates, roles, rows):
    """Return a full atom reindexing for each verified pose-specific mapping."""
    expected = {ref: model for ref, (model, _) in roles.items()}
    groups = defaultdict(list)
    for entry in candidates:
        chain = entry["proteinChain"]
        model, = chain["id"]
        groups[chain["sequence"]].append(model)
    repeated = [group for group in groups.values() if len(group) > 1]
    possibilities = []
    for orders in product(*(permutations(group) for group in repeated)):
        swaps = {a: b for group, perm in zip(repeated, orders, strict=True)
                 for a, b in zip(group, perm, strict=True)}
        possibilities.append({ref: swaps.get(model, model) for ref, model in expected.items()})
    forced = defaultdict(dict)
    for row in rows:
        if row["status"] != "scored":
            continue
        update = forced[int(row["sample_id"])]
        for suffix in ("1", "2"):
            ref = row[f"ref_chain{suffix}"]
            model = row[f"model_chain{suffix}"]
            if update.setdefault(ref, model) != model:
                raise ValueError(f"Inconsistent score mapping for {row['instance']}")
    reverse = {tuple(key): i for i, key in enumerate(keys.tolist())}
    if len(reverse) != len(keys):
        raise ValueError("The generated input contains duplicate atom identities")
    cached = {}
    for sample in range(POSES):
        matches = [mapping for mapping in possibilities if all(
            mapping.get(ref) == model for ref, model in forced[sample].items()
        )]
        if not matches:
            raise ValueError("Published score mapping is incompatible with the model input sequences")
        mapping = matches[0]
        atom_order = tuple(sorted((model, expected[ref]) for ref, model in mapping.items()))
        if atom_order not in cached:
            swap = dict(atom_order)
            order = [reverse[(swap[chain], res, comp, atom)] for chain, res, comp, atom in keys]
            cached[atom_order] = np.asarray(order, dtype=np.int64)
        yield cached[atom_order]


def crop_indices(atoms, token_rep, coords, mask, roles, size, key):
    total = len(atoms["asym_id"])
    if size is None or total <= size:
        return np.arange(total)
    residue_xyz = coords[token_rep]
    resolved = mask[token_rep]
    antigen = {model for model, role in roles.values() if role == "antigen"}
    model_chain = atoms["atom_keys"][token_rep, 0]
    antigen_token = np.isin(model_chain, list(antigen))
    first = np.flatnonzero(resolved & ~antigen_token)
    second = np.flatnonzero(resolved & antigen_token)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little"))
    if len(first) and len(second):
        distances, partners = cKDTree(residue_xyz[second]).query(residue_xyz[first])
        candidates = np.flatnonzero(distances <= 10)
        position = rng.choice(candidates) if len(candidates) else int(np.argmin(distances))
        anchors = residue_xyz[[first[position], second[partners[position]]]]
    else:
        anchors = residue_xyz[[rng.choice(np.flatnonzero(resolved))]]
    score = np.min(np.linalg.norm(residue_xyz[:, None, :] - anchors[None, :, :], axis=-1), axis=1)
    score[~resolved] = np.inf
    return np.sort(np.argsort(score, kind="stable")[:size])


def feature_crop(z, native, pair, keep):
    atom_index = np.flatnonzero(np.isin(native["atom_to_token_idx"], keep))
    token_map = np.full(len(native["asym_id"]), -1, dtype=np.int64)
    token_map[keep] = np.arange(len(keep))
    atom_map = np.full(len(native["atom_to_token_idx"]), -1, dtype=np.int64)
    atom_map[atom_index] = np.arange(len(atom_index))
    frames = atom_map[native["frame_atom_index"][keep]]
    has_frame = native["has_frame"][keep].astype(bool) & (frames >= 0).all(axis=-1)
    frames[~has_frame] = 0
    features = {
        "atom_to_token_idx": token_map[native["atom_to_token_idx"][atom_index]],
        "asym_id": native["asym_id"][keep], "has_frame": has_frame,
        **{name: native[name][atom_index] for name in
           ("atom_to_tokatom_idx", "distogram_rep_atom_mask", "is_ligand")},
    }
    get = lambda array: torch.from_numpy(np.ascontiguousarray(array))
    return {
        "features": {k: get(v) for k, v in features.items()},
        "s_inputs": get(z["ci_s_inputs"][keep]).float(),
        "single": get(z["ci_s_trunk_f32"][keep]).float(),
        "pair": get(pair if len(keep) == pair.shape[0] else pair[np.ix_(keep, keep)]).view(torch.bfloat16),
        "positions": get(z["ci_coordinate"][:, atom_index]).float(),
        "frames": get(frames),
        "pae_rep": get(native["pae_rep_atom_mask"][atom_index]).bool(),
    }, atom_index


def load_batch(release, labels, roles, group, epoch, crop_size):
    jobs, generation = dataset_paths(release)
    ident = group["input_id"]
    seed = group["seed"]
    bundle = generation / "cache" / f"{ident}-s{seed}"
    score = (bundle / "interface_scores.csv").read_bytes()
    if hashlib.sha256(score).hexdigest() != group["score_sha256"]:
        raise ValueError(f"Interface scores changed after the run manifest was frozen for {bundle.name}")
    by_instance = defaultdict(list)
    for row in csv.DictReader(score.decode().splitlines()):
        by_instance[row["instance"]].append(row)
    file, receipt = decode_bundle(generation, bundle)
    result = []
    with file, np.load(file, allow_pickle=False) as trunk, np.load(
        labels / "inputs" / f"{ident}.npz", allow_pickle=False
    ) as source:
        native = {name: source[name] for name in source.files}
        if (receipt["seed"] != seed or receipt["input_id"] != ident or receipt["poses"] != POSES
                or str(native["input_sha256"]) != receipt["input_sha256"]):
            raise ValueError(f"Input label provenance differs from the fold {bundle.name}")
        job = checked_model_input(jobs / "protenix" / f"{ident}-final-updated.json", ident,
                                  receipt["input_sha256"])
        for name in MODEL_HEAD_FIELDS:
            if not np.array_equal(native[name].reshape(-1), trunk[f"ci_feat_{name}"].reshape(-1)):
                raise ValueError(f"Feature order changed since folding: {ident}/{name}")
        if trunk["ci_coordinate"].shape != (POSES, len(native["atom_keys"]), 3):
            raise ValueError(f"Expected all 30 poses in native atom order at {bundle.name}")
        pair = npy_memmap(f"/proc/self/fd/{file.fileno()}", "z_trunk")
        if pair is None or pair.dtype != np.uint16:
            raise ValueError(f"Expected a stored BF16 pair tensor in {bundle.name}")
        token_rep = np.flatnonzero(native["pae_rep_atom_mask"])
        if not np.array_equal(native["atom_to_token_idx"][token_rep], np.arange(len(native["asym_id"]))):
            raise ValueError(f"PAE representative atoms are out of order for {ident}")
        compact = {name: trunk[name] for name in ("ci_s_inputs", "ci_s_trunk_f32", "ci_coordinate")}
        axes = dict(zip(native["atom_keys"][token_rep, 0], native["asym_id"], strict=True))
        for instance in group["instances"]:
            with np.load(labels / "references" / f"{instance}.npz", allow_pickle=False) as label:
                coords, mask = label["coords"], label["mask"]
                if int(label["version"]) != LABEL_VERSION or str(label["input_sha256"]) != receipt["input_sha256"]:
                    raise ValueError(f"Reference labels belong to a different fold: {instance}")
            keep = crop_indices(native, token_rep, coords, mask, roles[instance], crop_size,
                                f"{instance}/{epoch}/interface-crop")
            batch, atoms = feature_crop(compact, native, pair, keep)
            permutations = np.stack([indices[atoms] for indices in pose_permutations(
                native["atom_keys"], job["sequences"], roles[instance], by_instance[instance]
            )])
            batch.update({"instance": instance, "seed": seed, "scores": by_instance[instance],
                          "chain_axes": axes,
                          "true_coordinate": torch.from_numpy(coords[permutations]),
                          "coordinate_mask": torch.from_numpy(mask[permutations])})
            valid_frame = batch["coordinate_mask"][:, batch["frames"]].all(dim=-1)
            valid_frame &= batch["features"]["has_frame"].bool()
            valid_target = batch["coordinate_mask"][:, batch["pae_rep"]].any(dim=-1)
            if not (valid_frame.any(dim=-1) & valid_target).all():
                raise ValueError(f"A pose has no supervised PAE pairs in {instance}/{seed}")
            result.append(batch)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 5))
    args = parser.parse_args()
    torch.set_num_threads(1)
    raise SystemExit(0 if prepare_labels(args.release.resolve(), args.output.resolve(), args.workers) else 1)
