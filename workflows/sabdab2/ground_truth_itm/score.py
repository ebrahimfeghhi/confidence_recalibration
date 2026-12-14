"""Mean-, max-, and median-pooled ground-truth iTM from frozen SAbDab2 poses."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from time import monotonic

import gemmi
import numpy as np
import torch

SOURCE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("GT_ITM_RUN_DIR", SOURCE)).expanduser().resolve()
READY = Path(os.environ.get("SABDAB2_TRAIN_READY", SOURCE.parent)).expanduser().resolve()
WORKFLOW = Path(os.environ.get("SABDAB2_WORKFLOW", READY / "first-run-code/workflows/sabdab2")).expanduser().resolve()
sys.path.insert(0, str(WORKFLOW))
from data import checked_model_input, dataset_paths, inventories, pose_permutations, POSES
from protenix.model.loss import compute_alignment_error_squared
from protenix.model.sample_confidence import calculate_normalization, get_bin_centers
from train import PAELoss, confidence_config

POSE_IDS = set(range(POSES))
FIELDS = ("split", "input_id", "instance", "seed", "sample_id", "ref_chain1", "ref_chain2",
          "model_chain1", "model_chain2", "dockq", "iptm", "status", "mapping_method",
          "gt_itm_mean", "gt_itm_max", "gt_itm_median", "observed_pair_fraction", "gt_itm_status")
POOL_FIELDS = ("gt_itm_mean", "gt_itm_max", "gt_itm_median")


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, info):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def coordinate_array(payload, atom_index):
    atoms = gemmi.cif.read_string(payload.decode()).sole_block().find("_atom_site.", (
        "label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z"
    ))
    xyz = np.empty((len(atom_index), 3), dtype=np.float32)
    seen = set()
    for chain, pos, res, atom, x, y, z in atoms:
        key = (gemmi.cif.as_string(chain), int(pos), gemmi.cif.as_string(res), gemmi.cif.as_string(atom))
        index = atom_index[key]
        if index in seen:
            raise ValueError(f"Duplicate atom {key} in exported pose")
        seen.add(index)
        xyz[index] = (float(x), float(y), float(z))
    if len(seen) != len(atom_index) or not np.isfinite(xyz).all():
        raise ValueError(f"Exported pose contains {len(seen)}/{len(atom_index)} valid atom positions")
    return torch.from_numpy(xyz)


def positions(bundle, receipt, atom_index):
    path = bundle / "poses.tar.zst"
    if file_sha(path) != receipt["pose_archive_sha256"]:
        raise ValueError(f"Pose archive hash changed for {bundle.name}")
    metadata = json.loads((bundle / "trunk.json").read_text())
    names = {row["pose_cif"]: int(row["sample_id"]) for row in metadata["poses"]}
    if metadata["seed"] != receipt["seed"] or len(names) != POSES or set(names.values()) != POSE_IDS:
        raise ValueError(f"Pose index changed for {bundle.name}")
    output = {}
    with subprocess.Popen(["zstd", "-qdc", str(path)], stdout=subprocess.PIPE) as decoder:
        try:
            with tarfile.open(fileobj=decoder.stdout, mode="r|") as archive:
                for entry in archive:
                    if entry.name in names:
                        sample = names[entry.name]
                        if not entry.isfile() or sample in output:
                            raise ValueError(f"Invalid pose member {entry.name} in {bundle.name}")
                        with archive.extractfile(entry) as payload:
                            output[sample] = coordinate_array(payload.read(), atom_index)
            decoder.stdout.read()
        except BaseException:
            decoder.terminate()
            raise
        if decoder.wait() != 0 or output.keys() != POSE_IDS:
            raise ValueError(f"Incomplete pose archive for {bundle.name}")
    return output


@lru_cache(maxsize=2048)
def tm_weights(pair_tokens):
    scale = calculate_normalization(pair_tokens)
    return (1 + (BIN_CENTERS / scale).square()).reciprocal()


def directed_geometry(permutation, coords, mask, frame_atoms, token_atoms, frame_chain, other_chain):
    proposed_frames = frame_atoms[frame_chain]
    proposed_targets = token_atoms[other_chain]
    frames = proposed_frames[mask[permutation[proposed_frames]].all(axis=1)]
    targets = proposed_targets[mask[permutation[proposed_targets]]]
    return (frames, targets, coords[permutation[frames]], coords[permutation[targets]],
            len(proposed_frames) * len(proposed_targets))


def score_pose(pose, geometry, weights):
    observed = total = 0
    row_scores = []
    for frame_atoms, token_atoms, true_frames, true_tokens, possible in geometry:
        total += possible
        if not (len(frame_atoms) and len(token_atoms)):
            continue
        observed += len(frame_atoms) * len(token_atoms)
        errors = compute_alignment_error_squared(
            pose[token_atoms][None], true_tokens, pose[frame_atoms][None], true_frames,
        ).squeeze(0)
        # PAELoss counts how many squared boundaries are strictly below the error.
        bins = torch.bucketize(errors.contiguous(), BOUNDARIES).clamp_(1, N_BINS).sub_(1)
        row_scores.append(weights[bins].mean(dim=-1))
    coverage = observed / total if total else 0.0
    if not row_scores:
        return None, coverage
    rows = torch.cat(row_scores)
    values = (float(rows.mean()), float(rows.max()), float(torch.quantile(rows, .5)))
    if any(not 0 <= result <= 1 for result in values):
        raise ValueError(f"Invalid ground-truth iTM {values}")
    return values, coverage


def load_inputs(ident, receipt):
    with np.load(LABELS / "inputs" / f"{ident}.npz", allow_pickle=False) as source:
        native = {name:source[name] for name in (
            "atom_keys", "input_sha256", "pae_rep_atom_mask", "frame_atom_index", "has_frame", "asym_id",
            "atom_to_token_idx",
        )}
    if str(native["input_sha256"]) != receipt["input_sha256"]:
        raise ValueError(f"Native features differ from folded input {ident}")
    job = checked_model_input(JOBS / "protenix" / f"{ident}-final-updated.json", ident,
                              receipt["input_sha256"])
    return native, job["sequences"]


def calculate_bundle(group, native=None, model_input=None, validate=False):
    ident, seed = group["input_id"], group["seed"]
    bundle = GENERATION/"cache"/f"{ident}-s{seed}"
    receipt = json.loads((bundle/"verified.json").read_text())
    if receipt["input_id"] != ident or receipt["seed"] != seed or receipt["poses"] != POSES:
        raise ValueError(f"Unexpected seed or input for {bundle.name}")
    if native is None:
        native, model_input = load_inputs(ident, receipt)
    if str(native["input_sha256"]) != receipt["input_sha256"]:
        raise ValueError(f"Input differs across seeds for {ident}")
    source = (bundle/"interface_scores.csv").read_bytes()
    if hashlib.sha256(source).hexdigest() != group["score_sha256"]:
        raise ValueError(f"Interface scores changed after the manifest froze: {bundle.name}")
    by_reference = defaultdict(list)
    for row in csv.DictReader(source.decode().splitlines()):
        if row["instance"] in group["instances"]:
            if row["input_id"] != ident or int(row["seed"]) != seed:
                raise ValueError(f"Score row provenance differs for {bundle.name}")
            by_reference[row["instance"]].append(row)
    if by_reference.keys() != set(group["instances"]):
        raise ValueError(f"Reference coverage differs for {bundle.name}")

    atom_keys = native["atom_keys"]
    index = {(str(ch), int(res), str(comp), str(atom)): i for i,(ch,res,comp,atom) in enumerate(atom_keys)}
    if len(index) != len(atom_keys):
        raise ValueError(f"Duplicate model atom identities for {ident}")
    token_atoms = np.flatnonzero(native["pae_rep_atom_mask"])
    if not np.array_equal(native["atom_to_token_idx"][token_atoms], np.arange(len(token_atoms))):
        raise ValueError(f"Representative atoms are out of order for {ident}")
    frame_mask = native["has_frame"].astype(bool)
    frame_atoms = native["frame_atom_index"][frame_mask]
    atom_chains = atom_keys[token_atoms, 0]
    chips = {name:(atom_chains == name, (atom_chains == name)[frame_mask])
             for name in np.unique(atom_chains)}
    pose_bank = positions(bundle, receipt, index)

    if validate:
        from data import load_batch
        reference_batch, *_ = load_batch(RELEASE, LABELS, ROLES, group, 0, None)
        max_error = max(float((pose_bank[i] - reference_batch["positions"][i]).abs().max()) for i in POSE_IDS)
        if max_error > 0.00053:
            raise ValueError(f"Exported coordinate alignment differs from raw trunk for {bundle.name}: {max_error}")
        print(f"{bundle.name} coordinate agreement with trunk: max difference {max_error:.6f} Å", flush=True)

    for instance in group["instances"]:
        with np.load(LABELS/"references"/f"{instance}.npz", allow_pickle=False) as label:
            if str(label["input_sha256"]) != receipt["input_sha256"]:
                raise ValueError(f"Reference labels differ from {bundle.name}/{instance}")
            coords = torch.from_numpy(label["coords"])
            valid = label["mask"]
        rows = by_reference[instance]
        maps = tuple(pose_permutations(atom_keys, model_input, ROLES[instance], rows))
        geometry_by_map = {}
        seen = defaultdict(set)
        for row in rows:
            sample = int(row["sample_id"])
            ref_pair = row["ref_chain1"], row["ref_chain2"]
            if sample not in POSE_IDS or sample in seen[ref_pair]:
                raise ValueError(f"Duplicate or invalid pose row for {bundle.name}/{instance}/{ref_pair}")
            seen[ref_pair].add(sample)
            score, fraction = None, None
            status = row["status"]
            if status == "scored":
                left, right = row["model_chain1"], row["model_chain2"]
                if left == right:
                    raise ValueError(f"Invalid saved model chain pair in {bundle.name}/{instance}")
                permutation = maps[sample]
                mapping_key = id(permutation), left, right
                if mapping_key not in geometry_by_map:
                    lt, lf = chips[left]
                    rt, rf = chips[right]
                    geometry = [
                        directed_geometry(permutation, coords, valid, frame_atoms, token_atoms, lf, rt),
                        directed_geometry(permutation, coords, valid, frame_atoms, token_atoms, rf, lt),
                    ]
                    geometry_by_map[mapping_key] = geometry, tm_weights(int(lt.sum()+rt.sum()))
                score, fraction = score_pose(pose_bank[sample], *geometry_by_map[mapping_key])
                status = "scored" if score is not None else "no_observed_pairs"
                if validate and sample == 0 and instance == group["instances"][0] and score is not None:
                    check_dense(case=reference_batch, pose=pose_bank[sample], sample=sample, pair=(left,right),
                                score=score, coverage=fraction)
            elif status != "no_native_contact":
                raise ValueError(f"Unexpected interface status {status} in {bundle.name}")
            pooled = dict(zip(POOL_FIELDS, score if score is not None else (None,)*len(POOL_FIELDS), strict=True))
            yield {"split":group["split"], **row, **pooled,
                   "observed_pair_fraction":fraction, "gt_itm_status":status}
        if not seen or any(samples != POSE_IDS for samples in seen.values()):
            raise ValueError(f"Incomplete interface sample coverage in {bundle.name}/{instance}")


def check_dense(case, pose, sample, pair, score, coverage):
    asym = case["features"]["asym_id"]
    frames = case["features"]["has_frame"].bool()
    _, onehot, mask = OBJECTIVE.calculate_label(
        pose[None], case["true_coordinate"][sample], case["coordinate_mask"][sample],
        case["pae_rep"], case["frames"], frames)
    left, right = (asym == case["chain_axes"][name] for name in pair)
    cross = (left[frames,None] & right[None,:]) | (right[frames,None] & left[None,:])
    defined = cross & mask
    targets = defined.sum(-1)
    row_weights = tm_weights(int((left|right).sum()))[onehot[0].argmax(-1)]
    pooled = (row_weights * defined).sum(-1) / targets.clamp_min(1)
    rows = pooled[targets > 0].numpy()
    expected = float(rows.mean()), float(rows.max()), float(np.median(rows))
    if not np.allclose(expected, score, atol=2e-6, rtol=0) or abs(
        float(defined.sum()) / float(cross.sum()) - coverage
    ) > 1e-12:
        raise ValueError(f"Fast/direct iTM comparison failed for {case['instance']}/{pair}: {score}, {expected}")


def score_input(item):
    ident, groups = item
    split = groups[0]["split"]
    final = SHARDS / f"{ident}.csv.gz"
    done = SHARDS / f"{ident}.json"
    if final.is_file() and done.is_file():
        previous = json.loads(done.read_text())
        if previous["manifest"] != MANIFEST_SHA or previous["scorer"] != SCORER_SHA:
            raise ValueError(f"Saved shard belongs to another manifest or scorer: {ident}")
        return previous
    partial = final.with_suffix(".part")
    counts = defaultdict(int)
    rows = 0
    first = GENERATION/"cache"/f"{ident}-s{groups[0]['seed']}"
    native, model = load_inputs(ident, json.loads((first/"verified.json").read_text()))
    try:
        with gzip.open(partial, "wt", newline="", compresslevel=3) as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            for group in groups:
                for row in calculate_bundle(group, native, model):
                    writer.writerow(row)
                    counts[row["gt_itm_status"]] += 1
                    rows += 1
        partial.replace(final)
    finally:
        partial.unlink(missing_ok=True)
    result = {"manifest":MANIFEST_SHA, "scorer":SCORER_SHA, "input":ident, "split":split,
              "bundles":len(groups), "rows":rows, "counts":dict(counts)}
    write_json(done, result)
    return result


def run(workers, tasks, expected):
    failures = {}
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        requests = {pool.submit(score_input, task):task[0] for task in tasks}
        for completed, future in enumerate(as_completed(requests), 1):
            try:
                results.append(future.result())
            except Exception as exc:
                name = requests[future]
                failures[name] = f"{type(exc).__name__}: {exc}"
                print(f"{name}: {failures[name]}", flush=True)
            if completed % 25 == 0 or completed == len(tasks):
                print(f"Ground-truth iTM: {completed:,}/{len(tasks):,} inputs processed, "
                      f"{len(failures)} failures, {monotonic()-START:.0f}s", flush=True)
    if failures:
        write_json(WORK/"failures.json", failures)
        raise RuntimeError(f"{len(failures)} input(s) need attention. Successful shards are saved.")
    status = {split:defaultdict(int) for split in expected}
    for item in results:
        dst = status[item["split"]]
        dst["inputs"] += 1
        dst["bundles"] += item["bundles"]
        dst["rows"] += item["rows"]
        for key,value in item["counts"].items():
            dst[key] += value
    for split,(n_inputs,n_bundles) in expected.items():
        if (status[split]["inputs"], status[split]["bundles"]) != (n_inputs,n_bundles):
            raise ValueError(f"Coverage differs for {split}: {status[split]}")
    out = WORK/"sabdab2_ground_truth_itm_train_val.csv.gz"
    partial = out.with_suffix(".part")
    with gzip.open(partial, "wt", newline="", compresslevel=4) as destination:
        destination.write(",".join(FIELDS) + "\n")
        for item in sorted(results, key=lambda r:(r["split"],r["input"])):
            with gzip.open(SHARDS/f"{item['input']}.csv.gz", "rt", newline="") as source:
                if source.readline() != ",".join(FIELDS) + "\n":
                    raise ValueError("Ground-truth iTM CSV headers disagree")
                shutil.copyfileobj(source, destination)
    partial.replace(out)
    write_json(WORK/"coverage.json", {"manifest":MANIFEST_SHA,"scorer":SCORER_SHA,
                                     "file":str(out),"seconds":round(monotonic()-START),
                                     "splits":status})
    print((WORK/"coverage.json").read_text(), flush=True)


def main():
    global RELEASE, LABELS, JOBS, GENERATION, ROLES, OBJECTIVE, BOUNDARIES, BIN_CENTERS, N_BINS
    global START, MANIFEST_SHA, SCORER_SHA, SHARDS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12, choices=range(1,13))
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    START = monotonic()
    path = READY/"first-run/manifest.json"
    MANIFEST_SHA = file_sha(path)
    SCORER_SHA = file_sha(Path(__file__))
    WORK.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(path.read_bytes())
    RELEASE, LABELS = map(Path,(manifest["release"],manifest["labels"]))
    JOBS, GENERATION = dataset_paths(RELEASE)
    _, ROLES, plans = inventories(RELEASE)
    OBJECTIVE = PAELoss(**confidence_config(torch.device("cpu")).loss.pae)
    N_BINS = OBJECTIVE.no_bins
    BOUNDARIES = torch.linspace(OBJECTIVE.min_bin, OBJECTIVE.max_bin, N_BINS+1).square()
    BIN_CENTERS = get_bin_centers(OBJECTIVE.min_bin, OBJECTIVE.max_bin, N_BINS)
    groups = defaultdict(list)
    for group in manifest["groups"]:
        groups[group["input_id"]].append(group)
    split_sizes = {"train":(2135,10675), "val":(364,1820)}
    actual = defaultdict(lambda:[0,0])
    for ident,bundle_set in groups.items():
        split = bundle_set[0]["split"]
        if len({entry["split"] for entry in bundle_set}) != 1:
            raise ValueError(f"Input {ident} crosses Train/Val")
        if {entry["seed"] for entry in bundle_set} != set(range(500000,500005)) or len(bundle_set) != 5:
            raise ValueError(f"Input {ident} does not have its five expected seeds")
        actual[split][0] += 1
        actual[split][1] += len(bundle_set)
    if {split:tuple(count) for split,count in actual.items()} != split_sizes:
        raise ValueError(f"Unexpected frozen split counts: {actual}")
    if args.pilot:
        candidates = [g for g in manifest["groups"] if g["split"] in split_sizes and
                      g["seed"]==500000 and len(g["instances"])==1]
        for size in (260,540,1100,1700):
            group = min(candidates,key=lambda g:abs(plans[g["input_id"]]["tokens"]-size))
            t = monotonic()
            rows = list(calculate_bundle(group,validate=True))
            print(group["split"], group["instances"][0], plans[group["input_id"]]["tokens"],
                  len(rows), sum(row["gt_itm_status"]=="scored" for row in rows),
                  f"{monotonic()-t:.2f}s including raw-cache cross-check",flush=True)
        return
    from importlib.metadata import version
    import inspect
    provenance = {
        "manifest_sha256": MANIFEST_SHA,
        "scorer_sha256": SCORER_SHA,
        "runtime_files_sha256": {name: file_sha(WORKFLOW / name) for name in ("data.py", "train.py")},
        "protenix_loss_sha256": file_sha(Path(inspect.getfile(PAELoss))),
        "protenix_confidence_sha256": file_sha(Path(inspect.getfile(get_bin_centers))),
        "packages": {name: version(name) for name in ("torch", "gemmi", "numpy", "scipy", "pandas")},
        "pae_bins": {"minimum":OBJECTIVE.min_bin, "maximum":OBJECTIVE.max_bin, "count":N_BINS},
        "pose_coordinates": "frozen OpenStructure-scored mmCIF exports",
        "poolings": list(POOL_FIELDS),
        "workers": args.workers,
        "counts": split_sizes,
    }
    write_json(WORK/"provenance.json", provenance)
    SHARDS = WORK/"shards"
    SHARDS.mkdir(exist_ok=True)
    tasks = sorted(groups.items(), key=lambda item:(
        item[1][0]["split"]!="val", -plans[item[0]]["tokens"], item[0],
    ))
    run(args.workers,tasks,split_sizes)


if __name__ == "__main__":
    main()
