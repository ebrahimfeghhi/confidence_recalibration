"""Use native Protenix MSA features with the CUDA folder and pack a trainer cache."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import gemmi
import numpy as np
import torch

from protenix.data.inference.json_to_feature import SampleDictToFeatures
from protenix.data.msa.msa_featurizer import InferenceMSAFeaturizer


HEAD_FEATURES = (
    "distogram_rep_atom_mask", "atom_to_token_idx", "atom_to_tokatom_idx",
    "asym_id", "has_frame", "is_ligand",
)


def index_entries(folder):
    table = {}
    for line in (folder / "model.idx").read_text().splitlines():
        kind, name, *values = line.split()
        if name in table or kind not in {"m", "t", "i"}:
            raise ValueError(f"Unexpected CUDA feature index entry {line}")
        table[name] = (kind, *values)
    return table


def read_tensor(folder, table, name):
    kind, offset, count = table[name]
    dtype = {"t": "<f4", "i": "<i4"}[kind]
    return np.memmap(folder / "model.bin", mode="r", dtype=dtype,
                     offset=4 * int(offset), shape=(int(count),))


def cuda_profile(native_profile):
    if native_profile.shape[1] != 32 or np.any(native_profile[:, 21:31] != 0):
        raise ValueError("Expected the 32-channel Protenix profile for protein-only inputs.")
    profile = np.zeros((len(native_profile), 31), dtype="<f4")
    profile[:, :21] = native_profile[:, :21]
    profile[:, 21] = native_profile[:, 31]
    return profile


def inject_msa(folder, msa, restype, lengths):
    table = index_entries(folder)
    residues = read_tensor(folder, table, "batch.aatype")
    chain_lengths = read_tensor(folder, table, "batch.chainLengths")
    if not np.array_equal(residues, restype.argmax(axis=1)) or not np.array_equal(chain_lengths, lengths):
        raise ValueError("The CUDA and Protenix residue or chain order differs.")
    codes = np.asarray(msa["msa"], dtype="<i4")
    if codes.ndim != 2 or codes.shape[1] != len(residues) or not np.array_equal(codes[0], residues):
        raise ValueError("Native MSA columns do not match the CUDA residue IDs.")
    if np.any((codes < 0) | ((codes > 20) & (codes != 31))):
        raise ValueError("Unexpected residue code in a protein-only MSA.")
    deletions = np.asarray(msa["deletion_matrix"], dtype="<i4")
    mask = np.asarray(msa["msa_mask"], dtype="<i4")
    if deletions.shape != codes.shape or mask.shape != codes.shape or np.any(deletions < 0):
        raise ValueError("Unsupported MSA deletion or mask shape.")
    packed = np.where(codes == 31, 21, codes) | (deletions << 8) | (mask << 16)
    profile = cuda_profile(msa["profile"])
    replacements = {
        "batch.msaPacked": packed,
        "batch.profile": profile,
        "batch.deletionMean": np.asarray(msa["deletion_mean"], dtype="<f4"),
    }
    with (folder / "model.bin").open("ab") as stream:
        for name, array in replacements.items():
            kind = table[name][0]
            table[name] = (kind, str(stream.tell() // 4), str(array.size))
            array.tofile(stream)
    table["batch.sequences"] = ("m", str(len(codes)))
    table["batch.pairedRows"] = ("m", str(int(msa["prot_paired_num_alignments"])))
    (folder / "model.idx").write_text("".join(
        f"{parts[0]} {name} {' '.join(parts[1:])}\n" for name, parts in table.items()
    ))
    verified = index_entries(folder)
    unpacked = read_tensor(folder, verified, "batch.msaPacked").reshape(codes.shape)
    recovered = unpacked & 255
    if (
        not np.array_equal(np.where(recovered == 21, 31, recovered), codes)
        or not np.array_equal((unpacked >> 8) & 255, deletions)
        or not np.array_equal((unpacked >> 16) & 1, mask)
        or not np.array_equal(read_tensor(folder, verified, "batch.profile"), profile.ravel())
        or not np.array_equal(read_tensor(folder, verified, "batch.deletionMean"), replacements["batch.deletionMean"])
    ):
        raise ValueError("Native MSA features changed during the binary export.")


def prepare(job_path, output, featuriser, ccd, seed):
    job, = json.loads(job_path.read_text())
    chains = [entry["proteinChain"] for entry in job["sequences"]]
    if any(chain["count"] != 1 or len(chain["id"]) != 1 or chain.get("templatesPath") for chain in chains):
        raise ValueError("This adapter expects explicitly named protein chains and an MSA-only job.")
    ids = [chain["id"][0] for chain in chains]
    config = {
        "name": job["name"], "dialect": "alphafold3", "version": 3, "modelSeeds": [seed],
        "sequences": [{"protein": {"id": [identity], "sequence": chain["sequence"],
                                   "pairedMsa": "", "unpairedMsa": "", "templates": []}}
                      for identity, chain in zip(ids, chains, strict=True)],
    }
    data, atoms, tokens = SampleDictToFeatures(job).get_feature_dict()
    msa = InferenceMSAFeaturizer.make_msa_feature(
        job["sequences"], atoms, msa_pair_as_unpair=True, use_rna_msa=False
    )
    lengths = [len(chain["sequence"]) for chain in chains]
    if len(tokens) != sum(lengths):
        raise ValueError("Native features do not have one token per protein residue.")
    output.mkdir(parents=True)
    job_json = output / "cuda.json"
    job_json.write_text(json.dumps(config) + "\n")
    features = output / "features"
    subprocess.run([
        str(featuriser), str(features), "--no-weights", "--family=protenix2",
        f"--job={job_json}", f"--ccd={ccd}",
    ], check=True)
    restype = np.asarray(data["restype"], dtype="<f4")
    inject_msa(features, msa, restype, lengths)
    cached = {f"ci_feat_{key}": np.asarray(data[key]) for key in HEAD_FEATURES if key in data}
    cached["ci_feat_distogram_rep_atom_mask"] = np.asarray(atoms.distogram_rep_atom_mask, dtype=np.int64)
    if set(cached) != {f"ci_feat_{key}" for key in HEAD_FEATURES}:
        raise ValueError(f"The native head features are incomplete: {sorted(cached)}")
    np.savez(output / "native_head_features.npz", **cached,
             atom_ids=np.column_stack((atoms.chain_id, atoms.res_id, atoms.res_name, atoms.atom_name)),
             residue_type=restype, profile=msa["profile"],
             deletion_mean=np.asarray(msa["deletion_mean"], dtype="<f4"))
    report = {"seed": seed, "chain_ids": ids, "tokens": len(tokens), "atoms": len(atoms),
              "msa_rows": len(msa["msa"]), "paired_rows": int(msa["prot_paired_num_alignments"])}
    (output / "input_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def pose_atoms(file):
    block = gemmi.cif.read(str(file)).sole_block()
    columns = ["label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id",
               "Cartn_x", "Cartn_y", "Cartn_z"]
    rows = [tuple(row) for row in block.find("_atom_site.", columns)]
    names = [tuple(gemmi.cif.as_string(value) for value in row[:4]) for row in rows]
    return names, np.array([row[4:] for row in rows], dtype="<f4")


def read_poses(prefix, native_ids, token_chains, report, samples):
    coordinates, pose_rows = [], []
    expected = [tuple(row) for row in native_ids.tolist()]
    if len(set(expected)) != len(expected):
        raise ValueError("Native atom identities are ambiguous.")
    for i in range(samples):
        pose = prefix if samples == 1 else prefix.with_name(f"{prefix.stem}_sample{i}.cif")
        names, rounded = pose_atoms(pose)
        source = {name: k for k, name in enumerate(names)}
        if len(source) != len(names) or set(source) != set(expected):
            raise ValueError(f"Atom identity mismatch in sample {i}")
        full = np.load(pose.with_name(pose.stem + "_training_coordinates.npy"), allow_pickle=False)
        if full.shape != rounded.shape or not np.isfinite(full).all() or not np.allclose(full, rounded, atol=0.00055, rtol=0):
            raise ValueError(f"CIF coordinates disagree with the unrounded sample {i}")
        coordinates.append(full[[source[name] for name in expected]])
        confidences = pose.with_name(pose.stem + "_summary_confidences.json")
        summary = json.loads(confidences.read_text())
        matrix = np.asarray(summary["chain_pair_iptm"], dtype=float)
        if (
            summary["chain_ids"] != token_chains
            or summary["chain_pair_iptm_chain_ids"] != report["chain_ids"]
            or matrix.shape != (len(report["chain_ids"]),) * 2
        ):
            raise ValueError(f"Invalid chain-pair confidence axes in sample {i}")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Non-finite chain-pair confidence in sample {i}")
        pose_rows.append({"sample_id": i, "pose_cif": str(pose), "summary_confidences": str(confidences)})
    return np.stack(coordinates), pose_rows


def pack(prepared, prefix, output, samples, passes):
    report = json.loads((prepared / "input_report.json").read_text())
    n = report["tokens"]
    source = lambda suffix: prefix.with_name(prefix.stem + suffix + ".npy")
    with np.load(prepared / "native_head_features.npz", allow_pickle=False) as archive:
        native = {name: archive[name] for name in archive.files}
    deletion_mean = np.asarray(native["deletion_mean"], dtype="<f4")
    protein_features = np.load(source("_training_target_features"), allow_pickle=False)
    if protein_features.shape != (n, 447) or not np.isfinite(protein_features).all():
        raise ValueError("Invalid CUDA target features.")
    if (
        not np.array_equal(protein_features[:, :31], native["residue_type"][:, :31])
        or not np.array_equal(protein_features[:, 31:62], cuda_profile(native["profile"]))
        or not np.array_equal(protein_features[:, 62], deletion_mean)
    ):
        raise ValueError("The CUDA trunk did not see the verified native token and MSA inputs.")
    ci_s_inputs = np.concatenate((protein_features[:, 63:], native["residue_type"],
                                  native["profile"], deletion_mean[:, None]), axis=1)
    single = np.load(source("_single_embeddings"), allow_pickle=False)
    contact = np.load(source("_training_contact_probs"), allow_pickle=False)
    pair = np.load(source("_pair_embeddings"), mmap_mode="r", allow_pickle=False)
    if (
        pair.shape != (n, n, 256) or single.shape != (n, 384) or contact.shape != (n, n)
        or not np.isfinite(single).all() or not np.isfinite(contact).all()
    ):
        raise ValueError("Invalid CUDA trunk tensors.")
    asym = native["ci_feat_asym_id"].tolist()
    chain_ids = dict(zip(dict.fromkeys(asym), report["chain_ids"], strict=True))
    poses, pose_rows = read_poses(prefix, native["atom_ids"], [chain_ids[v] for v in asym], report, samples)
    fields = {key: value for key, value in native.items() if key.startswith("ci_feat_")}
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".cuda-cache-", dir=output.parent) as temp:
        pair_bf16 = np.lib.format.open_memmap(Path(temp) / "pair.npy", mode="w+", dtype="<u2", shape=pair.shape)
        for start in range(0, n, 16):
            tile = np.array(pair[start:start + 16])
            if not np.isfinite(tile).all():
                raise ValueError(f"Non-finite pair embedding at row {start}")
            pair_bf16[start:start + 16] = torch.from_numpy(tile).to(torch.bfloat16).view(torch.uint16).numpy()
        temporary = Path(temp) / "trunk.npz"
        np.savez(temporary, z_trunk=pair_bf16, ci_s_trunk_f32=single, ci_s_inputs=ci_s_inputs,
                 ci_coordinate=poses, ci_contact_probs=contact, ci_N_cycle=np.asarray(passes),
                 ci_z_dtype=np.asarray("torch.bfloat16"), ci_s_dtype=np.asarray("torch.float32"),
                 ci_s_inputs_dtype=np.asarray("torch.float32"), dtype=np.asarray("bf16"), **fields)
        temporary.rename(output)
    output.with_suffix(".json").write_text(json.dumps({**report, "poses": pose_rows}, indent=2) + "\n")
    print(f"{samples} poses verified and saved to {output}")


def fold(job, output, binary, bundle, ccd, seed, samples, passes, temp_root=Path("/var/tmp"),
         featuriser=None, gpu_memory_gb=None):
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(requested) != 1 or not requested[0] or requested[0] == "-1":
        raise ValueError("Set CUDA_VISIBLE_DEVICES to the single GPU assigned to this worker.")
    if output.exists() or samples < 1 or passes < 1 or seed < 0:
        raise ValueError("Expected a fresh output directory and valid seed, sample, and pass counts.")
    featuriser = featuriser or binary.parent / "cpp/featurise/af3-featurise"
    with TemporaryDirectory(prefix="sabdab2-fold-", dir=temp_root) as temp, TemporaryDirectory(
        prefix=".fold-output-", dir=output.parent
    ) as staging:
        scratch = Path(temp)
        inputs = scratch / "input"
        prepare(job, inputs, featuriser, ccd, seed)
        prefix = scratch / "pose.cif"
        published = Path(staging) / output.name
        published.mkdir()
        fold_log = published / "fold.log"
        inputs_for_gpu = [
                str(binary), str(inputs / "features"), f"--bundle={bundle}", "--family=protenix2",
                "--fast", f"--seed={seed}", f"--recycles={passes - 1}", "--steps=200",
                f"--samples={samples}", "--save-training-inputs", f"--out={prefix}",
        ]
        if gpu_memory_gb is not None:
            inputs_for_gpu.append(f"--memory={gpu_memory_gb}")
        with fold_log.open("w") as log:
            result = subprocess.run(inputs_for_gpu, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            with fold_log.open("rb") as log:
                log.seek(max(0, fold_log.stat().st_size - 4000))
                tail = log.read().decode(errors="replace")
            raise RuntimeError(f"CUDA folder exited with code {result.returncode}.\n{tail}")
        cache = published / "trunk.npz"
        pack(inputs, prefix, cache, samples, passes)
        sidecar = cache.with_suffix(".json")
        info = json.loads(sidecar.read_text())
        (published / "poses").mkdir()
        for pose in info["poses"]:
            for key in ("pose_cif", "summary_confidences"):
                file = Path(pose[key])
                shutil.copyfile(file, published / "poses" / file.name)
                pose[key] = str(output / "poses" / file.name)
        info["source_job"] = str(job)
        info["trunk_passes"] = passes
        info["featuriser"] = str(featuriser)
        sidecar.write_text(json.dumps(info, indent=2) + "\n")
        published.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    prep = commands.add_parser("prepare")
    for name in ("job", "output", "featuriser", "ccd"):
        prep.add_argument(name, type=Path)
    prep.add_argument("--seed", type=int, required=True)
    cache = commands.add_parser("pack")
    for name in ("prepared", "prefix", "output"):
        cache.add_argument(name, type=Path)
    cache.add_argument("--samples", type=int, required=True)
    cache.add_argument("--passes", type=int, required=True)
    full = commands.add_parser("fold", help="generate one independent CUDA trunk and all its poses")
    for name in ("job", "output", "binary", "bundle", "ccd"):
        full.add_argument(name, type=lambda value: Path(value).resolve())
    full.add_argument("--seed", type=int, required=True)
    full.add_argument("--samples", type=int, default=30)
    full.add_argument("--passes", type=int, default=10)
    full.add_argument("--temp-root", type=lambda value: Path(value).resolve(), default=Path("/var/tmp"))
    full.add_argument("--featuriser", type=lambda value: Path(value).resolve())
    full.add_argument("--gpu-memory-gb", type=int)
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.job, args.output, args.featuriser, args.ccd, args.seed)
    elif args.operation == "pack":
        pack(args.prepared, args.prefix, args.output, args.samples, args.passes)
    else:
        fold(args.job, args.output, args.binary, args.bundle, args.ccd, args.seed, args.samples, args.passes,
             args.temp_root, args.featuriser, args.gpu_memory_gb)
