"""Launch the cropped confidence-head experiments from the selected data checkout."""

import argparse
from collections import defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PHASES = HERE / "runtime/phases"
LOGGER = PHASES.parent / "run_logging"
sys.path[:0] = [str(HERE), str(PHASES)]
from diagnose import POSE_IDS
from recompute_results459_iptm import ASYM_MAP, EXTRAS, MANIFESTS, VERIFIED_SCORES, csv_rows

ORIGINAL_MANIFEST = MANIFESTS / "centred_pae_train80.csv"
MANIFEST = MANIFESTS / "centred_pae_train80_full_seeds.csv"
POOL = "training/fold/pool_centred_train80.csv"
CROP_POOL = "training/crop_pool_abag256"
SKIP = ("9mx1", "4zto", "9q5m")


def training_manifest(data, manifest, resume):
    if manifest is not None:
        return manifest.resolve(strict=True)
    if resume is None:
        return MANIFEST
    settings = resume.resolve(strict=True).with_name("args.json")
    if settings.is_file():
        recorded = json.loads(settings.read_text()).get("manifest_selection")
        if recorded:
            path = data / recorded
            if path.is_file():
                return path.resolve(strict=True)
            if path.name in {ORIGINAL_MANIFEST.name, MANIFEST.name}:
                return MANIFESTS / path.name
            raise FileNotFoundError(f"Resume manifest {path} is missing. Specify its copy with --manifest.")
    return ORIGINAL_MANIFEST


def ranking_inputs(data, manifest, scores, asym_map):
    import numpy as np
    from phase_k_preflight_cover import parse_seed_field
    from rank_loss import load_pose_quality

    seeds = {r["pdb"]: sorted(parse_seed_field(r["seeds"], r["pdb"]))
             for r in csv_rows(manifest) if r["pdb"] not in SKIP}
    pool = [r for r in csv_rows(data / POOL) if r["pdb"] in seeds]
    excluded = defaultdict(set)
    for row in csv_rows(scores):
        if row["iptm_status"] == "no_native_interface":
            excluded[row["interface"]].add((int(row["seed"]), int(row["pose"])))

    interfaces = defaultdict(set)
    selected_pool = []
    for row in pool:
        pdb = row["pdb"]
        interface = f'{pdb}_{row["chain1"]}{row["chain2"]}'
        if {(sd, pose) for sd in seeds[pdb] for pose in POSE_IDS} <= excluded[interface]:
            continue
        interfaces[pdb].add(interface)
        selected_pool.append(row)
    labels, pairs, _ = load_pose_quality(scores, asym_map, interfaces)

    allow = {}
    for pdb, ids in seeds.items():
        if not interfaces[pdb]:
            raise ValueError(f"{pdb} has no native reference interfaces to train ranking")
        for seed in ids:
            for interface in interfaces[pdb]:
                if set(labels.get((pdb, seed, interface), ())) != POSE_IDS:
                    raise ValueError(f"Incomplete DockQ for {pdb}/{seed}/{interface}")
        needed_chains = {axis for seed in ids for pose in POSE_IDS
                         for _, x, y in pairs[pdb, seed, pose] for axis in (x, y)}
        with np.load(data / CROP_POOL / f"{pdb}.npz") as crop:
            indices = crop["c0"]
            valid_indices = np.arange(indices.shape[1]) < crop["sizes"][:, None]
        with np.load(data / f"training/fold/trunks/{pdb}/free_{ids[0]}.npz") as trunk:
            asym = trunk["ci_feat_asym_id"][indices]
            frames = trunk["ci_feat_has_frame"][indices].astype(bool)
        ok = np.all([np.any((asym == chain) & frames & valid_indices, axis=1)
                     for chain in needed_chains], axis=0)
        if not np.any(ok):
            raise ValueError(f"{pdb} has no cached crop retaining every required chain")
        if not np.all(ok):
            allow[pdb] = np.flatnonzero(ok).tolist()

    pool_csv = io.StringIO()
    writer = csv.DictWriter(pool_csv, fieldnames=("pdb", "chain1", "chain2"))
    writer.writeheader()
    writer.writerows(selected_pool)
    print(f"Ranking preflight: {len(seeds)} structures, {len(selected_pool)} native interfaces, "
          f"{len(allow)} structures with crops restricted to retaining all scored chains")
    return pool_csv.getvalue(), allow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objective", choices=("pae", "ranking"))
    parser.add_argument("--data-root", required=True, type=Path, help="cached extra_training directory")
    parser.add_argument("--cards", required=True, help="comma-separated physical GPU indices")
    parser.add_argument("--manifest", type=Path,
                        help="default: all cached training seeds for a new run, or the resume manifest")
    parser.add_argument("--verified-scores", type=Path, default=VERIFIED_SCORES)
    parser.add_argument("--asym-map", type=Path, default=ASYM_MAP)
    parser.add_argument("--lambda", dest="weight", type=float, choices=(0, .1, 1), default=0)
    parser.add_argument("--rank-weight", type=float)
    parser.add_argument("--ranking-only", action="store_true",
                        help="set the PAE training weight to zero in the ranking experiment")
    parser.add_argument("--grad-norm-every", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--inputs-dir", type=Path, help="directory for the ranking inputs")
    parser.add_argument("--numa-map", default="", help="LOCAL_RANK:NUMA_NODE mapping")
    parser.add_argument("--execute", action="store_true", help="launch after checking card occupancy")
    args = parser.parse_args()
    if args.ranking_only and args.objective != "ranking":
        parser.error("--ranking-only requires the ranking objective")
    data = args.data_root.resolve(strict=True)
    manifest = training_manifest(data, args.manifest, args.resume)
    cards = [int(card) for card in args.cards.split(",")]
    if len(set(cards)) != len(cards) or min(cards) < 0:
        parser.error("--cards must name distinct nonnegative GPU indices")
    if not all(math.isfinite(v) and v > 0 for v in (args.epochs, args.lr)):
        parser.error("epochs and learning rate must be finite and positive")
    objective = "ranking-only" if args.ranking_only else args.objective
    command = [sys.executable, "-BI", LOGGER / "launch.py", "--cards", args.cards,
               "--note", f"cropped confidence head: {objective}"]
    if args.numa_map:
        command.extend(("--numa-map", args.numa_map))
    command.extend((
        "--", "--fold", "training/fold", "--labels", "training/fold/labels30_all857",
        "--indices", "training/prep/all857_indices.csv", "--manifest-selection", manifest,
        "--manifest-skip", ",".join(SKIP), "--crop-pool", CROP_POOL,
        "--extra-poses", ",".join(EXTRAS), "--alignment-preflight",
        "training/alignment_preflight_sharded.json", "--require-replay",
        "training/extended_mixed_replay.log", "--allow-code-drift",
        "--pae-only", "--lean-readouts", "--lean-single", "--skip-lddt-precompute",
        "--minimal-items", "--epoch-cover-all", "--local-fingerprint-cache", "--tf32",
        "--clip-norm", "25",
        "--epochs", str(args.epochs), "--lr", str(args.lr), "--warmup-steps", "20", "--seed", "0",
        "--dist-backend", "gloo", "--dist-timeout-min", "240", "--prefetch-units", "2",
        "--prefetch-workers", "4", "--max-rss-gb", "80", "--preload-min-free-gb", "250",
        "--blocks-per-ckpt", "1", "--ckpt-token-threshold", "99999", "--save-every", "688",
        "--bio-dir", str(data / "training/prep/job_bioassembly"),
        "--mmcif-dir", str(data / "training/prep/job_cifs"),
        "--msa-root", str(data / "building_msa/work/mmcif_msa"),
        "--seq-index", str(data / "building_msa/work/pdb_seqs/seq_to_pdb_index.json"),
    ))
    if args.resume:
        command.extend(("--resume", args.resume.resolve(strict=True)))
    if args.grad_norm_every < 0 or (args.objective == "pae" and args.grad_norm_every):
        parser.error("--grad-norm-every must be nonnegative and is only for ranking")
    if args.objective == "pae":
        if 64 % (8 * len(cards)):
            parser.error("the PAE experiment uses eight blueprints per optimizer step")
        command.extend(("--group-k", "8", "--pose-batch", "8", "--accum", "64", "--nsample", "8",
                        "--centred-pae-lambda", str(args.weight), "--centred-log", "50"))
    else:
        if args.weight or args.rank_weight is None or not math.isfinite(args.rank_weight) \
                or args.rank_weight <= 0 or args.inputs_dir is None:
            parser.error("ranking requires --inputs-dir and a positive --rank-weight")
        scores = args.verified_scores.resolve(strict=True)
        asym_map = args.asym_map.resolve(strict=True)
        pool, allow = ranking_inputs(data, manifest, scores, asym_map)
        inputs = args.inputs_dir.resolve()
        command.extend(("--rank-loss", "--rank-form", "rel", "--rel-target", "quality",
                        "--rank-labels", scores, "--rank-asym-map", asym_map,
                        "--rank-interfaces", inputs / "rank_interfaces.csv",
                        "--crop-allow", inputs / "crop_allow.json",
                        "--alpha-rank", str(args.rank_weight),
                        "--grad-norm-every", str(args.grad_norm_every),
                        "--sample-ids", "0-4,100-109,200-214", "--nsample", "30",
                        "--accum", str(30 * len(cards))))
        if args.ranking_only:
            command.extend(("--alpha-pae", "0"))
        if args.execute:
            inputs.mkdir(parents=True, exist_ok=True)
            for filename, contents in (("rank_interfaces.csv", pool),
                                       ("crop_allow.json", json.dumps(allow, sort_keys=True) + "\n")):
                path = inputs / filename
                if path.exists() and path.read_text() != contents:
                    raise SystemExit(f"Existing input has different contents: {path}")
                if not path.exists():
                    with path.open("x") as fh:
                        fh.write(contents)
    print(shlex.join(map(str, command)), flush=True)
    if args.execute:
        busy = subprocess.check_output([sys.executable, "-BI", LOGGER / "cards_busy.py",
                                        args.cards, "--holder-file",
                                        data / "training/runs/gpu_holder_pids"], text=True).strip()
        if busy != "0":
            raise SystemExit(f"GPU selection {args.cards} has another job")
        subprocess.run(command, cwd=data, env=dict(os.environ, LAYERNORM_TYPE="openfold"), check=True)


if __name__ == "__main__":
    main()
