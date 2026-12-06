"""Launch the cropped confidence-head experiments from the selected data checkout."""

import argparse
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
from recompute_results459_iptm import EXTRAS, MANIFESTS

ORIGINAL_MANIFEST = MANIFESTS / "centred_pae_train80.csv"
MANIFEST = MANIFESTS / "centred_pae_train80_full_seeds.csv"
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


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Fresh runs freeze and skip the ten shipped dead operations.")
    parser.add_argument("objective", choices=("pae",))
    parser.add_argument("--data-root", required=True, type=Path, help="cached extra_training directory")
    parser.add_argument("--cards", required=True, help="comma-separated physical GPU indices")
    parser.add_argument("--manifest", type=Path,
                        help="default: all cached training seeds for a new run, or the resume manifest")
    parser.add_argument("--lambda", dest="weight", type=float, choices=(0, .1, 1), default=0)
    parser.add_argument("--centred-pae-only", action="store_true",
                        help="train on centred PAE with standard PAE weight zero")
    parser.add_argument("--trunk-pair-drop", type=float, choices=(0, .2), default=0,
                        help="probability of hiding cached trunk pair features during training")
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--numa-map", default="", help="LOCAL_RANK:NUMA_NODE mapping")
    parser.add_argument("--execute", action="store_true", help="launch after checking card occupancy")
    args = parser.parse_args()
    if args.centred_pae_only and not args.weight:
        parser.error("--centred-pae-only requires a positive --lambda")
    data = args.data_root.resolve(strict=True)
    manifest = training_manifest(data, args.manifest, args.resume)
    cards = [int(card) for card in args.cards.split(",")]
    if len(set(cards)) != len(cards) or min(cards) < 0:
        parser.error("--cards must name distinct nonnegative GPU indices")
    if not all(math.isfinite(v) and v > 0 for v in (args.epochs, args.lr)):
        parser.error("epochs and learning rate must be finite and positive")
    objective = "centred PAE only" if args.centred_pae_only else "PAE"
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
        "--pae-only", "--lean-readouts", "--lean-single",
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
    if args.trunk_pair_drop:
        command.extend(("--trunk-pair-drop", str(args.trunk_pair_drop)))
    if args.resume:
        command.extend(("--resume", args.resume.resolve(strict=True)))
    if 64 % (8 * len(cards)):
        parser.error("the PAE experiment uses eight blueprints per optimizer step")
    command.extend(("--group-k", "8", "--pose-batch", "8", "--accum", "64", "--nsample", "8",
                    "--centred-pae-lambda", str(args.weight), "--centred-log", "50"))
    if args.centred_pae_only:
        command.extend(("--alpha-pae", "0"))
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
