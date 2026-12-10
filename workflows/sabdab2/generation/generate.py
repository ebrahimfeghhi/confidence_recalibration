"""Plan and run the SAbDab2 training folds and their pose-specific scoring."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
from random import Random
import re
import subprocess as sp
import sys
import tarfile
from tempfile import TemporaryDirectory
import time


HOME = Path.home()
SOURCE = Path(__file__).resolve().parent
DEFAULT_RELEASE = HOME / "confidence_recalibration/extra_training/SAbDab2_v0.3.0"
RELEASE = Path(os.environ.get("SABDAB2_RELEASE", DEFAULT_RELEASE)).expanduser().resolve()
PROTENIX = Path(os.environ.get("PROTENIX_CHECKOUT", HOME / "Protenix")).expanduser().resolve()
PREP = RELEASE / "fold_preflight"
GEN = PREP / "train_generation"
JOBS = PREP / "msa_only_jobs"
WORK = GEN / "work"
OUTPUT = GEN / "cache"
LOCKS = GEN / "locks"
RESERVATIONS = GEN / "reservations"
FAILURES = GEN / "failures"
PYTHON = PROTENIX / ".venv/bin/python"
BINARY = PREP / "colabfold-cuda-trainer/cf-af3"
WEIGHTS = PREP / "cuda_weights/af3am-protenix2"
CCD = HOME / "common/components.cif"
SHUFFLE = GEN / "trunk_archive_shuffle"
SEEDS = tuple(range(500000, 500005))
POSES = 30
PASSES = 10
GIB = 1024**3
DISK_RESERVE = 100 * 10**9
STANDARD_RESIDUES = frozenset("ACDEFGHIKLMNPQRSTVWY")


class DiskFull(RuntimeError):
    pass


class FoldFailed(RuntimeError):
    pass


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sequence_fingerprint(sequences):
    payload = json.dumps(sequences, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def read_planned_job(entry):
    job, = json.loads(Path(entry["job"]).read_text())
    if job["name"] != entry["input_id"] or sequence_fingerprint(job["sequences"]) != entry["input_sha256"]:
        raise ValueError(f"Job fingerprint differs from the fold plan: {entry['input_id']}")
    return job


def checked_inputs():
    blob = WEIGHTS / "protenix2.int8.bin.zst"
    if not all(path.is_file() for path in (PYTHON, BINARY, blob, CCD, SHUFFLE)):
        raise FileNotFoundError("The CUDA executable, weights, CCD, or archive decoder is missing.")
    inputs = {row["input_id"]: row for row in read_csv(JOBS / "model_inputs.csv") if row["split"] == "train"}
    instances = [row for row in read_csv(JOBS / "instances.csv") if row["split"] == "train"]
    aliases = {key: [] for key in inputs}
    sizes = {}
    for row in instances:
        key = row["input_id"]
        aliases[key].append(row["instance"])
        tokens = int(row["tokens_nominal"])
        if sizes.setdefault(key, tokens) != tokens or not Path(row["scoring_reference_cif"]).is_file():
            raise ValueError(f"An input or scoring reference is inconsistent: {key}")
    if len(inputs) != 2511 or len(instances) != 4180 or len(sizes) != len(inputs):
        raise ValueError("Unexpected train split coverage.")
    plans = []
    for key, row in sorted(inputs.items()):
        if not re.fullmatch(r"msa_[0-9a-f]{24}", key):
            raise ValueError(f"Unexpected folding input ID: {key}")
        path = JOBS / row["protenix_job"]
        seqs = read_planned_job({"input_id": key, "input_sha256": row["model_input_sha256"],
                                 "job": str(path)})["sequences"]
        standard_residues = all(STANDARD_RESIDUES.issuperset(e["proteinChain"]["sequence"]) for e in seqs)
        plans.append({"input_id": key, "input_sha256": row["model_input_sha256"],
                      "job": str(path), "tokens": sizes[key], "instances": aliases[key],
                      "standard_residues": standard_residues})
    Random(20261209).shuffle(plans)
    return plans


def write_plan():
    plans = checked_inputs()
    plan = GEN / "train_plan.jsonl"
    with plan.with_suffix(".tmp").open("w") as stream:
        for seed in SEEDS:
            for entry in plans:
                stream.write(json.dumps({**entry, "seed": seed}) + "\n")
    plan.with_suffix(".tmp").replace(plan)
    sizes = [row["tokens"] for row in plans]
    print(json.dumps({"model_inputs": len(plans), "reference_instances": sum(len(p["instances"]) for p in plans),
                      "folds": len(plans) * len(SEEDS), "seeds": SEEDS, "poses_per_seed": POSES,
                      "inputs_with_nonstandard_residues": sum(not row["standard_residues"] for row in plans),
                      "largest_input_tokens": max(sizes),
                      "raw_pair_gib_per_seed": sum(n*n*512 for n in sizes)/GIB}, indent=2))


@contextmanager
def lock(path, blocking=True):
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def free_quota():
    device = sp.check_output(["findmnt", "-T", str(GEN), "-n", "-o", "SOURCE"], text=True).strip()
    filesystem = os.statvfs(GEN)
    for line in sp.check_output(["quota", "-w", "-p"], text=True).splitlines():
        words = line.split()
        if words[:1] == [device] and int(words[3]):
            available = (int(words[3]) - int(words[1].rstrip("*"))) * 1024
            return min(available, filesystem.f_bavail * filesystem.f_frsize)
    raise RuntimeError("Cannot check durable home quota.")


@contextmanager
def reserve(key, capacity):
    lease = RESERVATIONS / f"{key}.json"
    with lock(LOCKS / "quota.lock"):
        reserved = 0
        for path in RESERVATIONS.glob("*.json"):
            if path == lease:
                continue
            with lock(LOCKS / f"{path.stem}.lock", blocking=False) as stale:
                if stale:
                    path.unlink()
                else:
                    reserved += json.loads(path.read_text())["bytes"]
        left = free_quota() - reserved
        if left < DISK_RESERVE + capacity:
            raise DiskFull(f"{left/GIB:.1f} GiB available after reservations. "
                           f"This fold needs {capacity/GIB:.1f} GiB plus a {DISK_RESERVE/GIB:.0f} GiB reserve.")
        lease.write_text(json.dumps({"bytes": capacity}) + "\n")
    try:
        yield
    finally:
        with lock(LOCKS / "quota.lock"):
            lease.unlink(missing_ok=True)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compressed_trunk(raw, output):
    digest = sha256(raw)
    with raw.open("rb") as source, output.open("xb") as target:
        with sp.Popen([str(SHUFFLE), "encode"], stdin=source, stdout=sp.PIPE) as shuffle:
            sp.run(["zstd", "-q", "-1", "-c"], stdin=shuffle.stdout, stdout=target, check=True)
            shuffle.stdout.close()
            if shuffle.wait():
                raise RuntimeError("Byte shuffle encode failed.")
        target.flush()
        os.fsync(target.fileno())
    with sp.Popen(["zstd", "-qdc", str(output)], stdout=sp.PIPE) as zstd:
        with sp.Popen([str(SHUFFLE), "decode"], stdin=zstd.stdout, stdout=sp.PIPE) as shuffle:
            zstd.stdout.close()
            restored = hashlib.file_digest(shuffle.stdout, "sha256").hexdigest()
            if shuffle.wait() or zstd.wait() or restored != digest:
                raise RuntimeError("Lossless trunk round trip failed.")
    return digest


def pack_fold(fold, output, entry):
    raw_trunk = fold / "trunk.npz"
    index = json.loads((fold / "trunk.json").read_text())
    if index["seed"] != entry["seed"] or [p["sample_id"] for p in index["poses"]] != list(range(POSES)):
        raise ValueError("Fold seed or pose coverage differs from the plan.")
    digest = compressed_trunk(raw_trunk, output / "trunk.npz.shuffle.zst")
    names = set()
    for pose in index["poses"]:
        for key in ("pose_cif", "summary_confidences"):
            path = Path(pose[key]).resolve(strict=True)
            if path.parent != (fold / "poses").resolve() or path.name in names:
                raise ValueError(f"Invalid or duplicate pose path: {path}")
            names.add(path.name)
            pose[key] = path.name
    with (output / "poses.tar.zst").open("xb") as stream:
        with sp.Popen(["zstd", "-q", "-1", "-c"], stdin=sp.PIPE, stdout=stream) as zstd:
            with tarfile.open(fileobj=zstd.stdin, mode="w|") as archive:
                for name in sorted(names):
                    archive.add(fold / "poses" / name, arcname=name, recursive=False)
            zstd.stdin.close()
            if zstd.wait():
                raise RuntimeError("Pose archive compression failed.")
        stream.flush()
        os.fsync(stream.fileno())
    (output / "trunk.json").write_text(json.dumps(index, indent=2) + "\n")
    (output / "verified.json").write_text(json.dumps({**entry, "poses": POSES, "passes": PASSES,
        "trunk_raw_bytes": raw_trunk.stat().st_size, "trunk_raw_sha256": digest,
        "pose_archive_sha256": sha256(output / "poses.tar.zst")}, indent=2) + "\n")


def runtime_env(folder):
    return {**os.environ, "PROTENIX_ROOT_DIR": os.environ.get("PROTENIX_ROOT_DIR", str(HOME)),
            "TMPDIR": str(folder),
            "CUDA_CACHE_PATH": str(GEN / "cuda_kernel_cache"), "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1", "LAYERNORM_TYPE": "openfold"}


def checked_gpu(card, holder_pid=None):
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", card):
        raise ValueError("Specify one physical GPU index or UUID.")
    identity = sp.check_output(["nvidia-smi", "-i", card, "--query-gpu=uuid,index",
                                "--format=csv,noheader"], text=True).strip()
    device, index = (part.strip() for part in identity.split(","))
    used = sp.check_output(["nvidia-smi", "-i", device, "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"], text=True)
    for pid, memory in csv.reader(used.splitlines(), skipinitialspace=True):
        if int(pid) != holder_pid or int(memory) > 2048:
            raise RuntimeError(f"GPU {card} already has a compute process.")
        process = Path("/proc") / pid
        arguments = (process / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        if (process.stat().st_uid != os.getuid() or not ({"run_logging/gpu_hold.py", str(SOURCE / "gpu_hold.py")} & set(arguments))
                or not any(arguments[i:i + 2] == ["--card", index] for i in range(len(arguments)))):
            raise RuntimeError(f"Process {pid} is not our verified holder on GPU {index}.")
    return device


def job_key(entry):
    return f"{entry['input_id']}-s{entry['seed']}"


def planned_jobs():
    with (GEN / "train_plan.jsonl").open() as stream:
        for line in stream:
            yield json.loads(line)


def active_input_limit():
    scope = GEN / "run_scope.json"
    return json.loads(scope.read_text())["max_input_tokens"] if scope.is_file() else None


def stored_bytes(path):
    entries = (path, *path.rglob("*"))
    total = 0
    for entry in entries:
        try:
            info = entry.stat()
        except FileNotFoundError:
            continue
        total += max(info.st_size, 512 * info.st_blocks)
    return total


def setup_dirs():
    for path in (WORK, OUTPUT, LOCKS, RESERVATIONS, FAILURES):
        path.mkdir(exist_ok=True)


def fold_worker(card, limit, max_tokens, retry, output_cap, standard_only, holder_pid,
                input_id, featuriser, gpu_memory_gb, prioritize_above=None, keep_going=False):
    input_limit = active_input_limit()
    if input_limit is not None:
        max_tokens = min(max_tokens, input_limit)
    setup_dirs()
    options = []
    if featuriser is not None:
        options.extend(("--featuriser", str(featuriser)))
    if gpu_memory_gb is not None:
        options.extend(("--gpu-memory-gb", str(gpu_memory_gb)))
    device = checked_gpu(card, holder_pid)
    started = time.time()
    completed = 0

    def finish(reason):
        report = {
            "reason": reason, "gpu": card, "started": datetime.fromtimestamp(started).astimezone().isoformat(),
            "elapsed_seconds": round(time.time() - started, 2), "new_folds": completed,
            "poses_per_fold": POSES, "max_tokens": max_tokens, "output_limit_bytes": output_cap,
            "standard_residues_only": standard_only,
            "saved_dataset_bytes": stored_bytes(OUTPUT),
        }
        print(json.dumps(report), flush=True)
        status = GEN / f"gpu{card}-fold-summary.json"
        status.with_suffix(".tmp").write_text(json.dumps(report, indent=2) + "\n")
        status.with_suffix(".tmp").replace(status)

    with lock(LOCKS / f"{device}.lock", blocking=False) as acquired:
        if not acquired:
            raise RuntimeError(f"Another folding worker owns GPU {card}.")
        jobs = planned_jobs()
        if prioritize_above is not None:
            jobs = sorted(jobs, key=lambda entry: entry["tokens"] <= prioritize_above)
        for entry in jobs:
            if input_id is not None and entry["input_id"] != input_id:
                continue
            if standard_only and not entry["standard_residues"]:
                continue
            key = job_key(entry)
            destination, failed = OUTPUT / key, FAILURES / f"{key}.json"
            if entry["tokens"] > max_tokens or destination.exists() or (failed.exists() and not retry):
                continue
            with lock(LOCKS / f"{key}.lock", blocking=False) as own:
                if not own or destination.exists():
                    continue
                capacity = 2048 * entry["tokens"]**2 + 3 * GIB
                try:
                    if output_cap is not None and stored_bytes(OUTPUT) + 1024**2 >= output_cap:
                        finish("output_cap")
                        return
                    read_planned_job(entry)
                    with reserve(key, capacity), TemporaryDirectory(prefix=key + "-", dir=WORK) as path:
                        work = Path(path)
                        fold, publish = work / "fold", work / "result"
                        publish.mkdir()
                        env = {**runtime_env(work), "CUDA_VISIBLE_DEVICES": checked_gpu(device, holder_pid)}
                        log = work / "worker.log"
                        fold_start = time.perf_counter()
                        with log.open("w") as stream:
                            result = sp.run([
                                str(PYTHON), str(SOURCE / "cuda_training_cache.py"), "fold", entry["job"], str(fold),
                                str(BINARY), str(WEIGHTS), str(CCD), "--seed", str(entry["seed"]),
                                "--samples", str(POSES), "--passes", str(PASSES), "--temp-root", str(work),
                                *options,
                            ], cwd=PROTENIX, env=env, stdout=stream, stderr=sp.STDOUT)
                        if result.returncode:
                            with log.open("rb") as stream:
                                stream.seek(max(0, log.stat().st_size - 4000))
                                raise FoldFailed(stream.read().decode(errors="replace"))
                        pack_start = time.perf_counter()
                        pack_fold(fold, publish, entry)
                        timing = {"fold_seconds": round(pack_start - fold_start, 3),
                                  "archive_seconds": round(time.perf_counter() - pack_start, 3)}
                        (publish / "timing.json").write_text(json.dumps(timing) + "\n")
                        size = stored_bytes(publish)
                        with lock(LOCKS / "dataset_output.lock"):
                            if output_cap is not None:
                                if stored_bytes(OUTPUT) + size + 1024**2 > output_cap:
                                    print(f"Stopped before publishing {key}: its {size:,} bytes would exceed the cap.", flush=True)
                                    finish("output_cap")
                                    return
                            publish.rename(destination)
                        failed.unlink(missing_ok=True)
                except DiskFull as exc:
                    print(f"Paused at {key}: {exc}", flush=True)
                    finish("home_quota")
                    return
                except (RuntimeError, ValueError, OSError, sp.SubprocessError) as exc:
                    failed.write_text(json.dumps({"job": key, "error": str(exc), "time": datetime.now().isoformat()}) + "\n")
                    print(f"Failed {key}: {exc}", flush=True)
                    if keep_going and isinstance(exc, FoldFailed):
                        continue
                    finish("fold_error")
                    raise SystemExit(1)
                print(f"Verified fold {key} on GPU {card}: {entry['tokens']} tokens, {size:,} bytes, "
                      f"{json.dumps(timing)}", flush=True)
                completed += 1
                if completed >= limit:
                    finish("fold_count")
                    return
        finish("no_remaining_jobs")


def score_fold(artifact, report, folder, ost_cpus):
    files = artifact / "poses.tar.zst"
    if sha256(files) != report["pose_archive_sha256"]:
        raise ValueError("Pose archive digest differs from its verification receipt.")
    cache = json.loads((artifact / "trunk.json").read_text())
    expected = {Path(p[k]).name for p in cache["poses"] for k in ("pose_cif", "summary_confidences")}
    with sp.Popen(["zstd", "-qdc", str(files)], stdout=sp.PIPE) as zstd:
        with tarfile.open(fileobj=zstd.stdout, mode="r|") as archive:
            for member in archive:
                if not member.isfile() or member.name not in expected:
                    raise ValueError(f"Unexpected pose archive member {member.name}")
                expected.remove(member.name)
                archive.extract(member, folder, filter="data")
        zstd.stdout.read()
        if zstd.wait() or expected:
            raise ValueError("Pose archive is incomplete.")
    for pose in cache["poses"]:
        for key in ("pose_cif", "summary_confidences"):
            pose[key] = str(folder / Path(pose[key]).name)
    cache_path = folder / "trunk.json"
    cache_path.write_text(json.dumps(cache) + "\n")
    records = []
    for index, instance in enumerate(report["instances"]):
        score_dir = folder / f"interface-{index}"
        sp.run([str(PYTHON), str(SOURCE / "score_cuda_poses.py"), str(RELEASE), instance,
                str(cache_path), str(score_dir)], cwd=PROTENIX, check=True,
               env={**runtime_env(folder), "OST_TASKSET": ost_cpus, "CUDA_VISIBLE_DEVICES": ""})
        rows = read_csv(score_dir / "interface_scores.csv")
        row_keys = {(r["sample_id"], r["ref_chain1"], r["ref_chain2"]) for r in rows}
        if len(row_keys) != len(rows) or {int(r["sample_id"]) for r in rows} != set(range(POSES)):
            raise ValueError(f"Incomplete or duplicate scores for {instance}")
        records.extend(rows)
    score_file = folder / "interface_scores.csv"
    with score_file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["input_id", *records[0]], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"input_id": report["input_id"], **row} for row in records)
    return score_file


def score_worker(limit, ost_cpus, follow, retry):
    setup_dirs()
    count = 0
    attempted = set()
    while True:
        for artifact in sorted(OUTPUT.iterdir()):
            receipt = artifact / "verified.json"
            destination = artifact / "interface_scores.csv"
            failed = FAILURES / f"{artifact.name}.score.json"
            if (not receipt.is_file() or destination.exists() or artifact.name in attempted
                    or (failed.exists() and not retry)):
                continue
            with lock(LOCKS / f"{artifact.name}.score.lock", blocking=False) as own:
                if not own or destination.exists() or (failed.exists() and not retry):
                    continue
                if free_quota() < DISK_RESERVE + GIB:
                    raise DiskFull("Insufficient home quota to stage scoring files.")
                attempted.add(artifact.name)
                try:
                    with TemporaryDirectory(prefix="score-", dir=WORK) as temp:
                        report = json.loads(receipt.read_text())
                        score_fold(artifact, report, Path(temp), ost_cpus).rename(destination)
                except (RuntimeError, ValueError, KeyError, OSError, sp.SubprocessError) as exc:
                    failed.write_text(json.dumps({"job": artifact.name, "error": str(exc),
                                                  "time": datetime.now().isoformat()}) + "\n")
                    print(f"Scoring needs review for {artifact.name}: {exc}", flush=True)
                    continue
                failed.unlink(missing_ok=True)
                print(f"Verified scores for {artifact.name}", flush=True)
                count += 1
                if count >= limit:
                    return
        if not follow:
            return
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("plan")
    fold = modes.add_parser("fold")
    fold.add_argument("--gpu", required=True)
    fold.add_argument("--limit", type=int, default=sys.maxsize)
    fold.add_argument("--max-tokens", type=int, default=sys.maxsize)
    fold.add_argument("--prioritize-above-tokens", type=int, help="Fold inputs above this length first")
    fold.add_argument("--keep-going", action="store_true", help="Record failed folds and continue the queue")
    fold.add_argument("--retry-failures", action="store_true")
    fold.add_argument("--max-output-gb", type=int, help="Cumulative cache cap in decimal GB")
    fold.add_argument("--standard-residues-only", action="store_true",
                      help="Leave inputs with unresolved residue identities for a separate folding pass")
    fold.add_argument("--holder-pid", type=int, help="PID of the existing GPU holder for this card")
    fold.add_argument("--input-id", help="Run a specific model input from the existing plan")
    fold.add_argument("--featuriser", type=lambda value: Path(value).resolve())
    fold.add_argument("--gpu-memory-gb", type=int)
    score = modes.add_parser("score")
    score.add_argument("--limit", type=int, default=sys.maxsize)
    score.add_argument("--ost-cpus", required=True)
    score.add_argument("--follow", action="store_true", help="Score additional folds as they arrive")
    score.add_argument("--retry-failures", action="store_true")
    args = parser.parse_args()
    if (getattr(args, "limit", 1) < 1 or getattr(args, "max_tokens", 1) < 1
            or (getattr(args, "max_output_gb", None) is not None and args.max_output_gb < 1)):
        parser.error("Limits must be positive.")
    if args.mode == "plan":
        write_plan()
    elif args.mode == "fold":
        output_cap = args.max_output_gb * 10**9 if args.max_output_gb is not None else None
        fold_worker(args.gpu, args.limit, args.max_tokens, args.retry_failures, output_cap,
                    args.standard_residues_only, args.holder_pid, args.input_id, args.featuriser,
                    args.gpu_memory_gb, args.prioritize_above_tokens, args.keep_going)
    else:
        score_worker(args.limit, args.ost_cpus, args.follow, args.retry_failures)
