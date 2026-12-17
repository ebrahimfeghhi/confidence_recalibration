"""Build the frozen SAbDab2 Train 15-seed pose and interface-score dataset."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess as sp
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time
import zlib

RUN = Path(__file__).resolve().parent
PREP = RUN.parent
GEN = PREP / "train_generation"
sys.path[:0] = [str(GEN), str(PREP)]
import generate as prior
import publish_interface_scores as score_checks
from score_cuda_poses import main as score_reference, read_native_contacts

FIRST_NEW_SEED = 500005
LAST_SEED = 500014
COUNT = 2135
POSES = 30
EXPECTED_NEW = COUNT * (LAST_SEED - FIRST_NEW_SEED + 1)
SPOOL = RUN / "spool"
ARCHIVES = RUN / "poses"
LOCKS = RUN / "locks"
FAILURES = RUN / "failures"
MASTER = RUN / "sabdab2_train_15seeds_master.csv"
DATABASE = RUN / "progress.sqlite3"
INVENTORY = RUN / "inventory.json"
BASE = RUN / "existing_scores.csv"
FIELDS = score_checks.COLUMNS + ["pose_archive", "pose_member"]
FOLDER = RUN / "backend/cf-af3"
FEATURISER = GEN / "unknown-residue-featuriser/cpp/featurise/af3-featurise"


def log(message):
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {message}", flush=True)


def database():
    db = sqlite3.connect(DATABASE, timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS bundles (key TEXT PRIMARY KEY, rows BLOB NOT NULL, bytes INTEGER NOT NULL)")
    return db


def atomic_json(path, payload):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        f.write(json.dumps(payload) + "\n")
        name = f.name
    Path(name).replace(path)


def add_paths(rows, archive):
    return [dict(row, pose_archive=archive.relative_to(PREP).as_posix(),
                 pose_member=f"pose_sample{int(row['sample_id'])}.cif") for row in rows]


def prepare():
    for path in (SPOOL, ARCHIVES, LOCKS, FAILURES, RUN / "work", RUN / "cuda_kernel_cache"):
        path.mkdir(exist_ok=True)
    with database():
        pass
    manifest = PREP / "training_ready/first-run/manifest.json"
    original, refs, chains = score_checks.inventory()
    scope = {}
    for group in json.loads(manifest.read_text())["groups"]:
        if group["split"] == "train":
            scope[prior.job_key(group)] = group
    per_input = Counter(g["input_id"] for g in scope.values())
    if len(per_input) != COUNT or set(per_input.values()) != {5}:
        raise ValueError("Frozen Train input or seed coverage changed")
    selected_refs = set().union(*(set(group["instances"]) for group in scope.values()))
    all_refs = set().union(*(set(original[key]["instances"]) for key in scope))
    native = {name: read_native_contacts(score_checks.NATIVE / f"{name}.json", refs[name])
              for name in all_refs}
    if any(value is None for value in native.values()):
        raise ValueError("A reused reference lacks a verified native contact inventory")
    generation = {}
    base_rows = scored_rows = 0
    base_tmp = BASE.with_suffix(".tmp")
    with base_tmp.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for key, group in sorted(scope.items()):
            plan = original[key]
            wanted = set(group["instances"])
            if not wanted <= set(plan["instances"]):
                raise ValueError(f"References differ for {key}")
            directory = prior.OUTPUT / key
            archive = directory / "poses.tar.zst"
            if not archive.is_file():
                raise FileNotFoundError(archive)
            source = directory / "interface_scores.csv"
            if prior.sha256(source) != group["score_sha256"]:
                raise ValueError(f"The frozen Train score checksum differs for {key}")
            rows = score_checks.validated_rows(source, plan, chains, native)
            rows = add_paths([row for row in rows if row["instance"] in wanted], archive)
            writer.writerows(rows)
            base_rows += len(rows)
            scored_rows += sum(row["status"] == "scored" for row in rows)
            if plan["seed"] == 500000:
                generation[plan["input_id"]] = dict(plan, instances=sorted(wanted),
                                                    allowed_chains={name: plan["allowed_chains"][name]
                                                                    for name in wanted})
    if len(generation) != COUNT:
        raise ValueError("A model input is missing its first seed")
    for group in scope.values():
        if set(group["instances"]) != set(generation[group["input_id"]]["instances"]):
            raise ValueError("Frozen Train reference coverage varies across seeds")
    payload = dict(inputs=generation, chains={name: chains[name] for name in selected_refs},
                   native={name: native[name] for name in selected_refs},
                   manifest_sha256=prior.sha256(manifest), existing_rows=base_rows,
                   expected_rows=3 * base_rows, existing_scored=scored_rows)
    with NamedTemporaryFile("w", dir=RUN, delete=False) as f:
        f.write(json.dumps(payload, default=lambda value: sorted(value)) + "\n")
        path = Path(f.name)
    base_tmp.replace(BASE)
    path.replace(INVENTORY)
    log(f"Verified {len(scope):,} existing seed bundles across {COUNT:,} Train inputs and "
        f"{len(selected_refs):,} references. Master target is {3 * base_rows:,} rows.")


def read_inventory():
    return json.loads(INVENTORY.read_text())


def check_space():
    free = prior.free_quota()
    if free < prior.DISK_RESERVE + 4 * prior.GIB:
        raise RuntimeError(f"Only {free / prior.GIB:.1f} GiB remains. Pausing before the quota reserve.")


def check_gpu(card, holder):
    return prior.checked_gpu(str(card), holder)


def archived(db, key):
    return db.execute("SELECT 1 FROM bundles WHERE key = ?", (key,)).fetchone() is not None


def available_memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Host memory status unavailable")


def export_seed(plan, output, device):
    os.environ["PROTENIX_ROOT_DIR"] = str(prior.HOME)
    import numpy as np
    from cuda_training_cache import prepare as prepare_features, pose_atoms

    check_space()
    if available_memory() < 200 * 10**9:
        raise RuntimeError("Host has less than 200 GB of available RAM")
    with TemporaryDirectory(prefix=output.name + "-", dir=RUN / "work") as temporary:
        tmp = Path(temporary)
        feature_dir = tmp / "input"
        prepare_features(Path(plan["job"]), feature_dir, FEATURISER, prior.CCD, plan["seed"])
        env = {**prior.runtime_env(tmp), "CUDA_VISIBLE_DEVICES": device,
               "CUDA_CACHE_PATH": str(RUN / "cuda_kernel_cache")}
        with (tmp / "fold.log").open("wb") as stream:
            result = sp.run([
                str(FOLDER), str(feature_dir / "features"), f"--bundle={prior.WEIGHTS}",
                "--family=protenix2", "--fast", "--memory=90", f"--seed={plan['seed']}",
                "--recycles=9", "--steps=200", "--samples=30", "--poses-and-scores-only",
                f"--out={tmp / 'pose.cif'}",
            ], env=env, stdout=stream, stderr=sp.STDOUT, timeout=900)
        if result.returncode:
            raise RuntimeError((tmp / "fold.log").read_text(errors="replace")[-6000:])
        for glob in ("*_embeddings.npy", "*_training_*.npy", "*_confidences.json"):
            unexpected = [p for p in tmp.glob(glob) if not p.name.endswith("_summary_confidences.json")]
            if unexpected:
                raise ValueError(f"Unexpected large native export: {unexpected[0].name}")
        with np.load(feature_dir / "native_head_features.npz", allow_pickle=False) as data:
            atom_ids = [tuple(row) for row in data["atom_ids"]]
        expected = set(atom_ids)
        if len(expected) != len(atom_ids):
            raise ValueError("Duplicate prepared atom identity")
        report = json.loads((feature_dir / "input_report.json").read_text())
        axes = report["chain_ids"]
        poses = []
        ready = tmp / "bundle"
        ready.mkdir()
        for index in range(POSES):
            cif = tmp / f"pose_sample{index}.cif"
            summary = tmp / f"pose_sample{index}_summary_confidences.json"
            names, xyz = pose_atoms(cif)
            scores = json.loads(summary.read_text())
            matrix = np.asarray(scores["chain_pair_iptm"], dtype=float)
            if (len(names) != len(expected) or set(names) != expected or not np.isfinite(xyz).all()
                    or scores["chain_pair_iptm_chain_ids"] != axes
                    or matrix.shape != (len(axes), len(axes)) or not np.isfinite(matrix).all()
                    or matrix.min() < 0 or matrix.max() > 1):
                raise ValueError(f"Invalid CIF or iPTM chain mapping for sample {index}")
            cif.rename(ready / cif.name)
            summary.rename(ready / summary.name)
            poses.append(dict(sample_id=index, pose_cif=str(output / cif.name),
                              summary_confidences=str(output / summary.name)))
        atomic_json(ready / "pose-index.json", dict(seed=plan["seed"], poses=poses))
        atomic_json(ready / "verified.json", dict(input_id=plan["input_id"],
                    input_sha256=plan["input_sha256"], seed=plan["seed"],
                    instances=plan["instances"], poses=POSES, passes=10))
        ready.rename(output)


def fold(card, holder, wave, include_held=False, pilot=False, pilot_max_tokens=None):
    inputs = read_inventory()["inputs"]
    db = database()
    hold_path = RUN / "archive_hold.json"
    held = set(json.loads(hold_path.read_text())) if hold_path.exists() and not include_held else set()
    ordered = sorted((plan for key, plan in inputs.items()
                      if key not in held and (pilot_max_tokens is None or plan["tokens"] <= pilot_max_tokens)),
                     key=lambda plan: (-plan["tokens"], plan["input_id"]))
    if held:
        log(f"GPU {card} is folding {len(ordered):,} inputs while {len(held):,} await the archive audit")
    device = check_gpu(card, holder)
    with prior.lock(prior.LOCKS / f"{device}.lock", blocking=False) as gpu_lock:
        if not gpu_lock:
            raise RuntimeError(f"GPU {card} already has a folding worker")
        for seed in wave_seeds(wave):
            for base in ordered:
                plan = dict(base, seed=seed)
                key = prior.job_key(plan)
                output = SPOOL / key
                failure = FAILURES / f"fold-{key}.json"
                if output.exists() or failure.exists() or archived(db, key):
                    continue
                with prior.lock(LOCKS / f"{key}.lock", blocking=False) as acquired:
                    if not acquired or output.exists() or archived(db, key):
                        continue
                    while (sum(1 for path in SPOOL.iterdir()
                               if not (FAILURES / f"score-{path.name}.json").exists()) >= 72
                           or available_memory() < 200 * 10**9):
                        time.sleep(15)
                    started = time.monotonic()
                    check_gpu(card, holder)
                    check_space()
                    try:
                        export_seed(plan, output, device)
                    except (OSError, ValueError, RuntimeError, sp.SubprocessError) as exc:
                        atomic_json(failure, dict(key=key, error=str(exc)))
                        log(f"GPU {card} fold failed for {key}: {exc}")
                        if pilot:
                            raise
                        continue
                    log(f"GPU {card} folded {key}, {plan['tokens']} tokens in "
                        f"{time.monotonic()-started:.1f}s")
                    if pilot:
                        return
    log(f"GPU {card} has no more unclaimed folds")


def archive_poses(directory, output, members=None):
    # Neither confidence sidecars nor native representations enter this archive.
    with NamedTemporaryFile("wb", dir=ARCHIVES, delete=False) as target:
        candidate = Path(target.name)
        try:
            with sp.Popen(["zstd", "-q", "-1", "-c"], stdin=sp.PIPE, stdout=target) as compress:
                with tarfile.open(fileobj=compress.stdin, mode="w|") as tar:
                    for sample in range(POSES):
                        name = f"pose_sample{sample}.cif"
                        member = name if members is None else members[sample]
                        tar.add(directory / name, arcname=member, recursive=False)
                compress.stdin.close()
                if compress.wait():
                    raise RuntimeError("Pose archive compression failed")
            target.flush()
            os.fsync(target.fileno())
            candidate.replace(output)
        finally:
            candidate.unlink(missing_ok=True)


def score(worker, pilot=False):
    data = read_inventory()
    native = {key: set(map(frozenset, pairs)) for key, pairs in data["native"].items()}
    chains = {key: set(map(frozenset, pairs)) for key, pairs in data["chains"].items()}
    db = database()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["OST_TASKSET"] = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    while True:
        pending = False
        for directory in sorted(SPOOL.iterdir()):
            if not directory.is_dir():
                continue
            key = directory.name
            failure = FAILURES / f"score-{key}.json"
            if failure.exists():
                continue
            with prior.lock(LOCKS / f"{key}.lock", blocking=False) as acquired:
                if not acquired or not directory.exists():
                    continue
                if archived(db, key):
                    shutil.rmtree(directory)
                    continue
                pending = True
                receipt = directory / "verified.json"
                metadata = json.loads(receipt.read_text())
                plan = dict(data["inputs"][metadata["input_id"]], seed=metadata["seed"])
                if prior.job_key(plan) != key:
                    raise ValueError("Scoring spool path and seed receipt disagree")
                started = time.monotonic()
                try:
                    with TemporaryDirectory(prefix="score-" + key + "-", dir=RUN / "work") as work:
                        work = Path(work)
                        output = work / "interface_scores.csv"
                        with output.open("w", newline="") as stream:
                            writer = csv.DictWriter(stream, fieldnames=score_checks.COLUMNS, lineterminator="\n")
                            writer.writeheader()
                            for i, name in enumerate(plan["instances"]):
                                interface = work / f"reference-{i}"
                                score_reference(prior.RELEASE, name, directory / "pose-index.json", interface)
                                writer.writerows(dict(row, input_id=plan["input_id"]) for row in
                                                 prior.read_csv(interface / "interface_scores.csv"))
                        rows = score_checks.validated_rows(output, plan, chains, native, receipt)
                        destination = ARCHIVES / f"{key}.tar.zst"
                        check_space()
                        archive_poses(directory, destination)
                        rows = add_paths(rows, destination)
                        with db:
                            db.execute("INSERT INTO bundles VALUES (?, ?, ?)",
                                       (key, zlib.compress(json.dumps(rows).encode()), destination.stat().st_size))
                        shutil.rmtree(directory)
                except (OSError, ValueError, RuntimeError, sp.SubprocessError, KeyError) as exc:
                    atomic_json(failure, dict(key=key, error=str(exc)))
                    log(f"Scorer {worker} failed for {key}: {exc}")
                    if pilot:
                        raise
                    continue
                log(f"Scorer {worker} verified {key}: {len(rows)} rows in {time.monotonic()-started:.1f}s")
                if pilot:
                    return
        if not pending:
            time.sleep(3)


def publish():
    check_space()
    inventory = read_inventory()
    expected_rows = inventory["expected_rows"]
    db = database()
    total = 0
    bundle_keys = set()
    with NamedTemporaryFile("w", newline="", dir=RUN, delete=False) as output:
        candidate = Path(output.name)
        try:
            with BASE.open() as existing:
                shutil.copyfileobj(existing, output)
            writer = csv.DictWriter(output, fieldnames=FIELDS, lineterminator="\n")
            for key, payload in db.execute("SELECT key, rows FROM bundles ORDER BY key"):
                if not (ARCHIVES / f"{key}.tar.zst").is_file():
                    raise FileNotFoundError(f"Missing committed pose archive for {key}")
                rows = json.loads(zlib.decompress(payload))
                writer.writerows(rows)
                bundle_keys.add(key)
                total += len(rows)
            total += inventory["existing_rows"]
            count = len(bundle_keys)
            if count == EXPECTED_NEW:
                expected_keys = {f"{key}-s{seed}" for key in inventory["inputs"]
                                 for seed in range(FIRST_NEW_SEED, LAST_SEED + 1)}
                if bundle_keys != expected_keys or total != expected_rows:
                    raise ValueError("Completed bundle keys or row count differ from the frozen Train grid")
            output.flush()
            os.fsync(output.fileno())
            candidate.replace(MASTER)
        finally:
            candidate.unlink(missing_ok=True)
    log(f"Master CSV has {total:,}/{expected_rows:,} rows and {count:,}/{EXPECTED_NEW:,} new seed bundles")
    return count


def wave_seeds(wave):
    return range(500005, 500010) if wave == 1 else range(500010, 500015)


def wave_grid(inputs, wave):
    return {f"{key}-s{seed}" for key in inputs for seed in wave_seeds(wave)}


def committed_keys(db):
    return {key for (key,) in db.execute("SELECT key FROM bundles")}


def publish_wave(db, data, wave):
    expected = set().union(*(wave_grid(data["inputs"], number) for number in range(1, wave + 1)))
    if committed_keys(db) != expected:
        raise RuntimeError(f"Wave {wave} could not verify the exact Train input-by-seed grid")
    count, total = 0, data["existing_rows"]
    for (encoded,) in db.execute("SELECT rows FROM bundles"):
        count += 1
        total += len(json.loads(zlib.decompress(encoded)))
    if total != data["existing_rows"] * (wave + 1):
        raise RuntimeError(f"Wave {wave} interface row count is incomplete")
    publish()
    marker = dict(wave=wave, seeds_per_input=5 * (wave + 1), poses_per_seed=POSES,
                  inputs=COUNT, total_seed_bundles=5 * COUNT + count, rows=total, csv=str(MASTER))
    atomic_json(RUN / f"wave{wave}-complete.json", marker)
    log(f"Wave {wave} complete: {marker['seeds_per_input']} seeds for each of {COUNT:,} Train inputs")
    if wave == 2:
        atomic_json(RUN / "complete.json", marker)


def launch(cards, holders):
    db = database()
    data = read_inventory()
    workers = {}
    logs = []
    available = sorted(os.sched_getaffinity(0))
    if len(available) < 44:
        raise ValueError("Expected a 44-CPU allocation for folding, scoring and archive reuse")
    this_run = [sys.executable, "-u", str(Path(__file__).resolve())]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "POLARS_MAX_THREADS": "1"}
    next_publish = 0

    def start(name, cpus, command):
        file = (RUN / f"{name}.log").open("ab")
        logs.append(file)
        workers[name] = sp.Popen(["taskset", "-c", ",".join(map(str, cpus)), *command],
                                 stdout=file, stderr=sp.STDOUT, env=env)

    def start_folds(wave, fallback):
        names = []
        phase = "fill" if fallback else "new"
        for i, (card, holder) in enumerate(zip(cards, holders, strict=True)):
            check_gpu(card, holder)
            name = f"wave{wave}-{phase}-gpu{card}"
            command = [*this_run, "fold", str(card), str(holder), "--wave", str(wave)]
            if fallback:
                command.append("--include-held")
            start(name, available[24 + 2*i:26 + 2*i], command)
            names.append(name)
        return names

    def wait_phase(names, archive_name, planned):
        nonlocal next_publish
        while True:
            bad = [name for name, process in workers.items()
                   if not name.endswith("-archive") and process.poll() not in (None, 0)]
            if bad:
                raise RuntimeError(f"Worker exited unsuccessfully: {', '.join(bad)}")
            if time.monotonic() >= next_publish:
                publish()
                next_publish = time.monotonic() + 300
            folds_done = all(workers[name].poll() is not None for name in names)
            archive_done = archive_name is None or workers[archive_name].poll() is not None
            if folds_done and archive_done:
                pending = [path for path in SPOOL.iterdir() if path.name in planned
                           and not (FAILURES / f"score-{path.name}.json").exists()]
                if not pending:
                    if archive_name is not None and workers[archive_name].returncode:
                        log(f"{archive_name} exited early. Unverified bundles will be folded.")
                    return
            time.sleep(10)

    def stop(_signal, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, stop)
    try:
        for worker in range(12):
            start(f"score{worker:02d}", available[2*worker:2*worker + 2],
                  [*this_run, "score", str(worker)])
        for wave in (1, 2):
            planned = wave_grid(data["inputs"], wave)
            if planned <= committed_keys(db):
                marker = RUN / f"wave{wave}-complete.json"
                if not marker.is_file():
                    publish_wave(db, data, wave)
                continue
            log(f"Starting wave {wave}, seeds {wave_seeds(wave).start}–{wave_seeds(wave).stop - 1}")
            archive_name = f"wave{wave}-archive"
            start(archive_name, available[32:44], [sys.executable, "-u", str(RUN / "import_older.py"),
                                                   "--wave", str(wave), "--workers", "6"])
            wait_phase(start_folds(wave, False), archive_name, planned)
            remaining = planned - committed_keys(db)
            if remaining:
                retry_logs = FAILURES / "previous-attempts"
                retry_logs.mkdir(exist_ok=True)
                for key in remaining:
                    for kind in ("fold", "score"):
                        failed = FAILURES / f"{kind}-{key}.json"
                        if failed.exists():
                            failed.replace(retry_logs / f"wave{wave}-{time.time_ns()}-{failed.name}")
                log(f"Wave {wave} filling {len(remaining):,} remaining seed bundles")
                wait_phase(start_folds(wave, True), None, planned)
            missing = planned - committed_keys(db)
            if missing:
                publish()
                atomic_json(RUN / f"wave{wave}-missing.json", sorted(missing))
                raise RuntimeError(f"Wave {wave} has {len(missing)} unverified bundles. See {FAILURES}")
            publish_wave(db, data, wave)
    finally:
        for process in workers.values():
            if process.poll() is None:
                process.terminate()
        for process in workers.values():
            try:
                process.wait(timeout=10)
            except sp.TimeoutExpired:
                process.kill()
                process.wait()
        for file in logs:
            file.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "publish"):
        commands.add_parser(command)
    fold_cli = commands.add_parser("fold")
    fold_cli.add_argument("card", type=int)
    fold_cli.add_argument("holder", type=int)
    fold_cli.add_argument("--wave", type=int, choices=(1, 2), default=1)
    fold_cli.add_argument("--include-held", action="store_true")
    fold_cli.add_argument("--pilot", action="store_true")
    fold_cli.add_argument("--pilot-max-tokens", type=int)
    score_cli = commands.add_parser("score")
    score_cli.add_argument("worker", type=int)
    score_cli.add_argument("--pilot", action="store_true")
    launch_cli = commands.add_parser("launch")
    launch_cli.add_argument("--cards", type=int, nargs=3, required=True)
    launch_cli.add_argument("--holders", type=int, nargs=3, required=True)
    args = parser.parse_args()
    if args.command == "fold":
        fold(args.card, args.holder, args.wave, args.include_held, args.pilot, args.pilot_max_tokens)
    elif args.command == "score":
        score(args.worker, args.pilot)
    elif args.command == "launch":
        with prior.lock(LOCKS / "campaign.lock", blocking=False) as acquired:
            if acquired:
                launch(args.cards, args.holders)
            else:
                log("The three-GPU campaign is already running")
    elif args.command == "prepare":
        prepare()
    else:
        publish()
