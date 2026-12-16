"""Borrow one idle folding card at a verified bundle boundary."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
FOLD_UNIT = "sabdab2-pose15-waves.service"
LEASE_SECONDS = 3600


def command(*args):
    return sp.check_output(args, text=True, timeout=12).strip()


def process(pid):
    root = Path("/proc") / str(pid)
    try:
        stat = (root / "stat").read_text().rsplit(")", 1)[1].split()
        args = (root / "cmdline").read_bytes().decode().rstrip("\0").split("\0")
        return root.stat().st_uid, stat[0], stat[19], args
    except (FileNotFoundError, ProcessLookupError):
        return None


def children(pid):
    result = sp.run(["ps", "--ppid", str(pid), "-o", "pid="], capture_output=True, text=True, timeout=8)
    return [int(child) for child in result.stdout.split()]


def apps(device):
    rows = command("nvidia-smi", "-i", device, "--query-compute-apps=pid,used_memory",
                   "--format=csv,noheader,nounits")
    return {int(pid): int(memory) for pid, memory in csv.reader(rows.splitlines(), skipinitialspace=True)}


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def append_log(path, action, **values):
    with path.open("a") as output:
        print(json.dumps(dict(action=action, unix=time.time(), **values)), file=output, flush=True)


def verify_worker(info):
    current = process(info["pid"])
    return (current is not None and current[0] == os.getuid() and current[2] == info["ticks"]
            and current[3][2:6] == [info["script"], "fold", info["card"], str(info["holder"])])


def capacity():
    base = Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice"
    charged = int((base / "memory.current").read_text())
    usec = int((base / "cpu.stat").read_text().splitlines()[0].split()[1])
    with Path("/proc/meminfo").open() as handle:
        available = next(int(line.split()[1])*1024 for line in handle if line.startswith("MemAvailable:"))
    return charged, available, usec


def workers(ready):
    parent = int(command("systemctl", "--user", "show", FOLD_UNIT, "-p", "MainPID", "--value"))
    if parent <= 1:
        return
    script = str(ready.parent / "train_pose15/pose_dataset.py")
    for pid in children(parent):
        record = process(pid)
        if not record or record[0] != os.getuid():
            continue
        _, state, ticks, args = record
        if len(args) < 8 or args[2:4] != [script, "fold"] or args[6] != "--wave" or state == "T":
            continue
        card, holder, wave = args[4:6] + [args[7]]
        holder = int(holder)
        owner = process(holder)
        if not owner or owner[0] != os.getuid() or not any(
                arg.endswith("run_logging/gpu_hold.py") for arg in owner[3]):
            continue
        gpu = command("nvidia-smi", "-i", card, "--query-gpu=uuid", "--format=csv,noheader")
        logfile = Path(script).parent / f"wave{wave}-new-gpu{card}.log"
        if logfile.is_file() and apps(gpu).get(holder, 99999) <= 2048:
            yield dict(pid=pid, ticks=ticks, card=card, holder=holder, gpu=gpu,
                       script=script, logfile=str(logfile), wave=wave)


def last_unit(info):
    with Path(info["logfile"]).open("rb") as stream:
        stream.seek(max(0, stream.seek(0, 2)-262144))
        lines = stream.read().splitlines()
    mark = f" GPU {info['card']} folded ".encode()
    return next((line.decode() for line in reversed(lines) if mark in line), "")


def holder_only(info):
    current = apps(info["gpu"])
    return set(current) == {info["holder"]} and current[info["holder"]] <= 2048


def native_running(info):
    return any(row and row[1] != "Z" and Path(row[3][0]).name == "cf-af3"
               for row in (process(child) for child in children(info["pid"])))


def recover(state_path, events, wait_until_expired=False):
    while state_path.is_file():
        info = json.loads(state_path.read_text())
        lease = process(info["owner"])
        active = lease and lease[2] == info["owner_ticks"] and lease[1] != "Z"
        if wait_until_expired and active and time.time() < info["expires"]:
            time.sleep(5)
            continue
        if not verify_worker(info):
            append_log(events, "fold_worker_already_exited", gpu=info["card"])
            state_path.unlink(missing_ok=True)
            return
        fit_pid = info.get("fit_pid")
        fit = process(fit_pid) if fit_pid else None
        if (fit and fit[0] == os.getuid() and fit[1] != "Z"
                and fit[2] == info.get("fit_ticks") and str(HERE/"correction.py") in fit[3]):
            os.killpg(fit_pid, signal.SIGTERM)
            time.sleep(3)
            fit = process(fit_pid)
            if fit and fit[2] == info["fit_ticks"] and fit[1] != "Z":
                os.killpg(fit_pid, signal.SIGKILL)
            continue
        if native_running(info) or not holder_only(info):
            if not wait_until_expired:
                append_log(events, "release_waiting_for_exclusive_card", gpu=info["card"])
                return
            time.sleep(5)
            continue
        os.kill(info["pid"], signal.SIGCONT)
        for _ in range(15):
            worker = process(info["pid"])
            if not worker or worker[2] != info["ticks"] or worker[1] not in {"T", "t"}:
                break
            time.sleep(.2)
        append_log(events, "fold_resumed", gpu=info["card"], pid=info["pid"],
                   queue_ready=bool(worker and worker[2] == info["ticks"] and worker[1] in {"R", "S", "D"}),
                   native_fold_active=native_running(info) if worker else False,
                   last_completed_unit=last_unit(info))
        state_path.unlink(missing_ok=True)
        return


def borrow(ready, state_path, events):
    pool = list(workers(ready))
    start = {item["pid"]: last_unit(item) for item in pool}
    for _ in range(240):
        for info in pool:
            if not verify_worker(info) or native_running(info) or not holder_only(info):
                continue
            unit = last_unit(info)
            if not unit or unit == start[info["pid"]]:
                continue
            info.update(owner=os.getpid(), owner_ticks=process(os.getpid())[2],
                        expires=time.time()+LEASE_SECONDS, last_completed_unit=unit)
            atomic_json(state_path, info)
            result = sp.run(["systemd-run", "--user", "--quiet", "--collect",
                             "--unit=sabdab2-physics-rank-gpu-recovery", "-p", "CPUQuota=100%",
                             "-p", "MemoryMax=256M", sys.executable, str(Path(__file__).resolve()),
                             "--ready", str(ready), "--work", str(state_path.parent.parent.parent),
                             "--recover"], timeout=15)
            if result.returncode:
                state_path.unlink(missing_ok=True)
                raise RuntimeError("Independent lease recovery did not start")
            os.kill(info["pid"], signal.SIGSTOP)
            for _ in range(120):
                if not verify_worker(info):
                    raise RuntimeError("Original fold worker exited during handoff")
                if not native_running(info) and holder_only(info):
                    time.sleep(2)
                    if not native_running(info) and holder_only(info):
                        append_log(events, "leased", **info)
                        return info
                time.sleep(1)
            raise RuntimeError("Folding card did not clear while waiting for its final work")
        time.sleep(1)
    raise RuntimeError("No verified folding boundary reached; fit deferred")


def supervise(process_handle, info, events):
    last_t, previous = time.monotonic(), capacity()[2]
    while process_handle.poll() is None:
        now = time.monotonic()
        occupied, available, usage = capacity()
        cores = (usage-previous)/1e6/(now-last_t) if now-last_t >= 1 else 0
        if (time.time() >= info["expires"]-40 or
                occupied >= 190_000_000_000 or available <= 120_000_000_000 or cores >= 64):
            append_log(events, "fit_paused", gpu=info["card"], occupied_bytes=occupied,
                       available_bytes=available, cores=cores)
            raise RuntimeError("Fit reached the lease or resource threshold")
        if set(apps(info["gpu"])) - {info["holder"], process_handle.pid}:
            raise RuntimeError("Unexpected GPU occupant")
        last_t, previous = now, usage
        time.sleep(6)
    return process_handle.returncode


def run(ready, work, state_path, events):
    if state_path.exists():
        raise RuntimeError(f"GPU lease already recorded at {state_path}")
    if not (work/"audits/preflight/cache-complete.json").is_file():
        raise RuntimeError("The cache has not passed its complete audit")
    pause = work/"pause-reranker"
    if pause.is_file():
        append_log(events, "fit_deferred", reason="pause-reranker marker")
        print("Cache audit passed. Reranker fit is paused.", flush=True)
        return
    occupied, available, _ = capacity()
    if occupied >= 185_000_000_000 or available <= 130_000_000_000:
        raise RuntimeError("Insufficient capacity to prepare the fit")
    group = work/"runs"/"fulltrain12"
    base = [sys.executable, "-u", str(HERE/"correction.py"), "--ready", str(ready), "--work", str(work),
            "--out", str(group)]
    sp.run([*base, "--prepare"], check=True)
    if pause.is_file():
        append_log(events, "fit_deferred", reason="pause-reranker marker")
        print("Train-only preparation completed. Reranker fit is paused.", flush=True)
        return
    occupied, available, usec = capacity()
    started = time.monotonic()
    time.sleep(5)
    occupied, available, current = capacity()
    if (occupied >= 185_000_000_000 or available <= 130_000_000_000
            or (current-usec)/1e6/(time.monotonic()-started) >= 62):
        raise RuntimeError("Insufficient CPU/RAM headroom to borrow a GPU")
    try:
        info = borrow(ready, state_path, events)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": info["gpu"]}
        for batch in (8, 4, 2, 1):
            log = work/"audits/preflight"/f"fit-probe-b{batch}.log"
            with log.open("w") as output:
                fit = sp.Popen([*base, "--device", "cuda:0", "--batch", str(batch), "--probe"],
                               env=env, stdout=output, stderr=sp.STDOUT, start_new_session=True)
                info.update(fit_pid=fit.pid, fit_ticks=process(fit.pid)[2])
                atomic_json(state_path, info)
                result = supervise(fit, info, events)
            if result == 0:
                break
            if batch == 1 or "CUDA out of memory" not in log.read_text():
                raise RuntimeError(f"Fit preflight failed. See {log}")
        with (group/"fit.log").open("a") as output:
            fit = sp.Popen([*base, "--device", "cuda:0", "--batch", str(batch)], env=env,
                           stdout=output, stderr=sp.STDOUT, start_new_session=True)
            info.update(fit_pid=fit.pid, fit_ticks=process(fit.pid)[2])
            atomic_json(state_path, info)
            if supervise(fit, info, events):
                raise RuntimeError(f"Fit failed. See {group/'fit.log'}")
    finally:
        recover(state_path, events)
    decision = json.loads((group/"decision.json").read_text())
    if decision.get("train500_epoch") != decision["best_epoch"] or decision["completed_epochs"] != 12:
        raise RuntimeError("Training or random-500 audit did not complete")
    append_log(events, "fit_complete", gpu=info["card"], batch=batch, output=str(group))


if __name__ == "__main__":
    def interrupt(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    audits = args.work/"audits/preflight"
    state, log = audits/"gpu-lease.json", audits/"gpu-events.jsonl"
    if args.inspect:
        print(json.dumps(list(workers(args.ready)), indent=2))
    elif args.recover:
        recover(state, log, wait_until_expired=True)
    else:
        with (audits/"handoff.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.ready, args.work, state, log)
