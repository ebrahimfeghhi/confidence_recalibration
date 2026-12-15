"""Watch the reserved GPU group and recover an idle Issue #18 handoff."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

import pynvml as nv

from experiment_queue import (ARMS, COHORTS, FULL, GPUS, LORA, STEPS, UNIT_LORA, UNIT_OLD_FULL,
                              AlderaanQueue, info, log, read_json, systemd, timestamp, write_json)
from wait_cards import holder

PRIMARY = "sabdab2-native-issue18-interleaved.service"
FALLBACK = "sabdab2-native-issue18-fallback.service"
IDLE_SECONDS = 30 * 60
SAMPLE_SECONDS = 10
ACTIVE = frozenset(("active", "activating", "deactivating", "reloading"))


class IdleWindow:
    def __init__(self):
        self.since = None
        self.last_sample = None

    def observe(self, now, clients):
        if self.last_sample is not None and now - self.last_sample > 2 * SAMPLE_SECONDS:
            self.since = None
        self.last_sample = now
        if any(clients.values()):
            self.since = None
            return 0.0
        if self.since is None:
            self.since = now
        return now - self.since

    def eligible(self, now):
        return self.since is not None and now - self.since > IDLE_SECONDS


def clients_on_group(handles):
    clients = {}
    for card, handle in handles.items():
        processes = {p.pid for query in (nv.nvmlDeviceGetComputeRunningProcesses,
                                         nv.nvmlDeviceGetGraphicsRunningProcesses)
                     for p in query(handle)}
        clients[card] = sorted(pid for pid in processes if not holder(pid))
    return clients


def recoverable(queue):
    checkpoint = queue.checkpoints[LORA]
    if not any((checkpoint / filename).is_file() for filename in
               ("epoch01-half.pt", "epoch01.pt", "epoch02-half.pt", "epoch02.pt")):
        return "no LoRA checkpoint is available for a resume"
    if info(UNIT_LORA)["ActiveState"] in ACTIVE and not (
        (checkpoint / "epoch01.pt").is_file()
        and queue.report_path(LORA, "train_random500", 1).with_suffix(".csv").is_file()
    ):
        return "the original LoRA service has not finished epoch-1 inference"
    if info(UNIT_OLD_FULL)["ActiveState"] in ACTIVE:
        return "the superseded full-head waiter is still active"
    return None


def validate_existing(queue, arm, epoch):
    try:
        for split in COHORTS:
            if "within_seed" not in read_json(queue.report_path(arm, split, epoch)):
                return False
        queue.validate_stage(arm, epoch)
    except FileNotFoundError:
        return False
    return True


def mark_stage(queue, arm, epoch):
    stage = f"{arm}-epoch{epoch}"
    queue.validate_stage(arm, epoch)
    path = queue.state / f"{stage}.json"
    if not path.is_file():
        write_json(path, {"arm": arm, "epoch": epoch, "step": epoch * STEPS, "finished": timestamp(),
                          "mode": "watchdog-fallback"})
    log(f"{arm} epoch {epoch}, Val and random-500 Train are complete.")


def recover(queue):
    with (queue.state / "gpu-group.lock").open("a") as lease:
        flock(lease, LOCK_EX | LOCK_NB)
        try:
            if queue.state.joinpath("complete.json").is_file():
                return
            if info(PRIMARY)["ActiveState"] in ACTIVE or info(UNIT_LORA)["ActiveState"] in ACTIVE:
                raise RuntimeError("A previous queue still owns the GPU group")
            queue.preflight(live=False)
            queue.stage_name = "fallback-lora-through-epoch2"
            if not validate_existing(queue, LORA, 2):
                queue.start_stage(LORA, 2, recover_lora=True)
            for epoch in (1, 2):
                mark_stage(queue, LORA, epoch)
            for epoch in (1, 2):
                queue.stage_name = f"fallback-full-head-epoch{epoch}"
                if validate_existing(queue, FULL, epoch):
                    mark_stage(queue, FULL, epoch)
                else:
                    queue.stage(FULL, epoch)
            for arm in ARMS:
                for epoch in (1, 2):
                    queue.validate_stage(arm, epoch)
            write_json(queue.state / "complete.json", {"finished": timestamp(), "mode": "watchdog-fallback"})
            log("Fallback finished LoRA and full-head PAE through epoch 2 with all uncropped evaluations.")
        except BaseException as error:
            write_json(queue.state / "watchdog-fallback-failed.json", {
                "failed_at": timestamp(), "stage": queue.stage_name, "reason": str(error),
            })
            log(f"Fallback stopped at {queue.stage_name}: {error}")
            raise


def launch_fallback(queue, handles, idle_seconds):
    if any(clients_on_group(handles).values()):
        return False
    blocked = recoverable(queue)
    if blocked:
        return False
    if (queue.state / "complete.json").is_file():
        return False
    log(f"GPUs 3, 4 and 7 have been observed free of non-holder processes for {idle_seconds:.0f}s. "
        "Switching to LoRA-first recovery.")
    for unit in (PRIMARY, UNIT_LORA):
        if info(unit)["ActiveState"] in ACTIVE:
            if any(clients_on_group(handles).values()):
                log("GPU activity returned before stopping a waiting service. Deferring recovery.")
                return False
            systemd("stop", unit, timeout=120)
    if any(clients_on_group(handles).values()):
        log("GPU activity returned before starting recovery. Waiting for another full idle window.")
        return False
    output = queue.state / "fallback.log"
    result = subprocess.run(
        ["systemd-run", "--user", "--unit", FALLBACK.removesuffix(".service"),
         "--description", "Issue 18 GPU watchdog recovery", "-p", "MemoryHigh=64G",
         "-p", "MemoryMax=200G", "-p", "TasksMax=256", "-p", "OOMPolicy=continue",
         "-p", f"StandardOutput=append:{output}", "-p", f"StandardError=append:{output}",
         "--setenv", "PYTHONDONTWRITEBYTECODE=1", "--setenv", "OMP_NUM_THREADS=1",
         "--setenv", "OPENBLAS_NUM_THREADS=1", "--setenv", "MKL_NUM_THREADS=1",
         "--setenv", "LAYERNORM_TYPE=openfold", queue.python, str(Path(__file__).resolve()),
         "--native-dir", str(queue.native), "--state-dir", str(queue.state), "--recover"],
        check=True, text=True, capture_output=True, timeout=30,
    )
    write_json(queue.state / "watchdog-fallback-request.json", {
        "requested_at": timestamp(), "idle_seconds": idle_seconds,
        "reason": "all three GPUs had only holders for more than 30 minutes",
        "order": ["finish LoRA through epoch 2", "finish full-head PAE through epoch 2"],
        "service": FALLBACK,
    })
    log(result.stderr.strip() or f"Started {FALLBACK}")
    return True


def watch(queue):
    clock = IdleWindow()
    next_status = 0.0
    nv.nvmlInit()
    try:
        handles = {card: nv.nvmlDeviceGetHandleByIndex(int(card)) for card in GPUS}
        while True:
            if (queue.state / "complete.json").is_file():
                log("Both arms and their evaluations are complete. Watchdog exiting.")
                return
            try:
                clients = clients_on_group(handles)
            except nv.NVMLError as error:
                clock = IdleWindow()
                log(f"Could not inspect all assigned GPUs. Resetting the idle observation: {error}")
                sleep(SAMPLE_SECONDS)
                continue
            now = monotonic()
            idle_seconds = clock.observe(now, clients)
            reporting = now >= next_status
            if reporting:
                summary = {card: pids or "holders only or empty" for card, pids in clients.items()}
                log(f"GPU check {json.dumps(summary)}. Group idle for {idle_seconds:.0f}s.")
                next_status = now + IDLE_SECONDS
            if clock.eligible(now) and not (queue.state / "watchdog-fallback-request.json").is_file():
                blocked = recoverable(queue)
                if blocked:
                    if reporting or idle_seconds < IDLE_SECONDS + SAMPLE_SECONDS:
                        log(f"Fallback deferred: {blocked}.")
                elif info(FALLBACK)["ActiveState"] not in ACTIVE:
                    try:
                        launched = launch_fallback(queue, handles, idle_seconds)
                    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
                        log(f"Fallback could not start safely: {error}. A fresh idle window is required.")
                        launched = False
                    clock = IdleWindow()
                    if launched:
                        next_status = 0.0
            sleep(SAMPLE_SECONDS)
    finally:
        nv.nvmlShutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--check", action="store_true", help="print a single GPU process check and exit")
    args = parser.parse_args()
    queue = AlderaanQueue(args.native_dir, args.state_dir, sys.executable)
    if args.check:
        nv.nvmlInit()
        try:
            handles = {card: nv.nvmlDeviceGetHandleByIndex(int(card)) for card in GPUS}
            print(json.dumps(clients_on_group(handles)))
        finally:
            nv.nvmlShutdown()
    elif args.recover:
        recover(queue)
    else:
        watch(queue)


if __name__ == "__main__":
    main()
