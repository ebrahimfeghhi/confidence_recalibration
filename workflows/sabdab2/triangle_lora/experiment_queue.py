"""Run the two PAE arms one epoch at a time on the same three Alderaan GPUs."""

import argparse
from datetime import datetime
from decimal import Decimal, InvalidOperation
from fcntl import LOCK_EX, LOCK_NB, flock
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
import traceback
from zoneinfo import ZoneInfo

LORA = "triangle-lora"
FULL = "full-head"
ARMS = (LORA, FULL)
GPUS = ("3", "4", "7")
UNIT_LORA = "sabdab2-native-triangle-lora-epochs2.service"
UNIT_OLD_FULL = "sabdab2-native-full-head-lr1e4-epoch1.service"
STEPS = 1068
COHORTS = {"val": (364, 502, 75300), "train_random500": (500, 918, 137700)}
METRICS = ("pooled_val_top1_dockq", "pooled_val_spearman", "within_seed_val_spearman")
REPORT_KEYS = ("selected_mean_dockq", "spearman_across_seeds", "within_seed_spearman")
PEAK = {LORA: (1e-3, 1e-4), FULL: (1e-4,)}


def timestamp():
    return datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")


def log(message):
    print(f"{timestamp()} {message}", flush=True)


def systemd(*args, timeout=15):
    return subprocess.check_output(["systemctl", "--user", *args], text=True, timeout=timeout).strip()


def info(unit):
    properties = systemd("show", unit, "-p", "ActiveState", "-p", "MainPID", "-p", "ControlGroup")
    return dict(line.split("=", 1) for line in properties.splitlines())


def write_json(path, value):
    with NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}-", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(value, file, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(), parse_float=Decimal)


def required_decimal(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"Expected a numeric comparison metric, found {value!r}")
    try:
        answer = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid evaluation metric {value!r}") from exc
    if not answer.is_finite():
        raise ValueError(f"Nonfinite evaluation metric {value!r}")
    return answer


def metrics(report):
    tuned = report["fine_tuned"]
    within = report["within_seed"]["fine_tuned"]
    return tuple(required_decimal(value) for value in
                 (tuned[REPORT_KEYS[0]], tuned[REPORT_KEYS[1]], within[REPORT_KEYS[2]]))


def selection(reports):
    values = {arm: metrics(reports[arm]) for arm in ARMS}
    winner = max(ARMS, key=lambda arm: (*values[arm], arm == LORA))
    remaining = FULL if winner == LORA else LORA
    basis = next((name for name, first, second in zip(METRICS, values[LORA], values[FULL], strict=True)
                  if first != second), "exact_tie_prioritize_lora")
    decision = {
        "winner": winner, "remaining": remaining, "decided_by": basis,
        "val_epoch1": {arm: dict(zip(METRICS, map(str, result), strict=True)) for arm, result in values.items()},
    }
    return decision


def run_order(stage, val, record):
    stage(LORA, 1)
    stage(FULL, 1)
    decision = selection({arm: val(arm) for arm in ARMS})
    record(decision)
    stage(decision["winner"], 2)
    stage(decision["remaining"], 2)
    return decision


class AlderaanQueue:
    def __init__(self, native, state, python):
        self.native = native.resolve()
        self.state = state.resolve()
        self.python = python
        self.ready = self.native.parent
        self.lora = self.native / "crop768-triangle-lora-epochs2"
        self.full = self.native / "crop768-full-head-lr1e-4-epoch1"
        self.checkpoints = {LORA: self.lora / "checkpoints", FULL: self.full / "checkpoints-epochs2-adam"}
        self.sources = {arm: work / "source/workflows/sabdab2/triangle_lora"
                        for arm, work in ((LORA, self.lora), (FULL, self.full))}
        self.runtimes = {arm: work / "runtime-pose-crop-v1/workflows/sabdab2"
                         for arm, work in ((LORA, self.lora), (FULL, self.full))}
        self.library = {LORA: self.lora / "libcuda_triangle_lora.so",
                        FULL: self.native / "libcuda_pae_streamed_eval.so"}
        self.manifest = self.ready / "first-run/manifest.json"
        self.cohort = self.native / "train-eval-random500.json"
        self.shipped = Path.home() / "checkpoint/protenix-v2.pt"
        self.bundle = self.ready.parent / "cuda_weights/af3am-protenix2"
        self.stage_name = "startup"

    def report_path(self, arm, split, epoch):
        return self.checkpoints[arm] / f"{split}_epoch{epoch:02d}.json"

    def validate_report(self, arm, split, epoch):
        path = self.report_path(arm, split, epoch)
        report = read_json(path)
        count = tuple(report[name] for name in ("distinct_inputs", "examples", "pose_rows"))
        if count != COHORTS[split]:
            raise ValueError(f"{path} has unexpected evaluation counts {count}")
        required_decimal(report["mean_pae_loss"])
        metrics(report)
        if not path.with_suffix(".csv").is_file() or not path.with_suffix(".csv").stat().st_size:
            raise FileNotFoundError(f"Missing uncropped scores for {path}")
        return report

    def validate_stage(self, arm, epoch):
        import torch

        output = self.checkpoints[arm]
        for suffix in ("-half", ""):
            path = output / f"epoch{epoch:02d}{suffix}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            expected = epoch * STEPS - (STEPS // 2 if suffix else 0)
            optimizer = checkpoint["optimizer"]
            rates = tuple(group["lr"] for group in optimizer["param_groups"])
            steps = {int(parameter["step"]) for parameter in optimizer["state"].values()}
            if checkpoint["step"] != expected or steps != {expected} or rates != PEAK[arm]:
                raise ValueError(f"{path} does not contain optimizer step {expected} at peak LR {PEAK[arm]}")
        for split in COHORTS:
            self.validate_report(arm, split, epoch)

    def lora_worker_pidfd(self):
        unit = info(UNIT_LORA)
        if unit.get("ActiveState") != "active" or not unit.get("ControlGroup"):
            raise RuntimeError(f"The original LoRA service is not active: {unit}")
        cgroup = Path("/sys/fs/cgroup") / unit["ControlGroup"].lstrip("/")
        expected = os.fsencode(self.sources[LORA] / "train_triangles.py")
        for candidate in (cgroup / "cgroup.procs").read_text().split():
            process = Path("/proc") / candidate
            try:
                command = (process / "cmdline").read_bytes().split(b"\0")
                environment = (process / "environ").read_bytes().split(b"\0")
                if (process.stat().st_uid == os.getuid() and expected in command and b"RANK=1" in environment):
                    return os.pidfd_open(int(candidate))
            except (FileNotFoundError, ProcessLookupError):
                continue
        raise RuntimeError("Could not identify rank 1 of the original LoRA training service")

    def preflight(self, live=True):
        for path in (self.manifest, self.cohort, self.shipped, *self.library.values(),
                     self.lora / "checkpoints/gpu-preflight.json", self.full / "cpu-preflight.ok",
                     self.full / "cpu-preflight-shared-batches.log"):
            if not path.is_file():
                raise FileNotFoundError(path)
        for arm in ARMS:
            if not (self.sources[arm] / "train_triangles.py").is_file():
                raise FileNotFoundError(self.sources[arm])
            if not (self.runtimes[arm] / "eval_metrics.py").is_file():
                raise FileNotFoundError(self.runtimes[arm])
        if live:
            fd = self.lora_worker_pidfd()
            os.close(fd)
            if self.report_path(LORA, "train_random500", 1).exists():
                raise RuntimeError("The active LoRA job is already at the handoff boundary")

    def observed_lora_epoch2(self):
        return any(line.startswith("epoch 2 update ") for line in
                   (self.lora / "queue.log").read_text().splitlines())

    def finish_live_lora_epoch1(self):
        path = self.report_path(LORA, "train_random500", 1)
        handoff = self.state / "original-lora-epoch1-handoff.json"
        if handoff.is_file():
            if info(UNIT_LORA)["ActiveState"] in {"active", "activating", "deactivating"}:
                raise RuntimeError("Original LoRA handoff exists while its service remains active")
            return
        fd = self.lora_worker_pidfd()
        parked = False
        try:
            log("Watching original LoRA epoch 1. Waiting for its uncropped Train summary.")
            next_health_check = 0.0
            while not path.is_file():
                if monotonic() >= next_health_check:
                    unit = info(UNIT_LORA)
                    if unit["ActiveState"] != "active":
                        raise RuntimeError(f"Original LoRA exited before completing epoch 1: {unit}")
                    next_health_check = monotonic() + 10
                sleep(.05 if path.with_suffix(".csv").exists() else 2)

            # The pooled JSON is first published after all evaluation ranks
            # finish inference. Park one worker while rank 0 finishes the
            # within-seed report. Rank 1 cannot contribute to any next update.
            signal.pidfd_send_signal(fd, signal.SIGSTOP)
            parked = True
            if "within_seed" in read_json(path):
                raise RuntimeError("The final Train report was published before the epoch-1 GPU gate was armed")
            log("Parked original LoRA rank 1 after epoch-1 Train inference. Finishing its metrics.")
            deadline = monotonic() + 300
            while "within_seed" not in read_json(path):
                if monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for the final within-seed report at {path}")
                if monotonic() >= next_health_check:
                    if info(UNIT_LORA)["ActiveState"] != "active":
                        raise RuntimeError("Original LoRA exited while publishing epoch-1 metrics")
                    next_health_check = monotonic() + 10
                sleep(.1)
            self.validate_stage(LORA, 1)
            if self.observed_lora_epoch2():
                raise RuntimeError("Original LoRA logged an epoch-2 optimizer update before the handoff")
            log("LoRA epoch-1 checkpoint and both reports verified. Stopping the original service at the boundary.")
            systemd("stop", UNIT_LORA, timeout=120)
            parked = False
            if self.observed_lora_epoch2():
                raise RuntimeError("Original LoRA logged an epoch-2 optimizer update during shutdown")
            write_json(handoff, {"epoch": 1, "step": STEPS, "finished": timestamp()})
        except BaseException:
            if parked:
                systemd("stop", UNIT_LORA, timeout=120)
            raise
        finally:
            os.close(fd)

    def start_stage(self, arm, epoch, *, recover_lora=False):
        if recover_lora and (arm, epoch) != (LORA, 2):
            raise ValueError("Boundary recovery can only finish LoRA through epoch 2")
        if info(UNIT_LORA)["ActiveState"] in {"active", "activating", "deactivating"}:
            raise RuntimeError("The original LoRA worker still owns the GPU group")
        if info(UNIT_OLD_FULL)["ActiveState"] in {"active", "activating", "deactivating"}:
            raise RuntimeError("The old full-head queue is still enabled")
        source = self.sources[arm]
        output = self.checkpoints[arm]
        output.mkdir(parents=True, exist_ok=True)
        arguments = [
            "--workflow", str(self.runtimes[arm]), "--manifest", str(self.manifest),
            "--train-cohort", str(self.cohort), "--shipped", str(self.shipped),
            "--native-bundle", str(self.bundle), "--output", str(output),
            "--library", str(self.library[arm]),
        ]
        if arm == FULL:
            arguments.extend(("--scope", FULL, "--through-epoch", str(epoch)))
        trainer = [str(source / "train_triangles.py"), *arguments]
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "LAYERNORM_TYPE": "openfold"}
        def cards():
            return subprocess.check_output(
                [self.python, str(source / "wait_cards.py"), "--timeout", "7200", *GPUS],
                env=env, text=True, timeout=7250,
            ).strip()

        if arm == FULL and epoch == 1 and not (output / "gpu-preflight.json").is_file():
            gpu = cards().split(",")[0]
            log("Running the full-head Adam and corrected-crop GPU preflight.")
            subprocess.run([self.python, *trainer, "--smoke", FULL],
                           env={**env, "CUDA_VISIBLE_DEVICES": gpu}, check=True)
            smoke = read_json(output / "gpu-preflight.json")
            if (smoke["optimizer"], smoke["weight_decay"], smoke["peak_lr"]) != (
                "Adam", Decimal("1e-8"), Decimal("1e-4")
            ):
                raise ValueError(f"Full-head smoke used unexpected optimizer settings: {smoke}")
        if epoch > 1 and not recover_lora:
            self.validate_stage(arm, epoch - 1)
        from_epoch = f"epoch{epoch:02d}-half.pt"
        checkpoint = next((path for path in (
            output / f"epoch{epoch:02d}.pt", output / from_epoch,
            output / f"epoch{epoch - 1:02d}.pt" if epoch > 1 else output / ".no-checkpoint",
            output / "epoch01-half.pt" if recover_lora else output / ".no-half-checkpoint",
        ) if path.is_file()), None)
        if epoch > 1 and checkpoint is None:
            raise FileNotFoundError(f"Epoch {epoch} requires a resumable checkpoint")
        if checkpoint:
            trainer.extend(("--resume", str(checkpoint)))
        devices = cards()
        available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable:"))
        if available <= 300_000_000:
            raise RuntimeError(f"Insufficient available host RAM: {available:,} KiB")
        log(f"Starting {arm} epoch {epoch} on GPUs {', '.join(GPUS)}"
            + (f" from {checkpoint.name} with saved optimizer state." if checkpoint else " from shipped weights."))
        subprocess.run(
            [self.python, "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node=3", "--max_restarts=0", *trainer],
            env={**env, "CUDA_VISIBLE_DEVICES": devices}, check=True,
        )

    def stage(self, arm, epoch):
        self.stage_name = f"{arm}-epoch{epoch}"
        mark = self.state / f"{self.stage_name}.json"
        if not mark.is_file():
            if arm == LORA and epoch == 1:
                self.finish_live_lora_epoch1()
            else:
                self.start_stage(arm, epoch)
        self.validate_stage(arm, epoch)
        if not mark.is_file():
            write_json(mark, {"arm": arm, "epoch": epoch, "step": epoch * STEPS, "finished": timestamp()})
        log(f"{arm} epoch {epoch}, Val and random-500 Train are complete.")

    def record(self, decision):
        self.stage_name = "compare-epoch1-val"
        path = self.state / "epoch1-selection.json"
        if path.is_file():
            if read_json(path)["selection"] != decision:
                raise ValueError("The saved selection differs from the epoch-1 reports")
        else:
            write_json(path, {"decided_at": timestamp(), "selection": decision})
        log(f"Epoch-1 selection {json.dumps(decision)}")

    def comparison_report(self, arm):
        self.stage_name = "compare-epoch1-val"
        return self.validate_report(arm, "val", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", required=True, type=Path)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--check-setup", action="store_true")
    args = parser.parse_args()
    queue = AlderaanQueue(args.native_dir, args.state_dir, sys.executable)
    queue.state.mkdir(parents=True, exist_ok=True)
    if args.check_setup:
        queue.preflight()
        log("Checked both arm sources, checkpoints, pinned datasets and the live LoRA worker.")
        return
    with (queue.state / "gpu-group.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        try:
            if info(UNIT_OLD_FULL)["ActiveState"] in {"active", "activating", "deactivating"}:
                raise RuntimeError("Disable the old full-head waiter before running this queue")
            queue.preflight(live=not (queue.state / "original-lora-epoch1-handoff.json").is_file())
            decision = run_order(queue.stage, queue.comparison_report, queue.record)
            for arm in ARMS:
                for epoch in (1, 2):
                    queue.validate_stage(arm, epoch)
            write_json(queue.state / "complete.json", {"finished": timestamp(), "selection": decision})
            log("All four training epochs and all eight uncropped evaluation reports are complete.")
        except BaseException as error:
            write_json(queue.state / "failed.json", {
                "failed_at": timestamp(), "stage": queue.stage_name,
                "reason": str(error), "traceback": traceback.format_exc(),
            })
            log(f"Queue stopped at {queue.stage_name}: {error}")
            raise


if __name__ == "__main__":
    main()
