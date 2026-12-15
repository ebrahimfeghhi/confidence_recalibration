"""Run full-head PAE epochs 3 and 4 after the original Issue #18 queue releases the GPUs."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
import sys
from time import monotonic, sleep
import traceback

from experiment_queue import AlderaanQueue, FULL, info, log, timestamp, write_json

QUEUE = "sabdab2-native-issue18-interleaved.service"
FALLBACK = "sabdab2-native-issue18-fallback.service"
WATCHDOG = "sabdab2-native-issue18-watchdog.service"
ACTIVE = {"active", "activating", "deactivating", "reloading"}


def active(unit):
    return info(unit)["ActiveState"] in ACTIVE


def await_handoff(prior):
    log("Waiting for the original queue to finish LoRA epoch 2, Val and random-500 Train.")
    while not (prior / "complete.json").is_file():
        if (prior / "watchdog-fallback-failed.json").is_file():
            raise RuntimeError(f"The original queue's fallback failed. See {prior / 'watchdog-fallback-failed.json'}")
        if not any(active(unit) for unit in (QUEUE, FALLBACK, WATCHDOG)):
            raise RuntimeError(f"The original queue exited without a completion receipt. See {prior / 'queue.log'}")
        sleep(15)
    deadline = monotonic() + 180
    while any(active(unit) for unit in (QUEUE, FALLBACK)):
        if monotonic() >= deadline:
            raise TimeoutError("The original queue did not exit after recording completion")
        sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--prior-state", type=Path, required=True)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--check-setup", action="store_true")
    args = parser.parse_args()
    queue = AlderaanQueue(args.native_dir, args.state_dir, sys.executable)
    queue.sources[FULL] = Path(__file__).resolve().parent
    queue.state.mkdir(parents=True, exist_ok=True)
    prior = args.prior_state.resolve()
    if not (prior / "gpu-group.lock").is_file():
        raise FileNotFoundError(prior / "gpu-group.lock")
    if args.check_setup:
        queue.preflight(live=False)
        queue.validate_stage(FULL, 2)
        log("Validated the full-head epoch-2 optimizer checkpoint and both evaluation reports.")
        return
    try:
        await_handoff(prior)
        with (prior / "gpu-group.lock").open("a") as lease:
            flock(lease, LOCK_EX | LOCK_NB)
            queue.preflight(live=False)
            for epoch in (3, 4):
                queue.stage(FULL, epoch)
            write_json(queue.state / "complete.json", {"finished": timestamp(), "arm": FULL,
                                                       "epochs": [3, 4]})
            log("Full-head epochs 3 and 4 and both uncropped checks per epoch are complete.")
    except Exception as error:
        write_json(queue.state / "failed.json", {"failed_at": timestamp(), "stage": queue.stage_name,
                                                 "reason": str(error), "traceback": traceback.format_exc()})
        log(f"Full-head extension stopped at {queue.stage_name}: {error}")
        raise


if __name__ == "__main__":
    main()
