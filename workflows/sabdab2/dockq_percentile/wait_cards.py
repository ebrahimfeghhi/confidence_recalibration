"""Resolve reserved GPU UUIDs after their only clients are this user's holders."""

import argparse
import os
from pathlib import Path
import sys
from time import monotonic, sleep

import pynvml as nv


def holder(pid):
    process = Path("/proc") / str(pid)
    try:
        return process.stat().st_uid == os.getuid() and any(
            Path(os.fsdecode(arg)).name == "gpu_hold.py"
            for arg in (process / "cmdline").read_bytes().split(b"\0")
        )
    except OSError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cards", type=int, nargs="+")
    parser.add_argument("--timeout", type=int, required=True)
    args = parser.parse_args()
    if len(set(args.cards)) != len(args.cards) or any(card < 0 for card in args.cards):
        parser.error("GPU indices must be distinct and nonnegative")
    deadline = monotonic() + args.timeout
    nv.nvmlInit()
    try:
        handles = {card: nv.nvmlDeviceGetHandleByIndex(card) for card in args.cards}
        previous = None
        while True:
            busy = {}
            for card, handle in handles.items():
                processes = {p.pid for query in (nv.nvmlDeviceGetComputeRunningProcesses,
                                                  nv.nvmlDeviceGetGraphicsRunningProcesses)
                             for p in query(handle)}
                other = sorted(pid for pid in processes if not holder(pid))
                if other:
                    busy[card] = other
            if not busy:
                print(",".join(os.fsdecode(nv.nvmlDeviceGetUUID(handle)) for handle in handles.values()))
                return
            if monotonic() >= deadline:
                raise RuntimeError(f"Reserved GPU(s) still have other clients: {busy}")
            if busy != previous:
                print(f"Waiting for GPU jobs: {busy}", file=sys.stderr, flush=True)
                previous = busy
            sleep(15)
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
