"""Supervise account-wide RAM and CPU independently of the extraction service."""
import argparse
import json
import os
from pathlib import Path
import subprocess as sp
import time


def limits():
    account = Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice"
    used = int((account/"memory.current").read_text())
    cpu = int((account/"cpu.stat").read_text().splitlines()[0].split()[1])
    with Path("/proc/meminfo").open() as stream:
        free = next(int(line.split()[1])*1024 for line in stream if line.startswith("MemAvailable:"))
    return used, cpu, free


def systemctl(*args, check=True):
    return sp.run(["systemctl", "--user", *args], check=check, timeout=30)


def watch(unit, base_quota, path):
    _, prior_cpu, _ = limits()
    prior_time = time.monotonic()
    quota = base_quota
    good = 0
    with path.open("a", buffering=1) as log:
        while systemctl("is-active", "--quiet", unit, check=False).returncode == 0:
            time.sleep(10)
            used, cpu, ram = limits()
            now = time.monotonic()
            cores = (cpu-prior_cpu)/1e6/(now-prior_time)
            prior_cpu, prior_time = cpu, now
            status = dict(timestamp=time.time(), account_bytes=used, host_available_bytes=ram,
                          account_cores=round(cores, 2), extraction_quota=quota)
            if used >= 198_000_000_000 or ram < 100_000_000_000:
                print(json.dumps(dict(status, action="stop_cache_for_memory_pressure")), file=log)
                systemctl("stop", unit)
                return
            pressured = used >= 190_000_000_000 or ram < 120_000_000_000 or cores >= 60
            good = good+1 if used < 182_000_000_000 and ram > 140_000_000_000 and cores < 48 else 0
            desired = 100 if pressured else base_quota if good >= 3 else quota
            if desired != quota and systemctl("is-active", "--quiet", unit, check=False).returncode == 0:
                systemctl("set-property", "--runtime", unit, f"CPUQuota={desired}%")
                status.update(action="throttle" if desired < quota else "restore",
                              extraction_quota=desired)
                quota = desired
            print(json.dumps(status), file=log)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--base-quota", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    args=parser.parse_args()
    watch(args.unit, args.base_quota, args.log)
