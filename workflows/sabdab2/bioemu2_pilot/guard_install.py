"""Run only a supplied isolated install command, logging conservative disk/account peaks."""
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

root=Path(sys.argv[1]).resolve()
label=sys.argv[2]
command=sys.argv[3:]
cg=Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice")
threshold=18_000_000_000


def allocated():
    return int(sp.check_output(["du","-sB1",str(root)],text=True).split()[0])


def available():
    with Path("/proc/meminfo").open() as f:
        return next(int(line.split()[1])*1024 for line in f if line.startswith("MemAvailable:"))


peak=allocated()
cpu_initial=int((cg/"cpu.stat").read_text().splitlines()[0].split()[1])
clock_initial=time.monotonic()
if peak>=threshold or int((cg/"memory.current").read_text())>185_000_000_000 or available()<130_000_000_000:
    raise RuntimeError("Insufficient isolated workspace or account capacity")
with (root/"logs"/f"{label}.log").open("wb") as output:
    command_proc=sp.Popen(command,stdout=output,stderr=sp.STDOUT,start_new_session=True)
    try:
        while command_proc.poll() is None:
            disk=allocated()
            peak=max(peak,disk)
            ram=int((cg/"memory.current").read_text())
            if peak>=threshold or ram>=190_000_000_000 or available()<120_000_000_000:
                raise RuntimeError(f"Resource guard hit: allocated {peak} bytes, account RAM {ram}")
            time.sleep(2)
        if command_proc.returncode:
            raise RuntimeError(f"Install command failed ({command_proc.returncode}); see {output.name}")
    finally:
        if command_proc.poll() is None:
            os.killpg(command_proc.pid,signal.SIGTERM)
            try:command_proc.wait(10)
            except sp.TimeoutExpired:
                os.killpg(command_proc.pid,signal.SIGKILL)
                command_proc.wait()
        current=allocated()
        peak=max(peak,current)
        report=dict(sampled_peak_allocated_bytes=peak,final_allocated_bytes=current,
                    returncode=command_proc.returncode,
                    elapsed_seconds=time.monotonic()-clock_initial)
        (root/"logs"/f"{label}-usage.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report),flush=True)
