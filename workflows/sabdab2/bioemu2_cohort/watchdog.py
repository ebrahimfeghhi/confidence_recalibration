"""Independent server-side RAM and restoration watchdog. Never starts inference."""
import json
import os
from pathlib import Path
import subprocess as sp
import time

from launch_cohort import h, HERE, ROOT, OUTPUT, MAX_RAM, MAX_DISK


def status():
    return h.command('systemctl','--user','show',h.PILOT,'-p','ActiveState','--value')


def main():
    if not h.STATE.exists():return
    state=json.loads(h.STATE.read_text());current=status()
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    ram=int((cg/'memory.current').read_text())
    host=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    disk=int(h.command('du','-sB1',str(ROOT)).split()[0])
    h.log(f'Independent watchdog: {current}, account RAM {ram/1e9:.1f} GB, available host {host/1e9:.1f} GB, workspace {disk/1e9:.2f} GB')
    if current in ('active','activating'):
        if ram>=MAX_RAM or host<150e9 or disk>=MAX_DISK or time.time()-state['started']>=24*3600:
            h.log('Independent resource/time guard requested safe stop')
            sp.run(['systemctl','--user','stop','--no-block',h.PILOT],check=True,timeout=20)
        return
    if current=='deactivating':return # ExecStopPost is restoring/publishing.
    # An inactive/failed unit has no remaining worker processes; the idempotent
    # restorer and publisher can recover if ExecStopPost did not finish.
    if not state.get('restored') or not (OUTPUT/'published.json').exists():
        sp.run([str(ROOT/'cuda-env/bin/python'),'-B',str(HERE/'finalize_cohort.py')],check=True,timeout=540)
    else:
        sp.run(['systemctl','--user','stop','bioemu2-cohort25-watchdog.timer','bioemu2-cohort25-fallback.timer'],check=False,timeout=20)


if __name__=='__main__':main()
