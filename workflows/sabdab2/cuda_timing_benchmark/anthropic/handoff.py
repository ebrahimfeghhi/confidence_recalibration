"""Safely suspend issue #41, run only the isolated benchmark, and restore BioEmu2."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
from prepare import atomic,digest

HOME=Path.home();F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight';D=F/'training_ready/anthropic-protenix-timing';B=F/'training_ready/issue41-bioemu2-cluster222';PY=HOME/'Protenix/.venv/bin/python';RUN=D/'handoff';STATE=RUN/'state.json';UNIT='anthropic-protenix-timing.service';BIO='issue41-bioemu2.service';CARDS=(3,4,7);HELPER=HOME/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py';STOP_GUARD=F/'train_pose15/stop_after_wave.json'


def helper():
    spec=importlib.util.spec_from_file_location('timing_handoff',HELPER);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);h.OUTPUT=RUN;h.STATE=STATE;h.PILOT=UNIT;return h


def system(*args,check=True,timeout=60):return sp.run(['systemctl','--user',*args],check=check,timeout=timeout)
def active(unit):return sp.run(['systemctl','--user','is-active','--quiet',unit],timeout=15).returncode==0


def wait_until(test,seconds,reason):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        if test():return
        time.sleep(3)
    raise RuntimeError(reason)


def start_health():
    if not active('issue41-health.timer'):
        sp.run(['systemd-run','--user','--unit=issue41-health','--on-active=30min','--on-unit-active=30min','--timer-property=AccuracySec=10s','--property=CPUQuota=150%','--property=MemoryMax=4G','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=OMP_NUM_THREADS=1',str(PY),str(B/'health41.py')],check=True,timeout=30)


def restore_bioemu():
    RUN.mkdir(exist_ok=True)
    with (RUN/'restore.lock.bio').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (RUN/'resume_verified.json').exists():return
        h=helper()
        if STATE.exists() and not json.loads(STATE.read_text()).get('restored'):h.restore()
        if not active(BIO):
            old=json.loads((B/'run/handoff.json').read_text());assert old.get('verified_after_restore'),old
            assert h.active(h.UNIT) and digest(STOP_GUARD)==old['stop_guard_sha256_before']
            system('reset-failed',BIO,check=False)
            sp.run(['systemd-run','--user','--unit=issue41-bioemu2','--property=CPUQuota=2800%','--property=MemoryMax=85G','--property=TimeoutStopSec=750',f'--property=ExecStopPost={PY} {B}/run41.py restore','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=PYTHONUNBUFFERED=1',str(PY),str(B/'run41.py'),'run','--approved','--cards','3','4','7'],check=True,timeout=30)
        if not active('issue41-geometry.service'):
            system('reset-failed','issue41-geometry.service',check=False)
            sp.run(['systemd-run','--user','--unit=issue41-geometry','--property=CPUQuota=800%','--property=MemoryMax=22G','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=PYTHONUNBUFFERED=1',str(HOME/'bioemu2-issue24/cuda-env/bin/python'),str(B/'geometry41.py')],check=True,timeout=30)
        start_health()
        def resumed():
            s=json.loads((B/'run/handoff.json').read_text());p=[json.loads(x.read_text()) for x in (B/'run').glob('gpu*/progress.json')]
            return active(BIO) and s.get('status')=='running' and len(p)==3 and all(x['began']>=s['gpu_start'] and x['predictions']>0 for x in p)
        wait_until(resumed,600,'BioEmu2 did not verify new work on all three GPUs.')
        atomic(RUN/'resume_verified.json',dict(time=time.time(),state='bioemu2_running',workers=[json.loads(p.read_text()) for p in (B/'run').glob('gpu*/progress.json')]))
        print('BioEmu2 restored with new committed predictions on all three cards',flush=True)


def execute(native_only=False):
    assert active(BIO) and active('issue41-health.timer');RUN.mkdir(exist_ok=True);assert not STATE.exists() and not (RUN/'resume_verified.json').exists()
    h=helper();p=None
    pattern='cuda/*/*/*/complete.json' if native_only else '*/*/*/*/complete.json'
    expected=108 if native_only else 216
    try:
        system('stop','issue41-health.timer');wait_until(lambda:not active('issue41-health.service'),120,'Publisher did not drain')
        system('stop','issue41-geometry.service',check=False);(B/'stop_requested').touch()
        wait_until(lambda:not active(BIO),600,'BioEmu2 replica boundary did not drain')
        old=json.loads((B/'run/handoff.json').read_text());assert old.get('verified_after_restore') and old['status']=='paused',old
        state=dict(approved=True,start_time=time.time(),cards={},restored=False,status='draining_folding',before=h.snapshot(),stop_guard_sha256_before=digest(STOP_GUARD));atomic(STATE,state)
        for c in CARDS:h.pause_card(c,state)
        assert all(h.gpu_status()[c]['pids']=={h.CARDS[c]} for c in CARDS)
        state.update(status='benchmark',benchmark_start=time.time());atomic(STATE,state)
        cmd=[str(D/'venv/bin/python'),str(D/'run_parallel.py'),str(D),'--gpus',*map(str,CARDS),'--holders',*[str(h.CARDS[c]) for c in CARDS],'--backend','cuda' if native_only else 'both','--approved']
        with (RUN/'benchmark.log').open('w') as f:
            p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        while p.poll() is None:
            assert h.active(h.UNIT) and digest(STOP_GUARD)==state['stop_guard_sha256_before']
            atomic(RUN/'heartbeat.json',dict(time=time.time(),completed=len(list((D/'results').glob(pattern)))))
            time.sleep(5)
        assert p.returncode==0 and len(list((D/'results').glob(pattern)))==expected
        state.update(status='complete',benchmark_end=time.time());atomic(STATE,state)
    except BaseException as e:
        if p is not None and p.poll() is None:
            p.terminate()
            try:p.wait(90)
            except sp.TimeoutExpired:p.kill();p.wait()
        if STATE.exists():
            state=json.loads(STATE.read_text());state.update(status='failed',failure=repr(e));atomic(STATE,state)
        else:atomic(RUN/'failure.json',dict(error=repr(e),time=time.time()))
        raise
    finally:
        restore_bioemu()


def watchdog():
    if (RUN/'resume_verified.json').exists():return
    if not active(UNIT):
        if STATE.exists():restore_bioemu()
        return
    if not STATE.exists():return
    s=json.loads(STATE.read_text());p=RUN/'heartbeat.json';latest=max(p.stat().st_mtime if p.exists() else 0,s.get('benchmark_start',s['start_time']))
    if time.time()-latest>900:system('stop',UNIT,check=False,timeout=900);restore_bioemu()


if __name__=='__main__':
    def interrupted(sig,frame):raise SystemExit(f'Signal {sig}')
    signal.signal(signal.SIGTERM,interrupted)
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','restore','watchdog']);p.add_argument('--native-only',action='store_true');a=p.parse_args()
    if a.action=='run':execute(a.native_only)
    elif a.action=='restore':restore_bioemu()
    else:watchdog()
