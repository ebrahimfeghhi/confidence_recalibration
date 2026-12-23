"""Take over the three project cards, preserving #44's completed bundles, then restore paused work."""
import argparse
import importlib.util
import json
from pathlib import Path
import os
import shutil
import signal
import subprocess as sp
import sys
import time

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue47-fixed15'
OLD=F/'training_ready/issue44-short-diffusion'
R=D/'handoff';STATE=R/'state.json'
PY=Path.home()/'Protenix/.venv/bin/python'
BIO=F/'training_ready/issue41-bioemu2-cluster222'
CARDS=(3,4,7)
UNIT='issue47-fixed15.service'

def load44():
    spec=importlib.util.spec_from_file_location('handoff44',OLD/'handoff.py')
    h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);return h

def active(unit):
    return sp.run(['systemctl','--user','is-active','--quiet',unit],timeout=15).returncode==0

def system(*args,check=True,timeout=900):
    return sp.run(['systemctl','--user',*args],check=check,timeout=timeout)

def load46():
    h=load44();h.RUN=R;h.STATE=STATE;h.UNIT=UNIT
    return h

def restore():
    if not STATE.exists():return
    h=load46()
    if not (R/'resume_verified.json').exists():h.restore_bioemu()
    # After recovering the suspended folding/BioEmu service, resume incomplete
    # #44 confidence work from its immutable committed receipts.
    prior=json.loads((R/'prior.json').read_text())
    if prior['issue44_incomplete'] and not (OLD/'confidence_finished.json').exists() and not active('issue44-short-diffusion.service'):
        if (R/'issue44_restart.json').exists():return
        assert active('issue41-bioemu2.service')
        h44=load44()
        assert (OLD/'handoff/resume_verified.json').exists()
        archived=OLD/f'handoff-paused-for-issue46-{int(time.time())}'
        (OLD/'handoff').rename(archived)
        system('reset-failed','issue44-short-diffusion.service','issue44-report.service',check=False)
        sp.run(['systemd-run','--user','--unit=issue44-short-diffusion','--property=CPUQuota=1000%','--property=MemoryMax=48G','--property=TimeoutStopSec=900',
                f'--property=ExecStopPost={PY} {OLD}/handoff.py restore','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',
                str(PY),str(OLD/'handoff.py'),'run'],check=True,timeout=30)
        h.atomic(R/'issue44_restart.json',dict(time=time.time(),old_handoff=str(archived)))
        # report44 can use the completed CPU scores directly.
        if not active('issue44-report.service'):
            sp.run(['systemd-run','--user','--unit=issue44-report','--property=CPUQuota=300%','--property=MemoryMax=8G',
                    '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',str(PY),str(OLD/'report44.py')],check=True,timeout=30)

def execute():
    if not __debug__: raise RuntimeError('optimized Python disables safety checks')
    assert (D/'backend/cf-af3.arch').is_file() and (D/'preflight.json').is_file()
    R.mkdir(exist_ok=True);assert not STATE.exists()
    h=load46();prior=dict(issue44_incomplete=not (OLD/'confidence_finished.json').exists(),time=time.time())
    h.atomic(R/'prior.json',prior)
    # Current GPU service has an idempotent restoration hook. Let it finish
    # returning the cards to the original workload before reserving them here.
    if active('issue44-short-diffusion.service'):
        system('stop','issue44-report.service',check=False)
        system('stop','issue44-short-diffusion.service',check=False)
    h44=load44()
    if (OLD/'handoff/state.json').exists() and not (OLD/'handoff/resume_verified.json').exists():h44.restore_bioemu()
    h.wait_until(lambda:active('issue41-bioemu2.service'),600,'BioEmu2 restoration failed')
    helper=h.helper()
    system('stop','issue41-health.timer',check=False)
    h.wait_until(lambda:not active('issue41-health.service'),120,'BioEmu publisher did not drain')
    system('stop','issue41-geometry.service',check=False)
    (BIO/'stop_requested').touch()
    h.wait_until(lambda:not active('issue41-bioemu2.service'),600,'BioEmu2 did not reach replica boundary')
    old=json.loads((BIO/'run/handoff.json').read_text());assert old.get('verified_after_restore') and old.get('restored')
    stop_guard=F/'train_pose15/stop_after_wave.json'
    state=dict(approved=True,start_time=time.time(),cards={},restored=False,status='draining_folding',
               before=helper.snapshot(),stop_guard_sha256_before=h.digest(stop_guard));h.atomic(STATE,state)
    try:
        for card in CARDS:helper.pause_card(card,state)
        assert all(helper.gpu_status()[c]['pids']=={helper.CARDS[c]} for c in CARDS)
        state.update(status='benchmark',benchmark_start=time.time());h.atomic(STATE,state)
        with (R/'run.log').open('a') as log:
            proc=sp.Popen([str(PY),str(D/'run47.py')],stdout=log,stderr=sp.STDOUT)
            try:
                # CPU scorer and reporting start in the same job hierarchy; their
                # receipts are independent and survive a GPU failure.
                with (R/'score.log').open('a') as scoring:
                    scorer=sp.Popen([str(PY),str(D/'score47.py'),'--workers','16'],stdout=scoring,stderr=sp.STDOUT)
                    try:
                        while proc.poll() is None:
                            assert scorer.poll() is None or (scorer.returncode==0 and (D/'score_finished.json').is_file()),'Native scorer exited prematurely'
                            h.atomic(R/'heartbeat.json',dict(time=time.time(),seeds=len(list((D/'final').glob('*/complete.json')))))
                            time.sleep(10)
                        assert proc.returncode==0 and (D/'generation_finished.json').exists()
                        assert len(list((D/'final').glob('*/complete.json')))==12490
                        # Restore GPU work immediately; the CPU scorer can continue.
                        state.update(status='generation_complete');h.atomic(STATE,state)
                        restore()
                        assert scorer.wait()==0 and (D/'score_finished.json').is_file()
                    finally:
                        if scorer.poll() is None:scorer.terminate();scorer.wait(timeout=90)
            finally:
                if proc.poll() is None:
                    (D/'stop_requested').touch();proc.terminate()
                    try:proc.wait(90)
                    except sp.TimeoutExpired:proc.kill();proc.wait()
        assert len(list((D/'scores').glob('*/complete.json')))==12490
        h.atomic(D/'finished.json',dict(time=time.time(),seeds=12490))
    except BaseException as e:
        state=json.loads(STATE.read_text());state.update(status='failed',failure=repr(e));h.atomic(STATE,state)
        raise
    finally:restore()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','restore']);a=p.parse_args()
    def stop(sig,frame):raise SystemExit(f'Signal {sig}')
    signal.signal(signal.SIGTERM,stop)
    if not __debug__: raise RuntimeError('optimized Python disables safety checks')
    if a.action=='restore':restore()
    else:execute()
