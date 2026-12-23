"""Three-stage controller. No service management. Requires an explicit launch and GPU allocation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from protocol import reservations, sha256, check_replay
from prepare_site import check_inputs

D=Path(__file__).resolve().parent
STOP=D/'stop_requested'

def status(stage,**detail):
    msg=dict(stage=stage,time=time.time(),**detail)
    tmp=D/'continuous.tmp'
    tmp.write_text(json.dumps(msg,indent=2)+'\n')
    tmp.replace(D/'continuous.json')
    print(json.dumps(msg),flush=True)

def run_child(args,log,env):
    with (D/log).open('a') as stream:
        return sp.Popen([sys.executable,'-u',*args],cwd=D,stdout=stream,stderr=sp.STDOUT,env=env)

def run_stage(name,commands):
    status(name)
    children=[]
    try:
        for args,log in commands:
            if STOP.exists():raise RuntimeError('Stop requested')
            env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='')
            # Only the generator assigns visible devices to its own GPU workers.
            children.append((run_child(args,log,env),log))
        while children:
            for child,log in list(children):
                result=child.poll()
                if result is None:continue
                children.remove((child,log))
                if result!=0:raise RuntimeError(f'{name} exited {result}. See {log}')
            if STOP.exists():raise RuntimeError('Stop requested')
            if children:time.sleep(2)
    finally:
        if children:
            STOP.touch()
            # The generator checks the marker inside every job and closes its own
            # workers. Never signal external card holders or another service.
            for child,_ in children:
                try:child.wait(timeout=90)
                except sp.TimeoutExpired:
                    child.terminate()
                    child.wait(timeout=60)

def validate_pilots(receipt,binary):
    pilots=receipt['pilots']
    if receipt['backend_sha256']!=binary or len(pilots)!=3 or len({p['input_id'] for p in pilots})!=3:
        raise RuntimeError('Wrong pilot count, IDs or build')
    for item in pilots:
        v=item['verification'];replay=v['replay']
        if not (item['build_sha256']==binary and v['passed'] and replay['passed']):
            raise RuntimeError('Invalid pilot receipt')
        check_replay(replay['depth'],replay['coordinate_rmsd'],replay['iptm_abs_error'])

def pipeline(flags,workers):
    binary=sha256(D/'backend/cf-af3')
    run_stage('pilot',[(['run_checkpoints.py','--pilot-only',*flags],'pilot.log')])
    validate_pilots(json.loads((D/'pilot_verified.json').read_text()),binary)
    for first in (True,False):
        tag='round1' if first else 'all'
        if sha256(D/'backend/cf-af3')!=binary:raise RuntimeError('Backend changed')
        run_stage(tag,[
            (['run_checkpoints.py','--round1-only' if first else '--run-all',*flags],tag+'-generation.log'),
            (['score_checkpoints.py','--workers',str(workers)]+(['--round1-only'] if first else []),tag+'-scoring.log')])
        run_stage(tag+'_report',[(['report.py']+([] if first else ['--full']),tag+'-report.log')])
        result=json.loads((D/f'summary_{tag}.json').read_text())
        count=304 if first else 2498
        if result['build']!=binary or result['pooled']['inputs']!=count or sum(result['passes'].values())!=5*count:
            raise RuntimeError('Incomplete paired report')
        status(tag+'_complete',inputs=count,seed_records=count*5)
    status('complete',inputs=2498,seed_records=12490)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--launch',action='store_true')
    p.add_argument('--cards',nargs=3,type=int)
    p.add_argument('--holders',nargs=3,type=lambda x:None if x=='none' else int(x))
    p.add_argument('--workers',type=int,default=16)
    a=p.parse_args()
    if not __debug__ or not 1<=a.workers<=24:raise ValueError('Check worker count and Python flags')
    check_inputs(D.parent/'issue47-fixed15',D)
    if STOP.exists():raise RuntimeError('Inspect prior stop before resuming')
    if not os.access(D/'backend/cf-af3',os.X_OK):raise RuntimeError('Missing CUDA executable')
    for rel,digest in json.loads((D/'launch_manifest.json').read_text()).items():
        if sha256(D/rel)!=digest:raise RuntimeError(f'Changed deployment file: {rel}')
    if not a.launch:
        print('Verified deployment. No jobs started.')
        return
    reservations(a.cards,a.holders)
    flags=['--cards',*map(str,a.cards),'--holders',*('none' if x is None else str(x) for x in a.holders)]
    with (D/'continuous.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def stopped(sig,frame):raise SystemExit(f'Signal {sig}')
        signal.signal(signal.SIGTERM,stopped)
        try:pipeline(flags,a.workers)
        except BaseException as exc:
            STOP.touch();status('stopped',reason=repr(exc));raise

if __name__=='__main__':main()
