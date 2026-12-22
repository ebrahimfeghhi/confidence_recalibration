"""Distribute one independent complex at each target size to each of three idle GPUs."""
import argparse
from pathlib import Path
import signal
import subprocess as sp
import sys
import time
from run import gpu_idle,query,report


def run(output,fold,gpus,holders):
    assert len(gpus)==len(set(gpus))==3
    uuids=[query(card,'uuid')[0].strip() for card in gpus];assert len(set(uuids))==3
    for uuid,holder in zip(uuids,holders):gpu_idle(uuid,holder)
    logs=output/'parallel_logs';logs.mkdir(exist_ok=True);workers=[]
    try:
        for j,(gpu,holder) in enumerate(zip(gpus,holders),1):
            cmd=[sys.executable,str(Path(__file__).resolve().parent/'run.py'),str(output),str(fold),'--gpu',gpu,'--replicate',str(j),'--approved']
            if holder is not None:cmd.extend(['--holder-pid',str(holder)])
            with (logs/f'replicate{j}.log').open('w') as stream:workers.append(sp.Popen(cmd,stdout=stream,stderr=sp.STDOUT))
        while any(p.poll() is None for p in workers):
            if any(p.poll() not in (None,0) for p in workers):raise RuntimeError('Benchmark worker failed; inspect parallel_logs.')
            time.sleep(2)
        assert all(p.poll()==0 for p in workers)
        assert len(list((output/'results').glob('*/complete.json')))==18
    finally:
        for p in workers:
            if p.poll() is None:p.terminate()
        for p in workers:
            if p.poll() is None:
                try:p.wait(20)
                except sp.TimeoutExpired:p.kill();p.wait()
        report(output)


if __name__=='__main__':
    def interrupted(sig,frame):raise SystemExit(f'Benchmark interrupted by signal {sig}')
    signal.signal(signal.SIGTERM,interrupted)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('fold_root',type=Path);p.add_argument('--gpus',nargs=3,required=True);p.add_argument('--holders',type=int,nargs=3,default=[0,0,0]);p.add_argument('--approved',action='store_true');a=p.parse_args();assert a.approved,'Explicit launch approval required';run(a.output.resolve(),a.fold_root.resolve(),a.gpus,[h or None for h in a.holders])
