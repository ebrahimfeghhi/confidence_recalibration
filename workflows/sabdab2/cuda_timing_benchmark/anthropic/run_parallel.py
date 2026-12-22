"""Execute a small compatibility pair on each card, then the full sweep."""
import argparse
import json
from pathlib import Path
import signal
import subprocess as sp
import sys
import time


def run_workers(root, gpus, holders, pilot, backend):
    manifest = json.loads((root/'manifest.json').read_text())
    workers = []
    logs = root/'parallel_logs'
    logs.mkdir(exist_ok=True)
    try:
        for index,(gpu,holder) in enumerate(zip(gpus,holders),1):
            command = [sys.executable, str(root/'run.py'), str(root), '--gpu', gpu, '--holder-pid', str(holder),
                       '--replicate', str(index), '--backend', backend, '--approved']
            if pilot:
                item = next(row for row in manifest['selected'] if row['replicate']==index and row['target_tokens']==250)
                command.extend(['--input-id',item['input_id'],'--poses','5'])
            with (logs/f"{'pilot' if pilot else 'sweep'}_rep{index}.log").open('a') as stream:
                workers.append(sp.Popen(command,stdout=stream,stderr=sp.STDOUT))
        while any(process.poll() is None for process in workers):
            if any(process.poll() not in (None,0) for process in workers):
                raise RuntimeError('Worker failed; see parallel_logs.')
            time.sleep(3)
        assert all(process.returncode==0 for process in workers)
    finally:
        for process in workers:
            if process.poll() is None:
                process.terminate()
        for process in workers:
            if process.poll() is None:
                try:
                    process.wait(40)
                except sp.TimeoutExpired:
                    process.kill()
                    process.wait()


def main(root,gpus,holders,backend):
    assert len(set(gpus))==3 and len(holders)==3
    run_workers(root,gpus,holders,True,backend)
    print('GPU compatibility conditions complete.',flush=True)
    run_workers(root,gpus,holders,False,backend)
    markers = list((root/'results'/backend).glob('*/*/*/complete.json')) if backend!='both' else list((root/'results').glob('*/*/*/*/complete.json'))
    expected = 216 if backend=='both' else 108
    assert len(markers)==expected, f'Only {len(markers)} completed conditions.'


if __name__=='__main__':
    def stop(signum, frame):
        raise SystemExit(f'Interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,stop)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--gpus',nargs=3,required=True)
    parser.add_argument('--holders',type=int,nargs=3,required=True)
    parser.add_argument('--approved',action='store_true')
    parser.add_argument('--backend',choices=['both','cuda','anthropic'],default='both')
    args=parser.parse_args()
    assert args.approved
    main(args.root.resolve(),args.gpus,args.holders,args.backend)
