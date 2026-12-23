"""Score final poses using the existing OST native-interface policy; checkpoint independently of GPU generation."""
import csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue47-fixed15'
sys.path.insert(0,str(F/'training_ready/issue44-short-diffusion'))
from score44_native import main as score_reference
INVENTORY=None

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def initialize():
    global INVENTORY
    INVENTORY=json.loads((F/'train_pose15/inventory_train_val.json').read_text())
    os.environ['OST_TASKSET']=''

def score_one(directory):
    directory=Path(directory)
    receipt=json.loads((directory/'complete.json').read_text());ident=receipt['input_id'];seed=receipt['seed']
    target=D/'scores'/directory.name
    if (target/'complete.json').exists():return directory.name
    start=time.monotonic()
    index=json.loads((directory/'pose-index.json').read_text())
    assert index['seed']==seed and [x['sample_id'] for x in index['poses']]==list(range(5))
    poses={p['sample_id']:p for p in index['poses']}
    plan=INVENTORY['inputs'][ident]
    native={n:{tuple(sorted(pair)) for pair in INVENTORY['native'][n]} for n in plan['instances']}
    expected={(name,i,tuple(sorted(pair))) for name in plan['instances'] for pair in INVENTORY['chains'][name] for i in range(5)}
    with tempfile.TemporaryDirectory(prefix='native-',dir=D/'scratch') as td:
        folder=Path(td);rows=[];assignments=defaultdict(dict)
        for j,name in enumerate(plan['instances']):
            output=folder/f'ref{j}'
            score_reference(F.parent,name,directory/'pose-index.json',output)
            with (output/'interface_scores.csv').open() as f:
                for row in csv.DictReader(f):
                    i=int(row['sample_id']);pair=(row['ref_chain1'],row['ref_chain2']);mapped=(row['model_chain1'],row['model_chain2'])
                    assert row['instance']==name and int(row['seed'])==seed and (name,i,pair) in expected
                    expected.remove((name,i,pair))
                    if pair in native[name]:
                        assert row['status']=='scored' and 0<=float(row['dockq'])<=1
                        if plan['equivalent_chains']:assert row['mapping_method']=='max_total_dockq'
                        for ref,model in zip(pair,mapped):
                            assert model in plan['allowed_chains'][name][ref]
                            assert assignments[name,i].setdefault(ref,model)==model
                    else:
                        assert row['status']=='no_native_contact' and not any((*mapped,row['dockq'],row['iptm']))
                    pose=poses[i]
                    rows.append(dict(input_id=ident,split=receipt['split'],cluster=receipt['cluster'],round=receipt['round'],
                                     **row,global_iptm_2dp=pose['global_iptm_2dp'],global_iptm=pose['global_iptm'],global_iptm_raw=pose['global_iptm_raw'],pose_cif=pose['pose_cif']))
        assert not expected and all(len(set(m.values()))==len(m) for m in assignments.values())
        stage=folder/'ready';stage.mkdir()
        with (stage/'interface_scores.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
        atomic(stage/'complete.json',dict(input_id=ident,seed=seed,round=receipt['round'],rows=len(rows),native_seconds=time.monotonic()-start))
        target.parent.mkdir(exist_ok=True);stage.rename(target)
    return directory.name

def main(workers):
    finished={p.parent.name for p in (D/'scores').glob('*/complete.json')}
    active={};failed={}
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        while True:
            for marker in (D/'final').glob('*/complete.json'):
                if len(active)>=workers:break
                key=marker.parent.name
                if key in finished or key in failed or key in active.values():continue
                active[pool.submit(score_one,marker.parent)]=key
            if active:
                completed,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                for future in completed:
                    key=active.pop(future)
                    try:future.result();finished.add(key)
                    except Exception as e:failed[key]=repr(e);print('FAILED',key,repr(e),flush=True)
                atomic(D/'score_progress.json',dict(time=time.time(),completed=len(finished),failed=failed))
            elif (D/'generation_finished.json').exists():break
            else:time.sleep(5)
            # Failed native rows are not silently excluded from a reported cohort.
            if failed:raise RuntimeError(failed)
    assert len(finished)==12490 and not failed
    atomic(D/'score_finished.json',dict(time=time.time(),completed=len(finished),failed=failed))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=16);a=p.parse_args();assert 1<=a.workers<=24;main(a.workers)
