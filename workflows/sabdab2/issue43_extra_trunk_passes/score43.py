"""Score completed 15-pass bundles using the existing OST scorer and cached pairwise DockQ convention."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import csv,json,os,sys,time,multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from select43 import F,D,A,sha
from fold43 import frozen,OUT,atomic
ROOT=Path.home();sys.path[:0]=[str(F/'train_generation'),str(F),str(ROOT/'Protenix'),str(ROOT/'pose-variance-figure-publication/workflows/paper')]


def initialize():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cores=sorted(os.sched_getaffinity(0));rank=mp.current_process()._identity[0]-1;pair=cores[2*rank:2*rank+2];assert len(pair)==2
    os.environ['OST_TASKSET']=','.join(map(str,pair));os.sched_setaffinity(0,pair)


def score_one(task):
    from score_cuda_poses import main as score_reference
    from publish_interface_scores import COLUMNS,validated_rows
    from dockq_torch import dockq_matrix
    import generate as prior
    g,r=task;ident=g['input_id'];seed=r['seed'];key=f'{ident}-s{seed}';p=OUT/key;output=D/'scores'/key
    if (output/'complete.json').exists():return key
    if output.exists():raise RuntimeError(f'Uncommitted score output {output}')
    ready=json.loads((p/'ready.json').read_text());assert not ready['pilot'] and ready['extended_passes']==15 and ready['selection_sha256']==sha(D/'selection_cached_gap02.json')
    poses=json.loads((p/'pose-index.json').read_text())['poses'];assert len(poses)==30
    for i,v in enumerate(poses):assert v['sample_id']==i and v['diffusion_seed']==seed+(i<<32) and sha(Path(v['pose_cif']))==v['coordinate_sha256'] and sha(Path(v['summary_confidences']))==v['confidence_sha256']
    inventory=json.loads((F/'train_pose15/inventory_train_val.json').read_text());plan=dict(inventory['inputs'][ident],seed=seed);chains={n:{frozenset(a) for a in inventory['chains'][n]} for n in plan['instances']};native={n:{frozenset(a) for a in inventory['native'][n]} for n in plan['instances']}
    started=time.monotonic();(D/'scores').mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=key+'-',dir=D/'scratch') as tmp:
        t=Path(tmp);receipt=t/'verified.json';atomic(receipt,dict(input_id=ident,input_sha256=plan['input_sha256'],seed=seed,instances=plan['instances'],poses=30,passes=15))
        table=t/'interface_scores.csv'
        with table.open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=COLUMNS,lineterminator='\n');writer.writeheader()
            for j,name in enumerate(plan['instances']):
                target=t/f'ref-{j}';score_reference(prior.RELEASE,name,p/'pose-index.json',target)
                with (target/'interface_scores.csv').open(newline='') as f:writer.writerows(dict(row,input_id=ident) for row in csv.DictReader(f))
        rows=validated_rows(table,plan,chains,native,receipt)
        by={(x['instance'],x['ref_chain1'],x['ref_chain2'],int(x['sample_id'])):x for x in rows if x['status']=='scored'}
        assert len(by)==len(g['interfaces'])*30
        with np.load(A/'train'/f'{ident}.npz',allow_pickle=False) as z:
            keys=z['interfaces'].tolist();assert keys==g['interfaces'];policies=z['atom_policy'].tolist()
        coords=[Path(v['pose_cif']) for v in poses];pairs=[];vals=[];flags=[];scores=[];cached={}
        for j,interface in enumerate(g['interfaces']):
            rr=[by[(*interface,i)] for i in range(30)];mpairs=tuple((v['model_chain1'],v['model_chain2']) for v in rr);policy=policies[j];assert policy in ('all_atoms','omit_terminal_OXT')
            cachekey=(mpairs,policy)
            if cachekey not in cached:
                items=[(path,a,b) for path,(a,b) in zip(coords,mpairs,strict=True)]
                res=dockq_matrix(items,device='cpu',verbose=False,check_layout=True,distance_chunk=2,components=True,skip=('OXT',) if policy=='omit_terminal_OXT' else ())
                dq=res['dockq'];no=res['no_iface'];assert dq.shape==(30,30) and np.isfinite(dq).all() and np.all(dq[no,:]==0)
                cached[cachekey]=(dq,no)
            dq,no=cached[cachekey];pairs.append(mpairs);vals.append(dq);flags.append(no);scores.append([[float(v['dockq']),float(v['iptm'])] for v in rr])
        ready_dir=t/'ready';ready_dir.mkdir();(table).rename(ready_dir/'interface_scores.csv');np.savez_compressed(ready_dir/'matrix.npz',interfaces=np.asarray(g['interfaces']),model_pairs=np.asarray(pairs),dockq=np.asarray(vals),no_contact=np.asarray(flags),native_dockq_iptm=np.asarray(scores),atom_policy=np.asarray(policies));atomic(ready_dir/'complete.json',dict(input_id=ident,seed=seed,label=r['label'],passes=15,interface_count=len(g['interfaces']),time=time.time(),seconds=time.monotonic()-started,matrix_sha256=sha(ready_dir/'matrix.npz'),score_sha256=sha(ready_dir/'interface_scores.csv')));ready_dir.rename(output)
    print('score',key,'seconds',round(time.monotonic()-started,2),flush=True);return key


def main():
    tasks={f'{g["input_id"]}-s{r["seed"]}':(g,r) for g,r in frozen()};finished=set();active={};failures={};began=time.time()
    with ProcessPoolExecutor(max_workers=8,initializer=initialize) as pool:
        while True:
            for key,task in tasks.items():
                if key in finished or key in failures or key in active.values():continue
                if (D/'scores'/key/'complete.json').exists():finished.add(key);continue
                if len(active)<8 and (OUT/key/'ready.json').exists():active[pool.submit(score_one,task)]=key
            if active:
                done,_=wait(active,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    key=active.pop(future)
                    try:future.result();finished.add(key)
                    except Exception as e:failures[key]=repr(e);print('FAILED',key,repr(e),flush=True)
                atomic(D/'score_progress.json',dict(completed=len(finished),failures=failures,time=time.time()))
            elif (D/'generation_finished.json').exists():break
            else:time.sleep(5)
    atomic(D/'score_finished.json',dict(completed=len(finished),failures=failures,time=time.time(),elapsed=time.time()-began));assert not failures and len(finished)==len(tasks)


if __name__=='__main__':main()
