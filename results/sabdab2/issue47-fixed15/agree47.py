"""Reference-free agreement for #47, CPU only, independent of GPU generation.

Per matched seed:
  depth15_five   -- 10 pairs over the five new 200-step poses
  depth10_five   -- 10 pairs over the original cached 200-step poses, sample IDs 0-4
  initial30      -- 435 pairs over all 30 original 200-step poses (the predictor)
  initial25      -- 300 pairs over original IDs 5-29, disjoint from the evaluated five

depth10_five is cross-checked against the verified #46 reference-free receipt.
Nothing here writes trunk representations and nothing blocks the GPU run.
"""
import argparse, itertools, json, os, sys, tarfile, tempfile, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import subprocess as sp
import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
A=F/'training_ready/issue46-adaptive'
D=F/'training_ready/issue47-fixed15'
REF_FREE=F/'training_ready/issue46-reference-free'
OUT=D/'agreement'
SEEDS=tuple(range(500000,500005))
POSES30=30
sys.path[:0]=[str(F),str(F/'training_ready/issue44-short-diffusion'),str(REF_FREE),str(A)]
from reference_free_agreement import model_groups, score_poses, unit_tests, digest, drop_cache

def atomic(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False)+'\n');tmp.replace(p)

def read_original30(row,folder):
    """All thirty original 200-step poses. The archive is streamed, never kept."""
    archive=Path(row['source_cache'])/'poses.tar.zst'
    assert digest(archive)==row['pose_sha256'],'original pose archive changed'
    wanted={f'pose_sample{i}.cif' for i in range(POSES30)}
    with sp.Popen(['zstd','-qdc',str(archive)],stdout=sp.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
            for member in tar:
                if member.name in wanted:
                    wanted.remove(member.name)
                    (folder/member.name).write_bytes(tar.extractfile(member).read())
        proc.stdout.read();proc.stdout.close();assert proc.wait()==0
    drop_cache(archive);assert not wanted,sorted(wanted)
    return [folder/f'pose_sample{i}.cif' for i in range(POSES30)]

def mean_over(details,keep):
    """Mean score over the pairs whose both members are in `keep`."""
    rows=[p for p in details['pairs'] if p['pose1'] in keep and p['pose2'] in keep]
    assert len(rows)==len(keep)*(len(keep)-1)//2,(len(rows),len(keep))
    return float(np.mean([p['score'] for p in rows]))

def score_seed(args):
    ident,seed,group=args
    key=f'{ident}-s{seed}';target=OUT/f'{key}.json'
    if target.exists():return key
    start=time.monotonic()
    row,=[r for r in group['rows'] if r['seed']==seed]
    new_dir=D/'final'/key
    index=json.loads((new_dir/'pose-index.json').read_text())
    assert index['seed']==seed and [p['sample_id'] for p in index['poses']]==list(range(5))
    new_paths=[Path(p['pose_cif']) for p in index['poses']]
    for p,entry in zip(new_paths,index['poses']):
        assert digest(p)==entry['coordinate_sha256'],'new pose changed on disk'
    scratch=D/'scratch';scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f'agree-{key}-',dir=scratch) as td:
        folder=Path(td)
        old_paths=read_original30(row,folder)
        depth15=score_poses(new_paths,group['ab_groups'],group['ag_groups'])
        original=score_poses(old_paths,group['ab_groups'],group['ag_groups'])
    assert len(depth15['pairs'])==10 and len(original['pairs'])==POSES30*(POSES30-1)//2
    depth10_five=mean_over(original,set(range(5)))
    initial30=original['mean']
    initial25=mean_over(original,set(range(5,POSES30)))
    # The five-pose depth-10 value must reproduce the verified #46 receipt.
    receipt=json.loads((REF_FREE/'scores'/f'{ident}.json').read_text())
    prior,=[x for x in receipt['seeds'] if x['seed']==seed]
    assert abs(prior['old_free']-depth10_five)<=1e-9,(prior['old_free'],depth10_five)
    atomic(target,dict(input_id=ident,split=group['split'],cluster=group['cluster'],seed=seed,
                       depth15_five=depth15['mean'],depth10_five=depth10_five,
                       initial30=initial30,initial25=initial25,
                       change_five=depth15['mean']-depth10_five,
                       depth15_pairs=depth15['pairs'],
                       original_receipt_sha256=digest(REF_FREE/'scores'/f'{ident}.json'),
                       seconds=time.monotonic()-start))
    return key

def initialize():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)

def cohort():
    import csv
    jobs={g['input_id']:g for g in model_groups()}
    schedule=list(csv.DictReader((D/'round_schedule.csv').open()))
    for entry in schedule:
        jobs[entry['input_id']].update(round=int(entry['round']),cluster=entry['merged_group'])
    return [jobs[r['input_id']] for r in schedule]

def main(workers,rounds):
    unit_tests();OUT.mkdir(exist_ok=True)
    groups=cohort()
    if rounds:groups=[g for g in groups if g['round'] in rounds]
    done={p.stem for p in OUT.glob('*.json')};active={};failed={}
    pending=[(g['input_id'],s,g) for g in groups for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        while True:
            for ident,seed,g in pending:
                key=f'{ident}-s{seed}'
                if key in done or key in failed or key in active.values():continue
                if len(active)>=workers:break
                if (D/'final'/key/'complete.json').exists():active[pool.submit(score_seed,(ident,seed,g))]=key
            if active:
                finished,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                for future in finished:
                    key=active.pop(future)
                    try:future.result();done.add(key)
                    except Exception as e:failed[key]=repr(e);print('FAILED',key,repr(e),flush=True)
            else:time.sleep(10)
            atomic(D/'agreement_progress.json',dict(time=time.time(),completed=len(done),
                                                    target=len(pending),failures=failed))
            if failed:raise RuntimeError(failed)
            if len(done)>=len(pending):break
    atomic(D/'agreement_finished.json',dict(time=time.time(),completed=len(done),rounds=sorted(rounds) if rounds else 'all'))
    print('AGREEMENT COMPLETE',len(done),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=32)
    p.add_argument('--rounds',type=int,nargs='*',help='restrict to these frozen rounds')
    a=p.parse_args()
    assert 1<=a.workers<=48
    main(a.workers,set(a.rounds) if a.rounds else None)
