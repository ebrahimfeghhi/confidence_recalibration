"""CPU geometry validation and independent historical #25 recomputation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import hashlib
from pathlib import Path
import subprocess as sp
import time

import numpy as np

HOME=Path.home()
D=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue40-adaptive-bioemu2'
HIST=HOME/'bioemu2-issue24/cohort25-run'
LABELS=('acceptable','incorrect')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)
from metrics40 import fitted

def topology(g):
    import bioemu2
    from bioemu2.sampling import expected_extra_bonds_from_system
    from bioemu2.physicality import _select_expected_extra_bonds
    src=D/'inputs'/g['pair_id'];job=json.loads((src/'job.json').read_text());entities=defaultdict(list)
    for seq in job['sequences']:
        p=seq['protein'];entities[p['sequence']].append(p['id'])
    system=bioemu2.System(entities=[bioemu2.Protein(asym_ids=ids,sequence=seq) for seq,ids in entities.items()])
    top=system.topology;native=json.loads((src/'base_features/confidence.template.json').read_text())['atoms']
    lookup={(a[1],int(a[2]),a[4]):i for i,a in enumerate(native)}
    keys=[(chain.chain_id,ordinal,atom.name) for chain in top.chains for ordinal,res in enumerate(chain.residues,1) for atom in res.atoms]
    assert len(keys)==len(set(keys))==len(lookup) and set(keys)==set(lookup)
    order=np.array([lookup[k] for k in keys]);protein=top.select('protein');assert len(protein)==len(keys)
    extra=_select_expected_extra_bonds(expected_extra_bonds_from_system(system,top),protein,len(keys));top.create_standard_bonds()
    return top,order,extra

def historical(g):
    _,order,_=topology(g);inv=np.argsort(order);src=D/'inputs'/g['pair_id']
    x=np.load(src/'starts.npy',allow_pickle=False);scores=[]
    for i,label in enumerate(LABELS):
        if g['pair_id']=='pilot':
            p=HOME/'bioemu2-issue24/pilot-results'/f'full-r0-{"good" if i==0 else "bad"}.npz'
            expect=json.loads((HIST/'pilot-pose-specific-verified.json').read_text())['poses']['good' if i==0 else 'bad']['summary']['replica_averaged_mean']
        else:
            p=HIST/'poses'/f'{g["pair_id"]}-{label}.npz'
            rec=json.loads(p.with_suffix('.json').read_text());expect=rec['irmsd']['pose_specific']['mean']
        z=np.load(p,allow_pickle=False);a=z['xyz_nm'].astype(np.float64)*10.;assert a.shape==(71,g['atoms'],3)
        assert np.max(np.abs(a[0]-x[i,order]))<.0006
        mask=inv[g['mask_indices'][label]]
        vals=[fitted(a[k,mask],a[0,mask]) for k in range(1,71)]
        score=float(np.mean(vals));assert abs(score-expect)<1e-5,(g['pair_id'],label,score,expect)
        scores.append(score)
    success=scores[0]<scores[1]-1e-6
    return dict(pair_id=g['pair_id'],round_id=g['round_id'],group=g['group'],acceptable=scores[0],incorrect=scores[1],success=bool(success))

def geometry(task):
    import mdtraj
    from bioemu2.physicality import check_allatom_physicality,PhysicalityFilterMode
    g,paths,key=task;dest=D/'geometry'/f'{key}.json'
    if dest.exists():return json.loads(dest.read_text())['summary']
    top,order,extra=topology(g);rows=[];batch=[];labels=[]
    def flush():
        if not batch:return
        traj=mdtraj.Trajectory(np.asarray(batch,dtype=np.float32)[:,order,:]/10.,top)
        valid,stats,reasons=check_allatom_physicality(traj,mode=PhysicalityFilterMode.HIGH_QUALITY,expected_extra_bonds=extra)
        for i,(path,k) in enumerate(labels):
            rows.append(dict(record=path,frame=k,geometry_valid=bool(valid[i]),geometry_reason=reasons[i],
                             geometry_counts={name:int(v[i]) for name,v in stats.items()}))
        batch.clear();labels.clear()
    for path in paths:
        m=json.loads(path.read_text())
        if m['status']!='complete':continue
        a=path.with_suffix('.npy');assert sha(a)==m['coords_sha256']
        xyz=np.load(a,allow_pickle=False);assert xyz.shape==(m['steps'],g['atoms'],3)
        for k,fr in enumerate(xyz):
            batch.append(fr);labels.append((str(path.relative_to(D)),k+1))
            if len(batch)>=15:flush()
    flush()
    summary=dict(key=key,frames=len(rows),flagged=sum(not r['geometry_valid'] for r in rows))
    atomic(dest,dict(summary=summary,rows=rows));return summary

def active():
    s=sp.run(['systemctl','--user','show','issue40-adaptive-bioemu2.service','-p','ActiveState','--value'],text=True,capture_output=True).stdout.strip()
    return s in ('active','activating','deactivating')

def jobs(m,final=False):
    for g in m['groups']:
        pid=g['pair_id']
        for mode in ('direct','seq'):
            root=D/'results'/mode/pid
            if not root.exists():continue
            if mode == 'direct':
                initial = sorted(p for p in root.glob('*/*.json') if p.parent.name not in ('lag7500','lag10000') and int(p.stem[1:3]) < 10)
                candidates = [(pid, initial)]
            else:
                candidates = [(f'{pid}-r{rep}', sorted(p for p in root.glob(f'*/r{rep:02d}-*.json') if p.parent.name != 'lag5000')) for rep in range(3)]
                candidates += [(f'priority5000-{pid}-r{rep}', sorted((root/'lag5000').glob(f'r{rep:02d}-*.json'))) for rep in range(10)]
            for task, paths in candidates:
                key = f'{mode}-{task}'
                if (D/'geometry'/f'{key}.json').exists():continue
                if not final and not (D/'run/task_done'/mode/(task+'.json')).exists():continue
                if paths:yield g,paths,key
            if mode=='direct':
                key=f'direct30-{pid}'
                if (D/'geometry'/f'{key}.json').exists():continue
                if not final and not (D/'run/task_done/direct30'/(pid+'.json')).exists():continue
                paths=sorted(p for p in root.glob('*/*.json') if p.parent.name in ('lag7500','lag10000') or (p.parent.name=='lag5000' and int(p.stem[1:3])>=10))
                if paths:yield g,paths,key
        for step in (1000,500):
            task=f'steps{step}-{pid}';key=f'seq-{task}'
            if (D/'geometry'/f'{key}.json').exists():continue
            if not final and not (D/'run/task_done/seq'/(task+'.json')).exists():continue
            paths=sorted((D/'results'/f'seq{step}'/pid/'lag15000').glob('*.json'))
            if paths:yield g,paths,key

def main():
    m=json.loads((D/'manifest.json').read_text());(D/'geometry').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        if not (D/'historical25.json').exists():
            rows=list(pool.map(historical,m['groups']))
            counts={g:dict(success=sum(x['success'] for x in rows if x['group']==g),n=sum(x['group']==g for x in rows)) for g in ('rescue','retention')}
            assert counts=={'rescue':{'success':28,'n':49},'retention':{'success':30,'n':47}},counts
            atomic(D/'historical25.json',dict(counts=counts,rows=rows));print('Historical #25 independently reproduced:',counts,flush=True)
        while True:
            final=not active();todo=list(jobs(m,final))
            if todo:
                for result in pool.map(geometry,todo):print(result,flush=True)
            elif final:break
            else:time.sleep(45)
    atomic(D/'geometry_complete.json',dict(groups=len(list((D/'geometry').glob('*.json'))),completed=time.time()))
if __name__=='__main__':main()
