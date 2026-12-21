"""Validate every committed endpoint using BioEmu2's all-atom physicality checks."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sqlite3
import subprocess
import time

import numpy as np

D=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue41-bioemu2-cluster222'
UNIT='issue41-bioemu2.service'


def topology(src):
    import bioemu2
    from bioemu2.sampling import expected_extra_bonds_from_system
    from bioemu2.physicality import _select_expected_extra_bonds
    entities=defaultdict(list)
    for record in json.loads((src/'job.json').read_text())['sequences']:
        q=record['protein'];entities[q['sequence']].append(q['id'])
    system=bioemu2.System(entities=[bioemu2.Protein(asym_ids=ids,sequence=seq) for seq,ids in entities.items()])
    top=system.topology
    native=json.loads((src/'base_features/confidence.template.json').read_text())['atoms']
    lookup={(a[1],int(a[2]),a[4]):i for i,a in enumerate(native)}
    keys=[(chain.chain_id,ordinal,atom.name) for chain in top.chains for ordinal,res in enumerate(chain.residues,1) for atom in res.atoms]
    assert len(keys)==len(set(keys))==len(lookup) and set(keys)==set(lookup)
    order=np.array([lookup[k] for k in keys]);protein=top.select('protein')
    # UNK is part of the model's protein alphabet but can be excluded by MDTraj's protein selector.
    # Every topology atom belongs to an explicitly supplied protein entity.
    protein=np.arange(len(keys),dtype=int)
    extra=_select_expected_extra_bonds(expected_extra_bonds_from_system(system,top),protein,len(keys));top.create_standard_bonds()
    return top,order,extra


def check(ident):
    import mdtraj
    from bioemu2.physicality import check_allatom_physicality,PhysicalityFilterMode
    src=D/'inputs'/ident;dest=D/'results'/ident
    with sqlite3.connect(f'file:{dest}/endpoints.sqlite?mode=ro',uri=True) as db:
        keys=db.execute('SELECT pose_index,replica FROM endpoints ORDER BY pose_index,replica').fetchall()
    output=dest/'geometry.json.gz';old=[]
    if output.exists():
        with gzip.open(output,'rt') as f:old=json.load(f)
    seen={(x['pose_index'],x['replica']) for x in old};missing=[key for key in keys if key not in seen]
    if not missing:return len(old),sum(not x['geometry_valid'] for x in old)
    top,order,extra=topology(src);coords=np.load(dest/'displaced.npy',mmap_mode='r',allow_pickle=False)
    for start in range(0,len(missing),15):
        batch=missing[start:start+15];xyz=np.stack([coords[p,r] for p,r in batch])[:,order,:]/10.
        traj=mdtraj.Trajectory(xyz,top)
        valid,stats,reasons=check_allatom_physicality(traj,mode=PhysicalityFilterMode.HIGH_QUALITY,expected_extra_bonds=extra)
        for i,(p,r) in enumerate(batch):
            old.append(dict(pose_index=p,replica=r,geometry_valid=bool(valid[i]),geometry_reason=reasons[i],geometry_counts={name:int(v[i]) for name,v in stats.items()}))
    tmp=output.with_suffix('.tmp')
    with gzip.open(tmp,'wt') as f:json.dump(old,f,allow_nan=False,separators=(',',':'))
    tmp.replace(output)
    return len(old),sum(not x['geometry_valid'] for x in old)


def active():
    return subprocess.run(['systemctl','--user','show',UNIT,'-p','ActiveState','--value'],capture_output=True,text=True).stdout.strip() in ('active','activating','deactivating')


def main():
    completed=set();errors={}
    with ProcessPoolExecutor(max_workers=8) as pool:
        while True:
            running=active();todo=[]
            for db in (D/'results').glob('*/endpoints.sqlite'):
                ident=db.parent.name
                if ident in completed or ident in errors:continue
                if not running or (db.parent/'complete.json').exists():todo.append(ident)
            if todo:
                futures={pool.submit(check,i):i for i in todo}
                for future,i in futures.items():
                    try:
                        count,flagged=future.result();print(i,count,flagged,flush=True);completed.add(i)
                    except Exception as e:errors[i]=repr(e);print(i,'geometry error',repr(e),flush=True)
                (D/'geometry_progress.json').write_text(json.dumps(dict(complete_inputs=sorted(completed),errors=errors,time=time.time()),indent=2))
            elif not running:break
            else:time.sleep(45)
    (D/'geometry_complete.json').write_text(json.dumps(dict(complete_inputs=sorted(completed),errors=errors,time=time.time()),indent=2))
    if errors:raise RuntimeError(errors)


if __name__=='__main__':main()
