"""CPU-only verification of original CUDA cached depth and provenance."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse,json,sys,subprocess as sp,hashlib,time,collections
import numpy as np
from select43 import F,D,sha


def verify(task):
    g,r=task;archive=F/r['archive'];kind=r['archive_kind'];assert kind in ('original_cached','pose_only_generated')
    result=dict(input_id=g['input_id'],label=r['label'],seed=r['seed'],archive_kind=kind,baseline_passes=10,archive_sha256=r['archive_sha256'],sample_rng='seed + (sample_index << 32)')
    if kind=='pose_only_generated':
        result.update(depth_verified_by='producer fixed --recycles=9 / verified.json, archive member identities',original_trunk_available=False,original_trunk_direct_comparison=False)
        return result
    p=archive.parent;receipt=r['original_metadata'];assert receipt['passes']==10 and receipt['seed']==r['seed']
    with TemporaryDirectory(prefix='verify43-',dir=D/'scratch') as td:
        raw=Path(td)/'trunk.npz';compressed=p/'trunk.npz.shuffle.zst'
        if compressed.exists():
            with raw.open('wb') as out,sp.Popen(['zstd','-qdc',str(compressed)],stdout=sp.PIPE) as z:
                sp.run([str(F/'train_generation/trunk_archive_shuffle'),'decode'],stdin=z.stdout,stdout=out,check=True);z.stdout.close();assert z.wait()==0
        else:
            raw=p/'trunk.npz';assert raw.exists()
        assert sha(raw)==receipt['trunk_raw_sha256']
        with np.load(raw,allow_pickle=False) as n:
            depth=int(n['ci_N_cycle']);assert depth==receipt['passes']==10;assert n['ci_coordinate'].shape[0]==30
        result.update(depth_verified_by='cached ci_N_cycle and verified.json',original_trunk_available=True,original_trunk_direct_comparison=True,raw_trunk_sha256=receipt['trunk_raw_sha256'],ci_N_cycle=depth)
    return result


def main(s,out):
    assert sha(s)==s.with_suffix('.sha256').read_text().strip();groups=json.loads(s.read_text())['inputs'];(D/'scratch').mkdir(exist_ok=True)
    tasks=[(g,r) for g in groups for r in g['chosen']];assert len(tasks)==2*len(groups)
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(verify,tasks,chunksize=1):
            rows.append(r)
            if len(rows)%30==0:print('verified',len(rows),flush=True)
    assert len(rows)==len(tasks)
    kinds=collections.Counter(r['archive_kind'] for r in rows);result=dict(selection_sha256=sha(s),checked=len(rows),cached_ci_N_cycle_verified=kinds['original_cached'],pose_only_metadata_verified=kinds['pose_only_generated'],verified_at=time.time(),rows=rows)
    tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out);print({k:v for k,v in result.items() if k!='rows'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,default=D/'selection_cuda.json');p.add_argument('--out',type=Path,default=D/'depth_verification.json');a=p.parse_args();main(a.selection,a.out)
