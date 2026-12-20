"""Cache the issue #34 51-value pose/neighborhood feature vectors from frozen matrices."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import rankdata

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
BASE=F/'training_ready/issue34-full-features'
legacy=Path(__file__).resolve().parent.parent/'issue34_full_train'
sys.path.insert(0,str(legacy if legacy.exists() else BASE))
from extract import BANK, TRAIN_HASH, SEEDS, SAMPLES, validate_snapshot, load_plan, output_valid, resource, sha, atomic_json, release_cache

OUT=F/'training_ready/issue34-neighborhood'
SCHEMA='neighborhood-51-v1'
N=450
KEY=['input_id','instance','ref_chain1','ref_chain2']
NAMES=['own_iptm']+[f'neighbor_iptm_{i+1:02d}' for i in range(10)]+[f'neighbor_distance_{i+1:02d}' for i in range(10)]+[f'sibling_distance_{i+1:02d}' for i in range(29)]+['mean_iptm']
TRIU=np.triu_indices(N,1)
SIBLINGS=np.asarray([[j for j in range((i//30)*30,(i//30+1)*30) if j!=i] for i in range(N)])
assert len(NAMES)==51 and SIBLINGS.shape==(450,29)


def percentile(values):
    n=len(values)
    return (rankdata(values,method='average')-1)/(n-1) if n>1 else np.full(n,.5)


def make_features(matrix,undefined,iptm):
    """Select neighbors in raw distance order, then transform values without changing identities."""
    matrix=np.asarray(matrix,np.float64)
    undefined=np.asarray(undefined,bool)
    iptm=np.asarray(iptm,np.float64)
    assert matrix.shape==(N,N) and undefined.shape==(N,) and iptm.shape==(N,)
    assert np.isfinite(matrix).all() and np.isfinite(iptm).all()
    assert matrix.min()>=0 and matrix.max()<=1.000001 and np.all(matrix[undefined]==0)
    valid=np.isfinite(matrix)&np.isfinite(matrix.T)&~undefined[:,None]&~undefined[None,:]
    np.fill_diagonal(valid,False)
    d=1.-(matrix+matrix.T)/2.
    assert np.array_equal(d,d.T)
    # np.argsort(..., stable=True) preserves original increasing seed/sample order on ties.
    order=np.argsort(np.where(valid,d,np.inf),axis=1,kind='stable')[:,:10]
    top_valid=np.take_along_axis(valid,order,axis=1)
    nearest=np.where(top_valid,order,-1).astype(np.int16)
    top_dist=np.where(top_valid,np.take_along_axis(d,order,axis=1),np.nan)
    top_iptm=np.where(top_valid,iptm[order],np.nan)
    # 29 sibling slots. Sort finite values, leaving unavailable slots last.
    sibling_dist=np.take_along_axis(d,SIBLINGS,axis=1)
    sibling_valid=np.take_along_axis(valid,SIBLINGS,axis=1)
    sibling_order=np.argsort(np.where(sibling_valid,sibling_dist,np.inf),axis=1,kind='stable')
    sib_idx=np.take_along_axis(SIBLINGS,sibling_order,axis=1)
    sib_valid=np.take_along_axis(sibling_valid,sibling_order,axis=1)
    sib_ids=np.where(sib_valid,sib_idx,-1).astype(np.int16)
    sib_dist=np.where(sib_valid,np.take_along_axis(d,sib_idx,axis=1),np.nan)
    mean=np.full(N,iptm.mean())
    raw=np.column_stack([iptm,top_iptm,top_dist,sib_dist,mean])
    # One percentile population across all valid unordered pairs in the interface.
    upper_valid=valid[TRIU]
    rows,cols=TRIU[0][upper_valid],TRIU[1][upper_valid]
    pair_ranks=np.full((N,N),np.nan)
    ranks=percentile(d[rows,cols])
    pair_ranks[rows,cols]=ranks
    pair_ranks[cols,rows]=ranks
    iptm_ranks=percentile(iptm)
    rel=np.column_stack([iptm_ranks,np.where(top_valid,iptm_ranks[order],np.nan),
                         np.where(top_valid,np.take_along_axis(pair_ranks,order,axis=1),np.nan),
                         np.where(sib_valid,np.take_along_axis(pair_ranks,sib_idx,axis=1),np.nan),mean])
    assert raw.shape==rel.shape==(N,51) and np.array_equal(np.isnan(raw),np.isnan(rel))
    return raw,rel,nearest,sib_ids,valid.sum(axis=1),sibling_valid.sum(axis=1)


def valid_shard(path,entry):
    if not path.exists():return False
    with np.load(path,allow_pickle=False) as z:
        return (str(z['schema'])==SCHEMA and str(z['source_hash'])==entry['source_hash']
                and z['raw'].shape==(entry['interfaces'],N,51) and z['relative'].shape==z['raw'].shape)


def extract(entry):
    start=time.monotonic();ident=entry['input_id'];out=OUT/'shards'/f'{ident}.npz'
    if valid_shard(out,entry):return {'input_id':ident,'status':'reused'}
    plan=load_plan(entry)
    oldfile=BASE/'shards'/f'{ident}.npz'
    assert output_valid(oldfile,entry)
    matrixfile=BANK/'train'/f'{ident}.npz'
    keys=np.asarray([x['key'] for x in plan['interfaces']])
    pairs=np.asarray([x['model_pairs'] for x in plan['interfaces']])
    iptm=np.asarray([x['shipped_iptm'] for x in plan['interfaces']],dtype=np.float64)
    native=np.asarray([x['native_dockq'] for x in plan['interfaces']],dtype=np.float64)
    with np.load(matrixfile,allow_pickle=False) as z, np.load(oldfile,allow_pickle=False) as old:
        assert str(z['source_hash'])==str(old['source_hash'])==entry['source_hash']
        assert str(z['input_id'])==str(old['input_id'])==ident
        for n,expected in [('interfaces',keys),('model_chain_pairs',pairs),('seed_ids',SEEDS),('sample_ids',SAMPLES)]:
            assert np.array_equal(z[n],expected) and np.array_equal(old[n],expected),n
        assert np.allclose(z['native_dockq'],native,rtol=0,atol=5e-8) and np.array_equal(old['native_dockq'],native)
        assert np.allclose(z['shipped_iptm'],iptm,rtol=0,atol=1e-12) and np.array_equal(old['shipped_iptm'],iptm)
        assert json.loads(str(z['archive_sha256_json']))==json.loads(str(old['archive_sha256_json']))
        mats=z['dockq'];flags=z['no_contact_reference'];cached=old['agreement'];cols=old['agreement_names'].tolist()
        raw=[];rel=[];nn=[];siblings=[];valid_counts=[];within_counts=[]
        for i in range(len(keys)):
            x,y,a,b,c,d=make_features(mats[i],flags[i],iptm[i])
            assert np.array_equal(c,cached[i,:,cols.index('all_valid_neighbors')])
            assert np.array_equal(d,cached[i,:,cols.index('within_seed_valid_neighbors')])
            # Independently cross-check the earlier top-ten mean on the same rows.
            n=(a>=0).sum(axis=1)
            val=np.full(N,np.nan);np.divide(np.nansum(1.-x[:,11:21],axis=1),n,out=val,where=n>0)
            assert np.allclose(val,cached[i,:,cols.index('top10_mean_agreement')],rtol=0,atol=1e-12,equal_nan=True)
            raw.append(x);rel.append(y);nn.append(a);siblings.append(b);valid_counts.append(c);within_counts.append(d)
        raw=np.stack(raw);rel=np.stack(rel);nn=np.stack(nn);siblings=np.stack(siblings)
        counts=np.stack(valid_counts);within=np.stack(within_counts)
    tmp=out.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,schema=SCHEMA,source_hash=entry['source_hash'],input_id=ident,
                            interfaces=keys,model_chain_pairs=pairs,seed_ids=SEEDS,sample_ids=SAMPLES,
                            feature_names=NAMES,raw=raw,relative=rel,nearest_pose_index=nn,sibling_pose_index=siblings,
                            valid_counts=counts,within_valid_counts=within,native_dockq=native)
        f.flush();os.fsync(f.fileno())
    tmp.replace(out)
    release_cache(matrixfile);release_cache(out)
    return dict(input_id=ident,status='complete',interfaces=len(keys),seconds=time.monotonic()-start,
                nearest_missing_slots=int((nn<0).sum()),sibling_missing_slots=int((siblings<0).sum()))


def guard(previous,quota,unit,hard_cpu=85):
    previous,ram,host_ram,(cores,job_cores,host_cores)=resource(previous)
    other=max(cores-job_cores,0)
    other_host=max(host_cores-job_cores,0)
    cap=min(hard_cpu,int(95-other),int(os.cpu_count()-55-other_host))
    if os.cpu_count()-host_cores<50 or other_host+hard_cpu>os.cpu_count()-50:
        cap=min(cap,int(64-other))
    cap=max(1,cap)
    if cap!=quota:
        subprocess.run(['systemctl','--user','set-property','--runtime',unit,f'CPUQuota={cap*100}%'],
                       check=True,stdout=subprocess.DEVNULL)
    if ram>=190e9 or host_ram<200e9 or cores>100:
        raise RuntimeError(f'Aggregate guard: RAM {ram}, host RAM {host_ram}, account CPU {cores}')
    status=dict(account_ram_gb=ram/1e9,host_available_gb=host_ram/1e9,account_cores=cores,
                job_cores=job_cores,host_cores=host_cores,host_free_cores=os.cpu_count()-host_cores,service_quota_cores=cap)
    return previous,cap,status


def entries():
    index=json.loads((BANK/'plan_index.json').read_text())
    out=sorted([e for e in index['inputs'] if e['split']=='train'],key=lambda e:e['input_id'])
    assert len(out)==2135 and sum(e['interfaces'] for e in out)==6784
    return out


def run(workers):
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'shards').mkdir(exist_ok=True)
    validate_snapshot()
    all_entries=entries()
    pending=[e for e in sorted(all_entries,key=lambda e:-e['interfaces']) if not valid_shard(OUT/'shards'/f'{e["input_id"]}.npz',e)]
    complete=len(all_entries)-len(pending);failed=[];active={};start=time.monotonic();prev=None;quota=85
    print(f'{complete} cached; {len(pending)} remaining',flush=True)
    pool=ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            prev,quota,status=guard(prev,quota,'sabdab2-issue34-neighborhood-cache.service')
            limit=min(workers,quota)
            if status['account_ram_gb']>165 or status['host_free_cores']<50:limit=min(limit,32)
            while pending and len(active)<limit and status['account_ram_gb']<170 and status['account_cores']<95:
                e=pending.pop(0);active[pool.submit(extract,e)]=e
            if not active:time.sleep(2);continue
            done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                e=active.pop(future)
                try:r=future.result();complete+=1
                except Exception as exc:
                    r=dict(input_id=e['input_id'],status='failed',error=repr(exc));failed.append(r);print(r,flush=True)
                with (OUT/'extract_results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            status.update(completed=complete,total=len(all_entries),failed=len(failed),active=len(active),workers=limit,seconds=time.monotonic()-start)
            atomic_json(OUT/'extract_progress.json',status)
            with (OUT/'extract_resources.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
            if done and (complete//50!=(complete-len(done))//50 or not pending):print(json.dumps(status),flush=True)
            if len(failed)>=10:raise RuntimeError('Ten cache failures; stop and investigate')
    except BaseException:
        for proc in list(pool._processes.values()):proc.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    atomic_json(OUT/'extract_summary.json',dict(completed=complete,total=len(all_entries),failures=failed,seconds=time.monotonic()-start,schema=SCHEMA))
    if failed:raise RuntimeError(f'{len(failed)} failed inputs')


def assemble():
    import pandas as pd
    start=time.monotonic()
    index=pd.read_csv(BASE/'interface_index.csv',keep_default_na=False)
    folds=pd.read_csv(BASE/'fold_assignments.csv',keep_default_na=False)
    assert len(index)==6784 and len(folds)==2135 and not index.duplicated(KEY).any()
    inventory=json.loads((F/'train_pose15/inventory_train_val.json').read_text())
    index['unambiguous']=~index.input_id.map(lambda i:bool(inventory['inputs'][i]['equivalent_chains']))
    index['pilot_group']=index.pilot_group.astype(bool)
    assert index.groupby('merged_group').fold.nunique().max()==1
    assert index.groupby('input_id').fold.nunique().max()==1
    index.to_csv(OUT/'interface_index.csv',index=False)
    folds.to_csv(OUT/'fold_assignments.csv',index=False)
    shape=(6784,N,51)
    raw=np.lib.format.open_memmap(OUT/'raw.npy',mode='w+',dtype='float64',shape=shape)
    relative=np.lib.format.open_memmap(OUT/'relative.npy',mode='w+',dtype='float64',shape=shape)
    native=np.lib.format.open_memmap(OUT/'native_dockq.npy',mode='w+',dtype='float64',shape=(6784,N))
    at=0;missing=Counter();valid_pair_count=0
    for e in entries():
        p=OUT/'shards'/f'{e["input_id"]}.npz'
        assert valid_shard(p,e)
        with np.load(p,allow_pickle=False) as z:
            n=len(z['interfaces']);end=at+n
            assert index.iloc[at:end][KEY].values.tolist()==[[e['input_id'],*k] for k in z['interfaces'].tolist()]
            x=z['raw'];y=z['relative'];raw[at:end]=x;relative[at:end]=y;native[at:end]=z['native_dockq']
            assert np.array_equal(z['feature_names'],NAMES)
            missing['nearest_slots']+=int((z['nearest_pose_index']<0).sum())
            missing['sibling_slots']+=int((z['sibling_pose_index']<0).sum())
            missing['poses_no_neighbors']+=int((z['valid_counts']==0).sum())
            missing['poses_no_siblings']+=int((z['within_valid_counts']==0).sum())
            missing['poses_fewer_than_10_neighbors']+=int((z['valid_counts']<10).sum())
            valid_pair_count+=int(z['valid_counts'].sum()//2)
            for j,name in enumerate(NAMES):missing[name]+=int(np.isnan(x[:,:,j]).sum())
            at=end
    assert at==6784
    raw.flush();relative.flush();native.flush()
    # Exact split metadata and mapping audit inherited from independently verified frozen #34.
    audit=json.loads((BASE/'coverage_audit.json').read_text())
    largest=index[['input_id','merged_group']].drop_duplicates().groupby('merged_group').size().nlargest(2)
    info=dict(schema=SCHEMA,inputs=2135,interfaces=6784,pose_interface_rows=6784*N,feature_names=NAMES,
              snapshot_sha256=TRAIN_HASH,exact_fold_sha256=sha(BASE/'fold_assignments.csv'),
              exact_interface_index_sha256=sha(BASE/'interface_index.csv'),missing=dict(missing),
              valid_unordered_pairs=valid_pair_count,unambiguous_inputs=int(index.loc[index.unambiguous,'input_id'].nunique()),
              unambiguous_interfaces=int(index.unambiguous.sum()),mapping_methods=audit['mapping_methods'],
              missing_mapping_method_equivalent_rows=audit['missing_mapping_method_equivalent_rows'],
              largest_groups={k:int(v) for k,v in largest.items()},assembly_seconds=time.monotonic()-start)
    atomic_json(OUT/'feature_audit.json',info)
    print(json.dumps(info,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('extract','assemble'));p.add_argument('--workers',type=int,default=72);a=p.parse_args()
    if a.mode=='extract':run(a.workers)
    else:assemble()
