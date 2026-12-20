"""Verify frozen splits, build the Val sparse geometry cache, and freeze uniform-family draws."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import numpy as np
import pandas as pd

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
TRAIN=F/'training_ready/issue36-full-geometry'
VAL=F/'training_ready/issue38-val-geometry'
OUT=F/'training_ready/issue38-uniform-family'
BASE=F/'training_ready/issue34-full-features'
PILOT=F/'training_ready/issue36-pose-distance-pilot'
legacy=Path(__file__).resolve().parent.parent/'issue36_full_geometry'
sys.path.insert(0,str(legacy if legacy.exists() else TRAIN))
from full_cache import BANK,TRAIN_HASH,SEEDS,SAMPLES,SCHEMA,parse_pose,pair_deltas,sha,release_cache,atomic_json,resource,quota_headroom,write_npz

EPOCHS=50
DRAWS=6784
GROUPS=222
SEED=20261219
KEY=['input_id','instance','ref_chain1','ref_chain2']


def val_plan(entry):
    with gzip.open(BANK/'plans'/f'{entry["input_id"]}.json.gz','rt') as f:plan=json.load(f)
    digest=plan.pop('source_hash')
    assert digest==entry['source_hash']==hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    plan['source_hash']=digest
    assert plan['split']=='val' and [(p['seed'],p['sample']) for p in plan['poses']]==list(zip(SEEDS.tolist(),SAMPLES.tolist()))
    assert len(plan['interfaces'])==entry['interfaces']
    return plan


def inspect_split(entries):
    """Independently verify the full frozen Val labels/mappings against the matrix snapshot."""
    start=time.monotonic();snapshot=BANK/'scores_snapshot.csv.gz'
    td=hashlib.sha256();vd=hashlib.sha256()
    counts=Counter()
    with gzip.open(snapshot,'rb') as f:
        header=f.readline();td.update(header);vd.update(header)
        for line in f:
            if line.startswith(b'train,'):td.update(line);counts['train']+=1
            elif line.startswith(b'val,'):vd.update(line);counts['val']+=1
            else:raise ValueError('Unexpected split in original snapshot')
    assert td.hexdigest()==TRAIN_HASH and counts=={'train':3365100,'val':494550}
    # Stream only Val rows to pandas without touching official test.
    from io import BytesIO
    buf=BytesIO()
    with gzip.open(snapshot,'rb') as f:
        buf.write(f.readline())
        for line in f:
            if line.startswith(b'val,'):buf.write(line)
    buf.seek(0)
    data=pd.read_csv(buf,keep_default_na=False,dtype={k:str for k in KEY+['model_chain1','model_chain2']},float_precision='round_trip')
    assert len(data)==494550 and set(data.split)=={'val'}
    empty_ids={e['input_id'] for e in entries if e['interfaces']==0}
    assert len(empty_ids)==1
    for ident in empty_ids:
        part=data[data.input_id==ident]
        assert len(part)>0 and set(part.status)=={'no_native_contact'}
        assert all(len(g)==450 and set(zip(g.seed,g.sample_id))==set(zip(SEEDS,SAMPLES)) for _,g in part.groupby(KEY))
    data=data[data.status=='scored'].sort_values(KEY+['seed','sample_id'])
    assert len(data)==1029*450 and not data.duplicated(KEY+['seed','sample_id']).any()
    by=data.groupby('input_id',sort=False)
    rows=[]
    for entry in entries:
        plan=val_plan(entry);ident=entry['input_id']
        if not entry['interfaces']:
            assert ident in empty_ids and ident not in by.groups
            continue
        part=by.get_group(ident).sort_values(KEY+['seed','sample_id'])
        expected=[[ident,*i['key']] for i in plan['interfaces']]
        assert part[KEY].iloc[::450].values.tolist()==expected
        assert np.array_equal(part.seed.to_numpy(),np.tile(SEEDS,len(expected)))
        assert np.array_equal(part.sample_id.to_numpy(),np.tile(SAMPLES,len(expected)))
        pair=np.asarray([x['model_pairs'] for x in plan['interfaces']]).reshape(-1,2)
        assert part[['model_chain1','model_chain2']].values.tolist()==pair.tolist()
        assert np.allclose(pd.to_numeric(part.dockq),np.asarray([i['native_dockq'] for i in plan['interfaces']]).ravel(),atol=1e-12,rtol=0)
        assert np.allclose(pd.to_numeric(part.iptm),np.asarray([i['shipped_iptm'] for i in plan['interfaces']]).ravel(),atol=1e-12,rtol=0)
        rows.extend(dict(zip(KEY,key),interface_index=i) for i,key in enumerate(expected))
    val_index=pd.DataFrame(rows)
    tr=pd.read_csv(TRAIN/'interface_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
    assert len(tr)==6784 and len(val_index)==1029 and not tr.duplicated(KEY).any()
    frozen_train=pd.read_csv(BASE/'interface_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
    assert frozen_train[KEY].values.tolist()==tr[KEY].values.tolist()
    train_folds=pd.read_csv(BASE/'fold_assignments.csv',keep_default_na=False)
    tr=tr.merge(train_folds[['input_id','merged_group']],on='input_id',validate='many_to_one')
    assert tr.merged_group.nunique()==GROUPS and len(tr)==DRAWS and tr.input_id.nunique()==2135
    # Reuse exactly the validation group-builder and published eligibility bound.
    src=F/'training_ready/validation_draft/build.py'
    spec=importlib.util.spec_from_file_location('validation_build',src)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    all_rows=list(csv.DictReader((F/'msa_only_jobs/instances.csv').open()))
    relevant=[r for r in all_rows if r['split']=='train' and int(r['tokens_nominal'])<=2000]
    lookup={}
    for group in mod.group_examples(relevant):
        clusters=sorted({r['ab_ag_cluster'] for r in group},key=lambda x:(int(x) if x.isdigit() else float('inf'),x))
        label='merged:'+','.join(clusters)
        for row in group:
            ident=row['input_id'];assert ident not in lookup or lookup[ident]==label;lookup[ident]=label
    assert all(lookup[r.input_id]==r.merged_group for r in tr.itertuples())
    val_index['merged_group']=val_index.input_id.map(lookup)
    assert val_index.merged_group.notna().all() and val_index.input_id.nunique()==363
    assert set(tr.input_id).isdisjoint({e['input_id'] for e in entries}) and set(tr.merged_group).isdisjoint({lookup[e['input_id']] for e in entries})
    inv=json.loads((F/'train_pose15/inventory_train_val.json').read_text())
    assert all(inv['split_by_input'][i]=='train' for i in tr.input_id.unique())
    assert all(inv['split_by_input'][e['input_id']]=='val' for e in entries)
    test={r['input_id'] for r in all_rows if r['split']=='test'}
    assert test.isdisjoint(tr.input_id) and test.isdisjoint({e['input_id'] for e in entries})
    tr.to_csv(OUT/'train_index.csv',index=False)
    val_index.to_csv(OUT/'val_index_pre_geometry.csv',index=False)
    info=dict(train_inputs=2135,train_interfaces=6784,train_groups=222,val_inputs=364,val_scored_inputs=363,val_empty_inputs=sorted(empty_ids),val_interfaces=1029,
              val_groups=int(val_index.merged_group.nunique()),train_snapshot_sha256=td.hexdigest(),val_snapshot_sha256=vd.hexdigest(),
              frozen_train_index_sha256=sha(TRAIN/'interface_index.csv'),frozen_group_assignments_sha256=sha(BASE/'fold_assignments.csv'),
              group_builder_sha256=sha(src),val_mapping_methods={str(k):int(v) for k,v in data.mapping_method.value_counts().items()},
              disjoint_inputs_groups_and_test=True,verification_seconds=time.monotonic()-start)
    atomic_json(OUT/'split_audit.json',info);print(json.dumps(info,indent=2),flush=True)
    return info


def pair_geometry(a,b):
    _,ra,rep_a,tree_a=a;_,rb,rep_b,tree_b=b
    contact=tree_a.sparse_distance_matrix(tree_b,10.,output_type='ndarray')
    near=contact['v']<10.;stride=len(rep_b)
    ids=np.unique(ra[contact['i'][near]].astype(np.int64)*stride+rb[contact['j'][near]])
    d=rep_a[ids//stride]-rep_b[ids%stride]
    return d,bool((contact['v']<5.).any())


def valid_input(entry):
    p=VAL/'shards'/entry['input_id']/'metadata.npz'
    if not p.exists():return False
    with np.load(p,allow_pickle=False) as z:
        assert str(z['schema'])==SCHEMA and str(z['source_hash'])==entry['source_hash']
        assert len(z['interfaces'])==entry['interfaces'] and np.array_equal(z['seed_ids'],SEEDS)
        assert np.array_equal(z['sample_ids'],SAMPLES)
        assert all((p.parent/f'geometry_{i:03d}.npz').is_file() for i in set(z['geometry_ids'].tolist()))
    return True


def build(entry):
    t0=time.monotonic();ident=entry['input_id'];root=VAL/'shards'/ident
    if valid_input(entry):return dict(input_id=ident,status='reused',seconds=0)
    plan=val_plan(entry);iface=plan['interfaces']
    if not iface:
        with np.load(BANK/'val'/f'{ident}.npz',allow_pickle=False) as z:
            assert str(z['source_hash'])==entry['source_hash'] and str(z['input_id'])==ident
            assert z['interfaces'].shape==(0,3) and z['model_chain_pairs'].shape==(0,450,2)
            assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
        tmp=VAL/'shards'/f'.{ident}.{os.getpid()}.part';tmp.mkdir()
        write_npz(tmp/'metadata.npz',schema=SCHEMA,input_id=ident,source_hash=entry['source_hash'],
                  interfaces=np.empty((0,3),dtype=str),model_pairs=np.empty((0,450,2),dtype=str),
                  geometry_ids=np.empty(0,np.int32),counts=np.empty((0,450),np.int64),
                  shipped_iptm=np.empty((0,450),np.float64),native_dockq=np.empty((0,450),np.float64),
                  seed_ids=SEEDS,sample_ids=SAMPLES,representative_fallbacks=0,
                  reused_pilot_geometries=0)
        tmp.rename(root)
        return dict(input_id=ident,status='complete',interfaces=0,reason='no_native_contact')
    keys=np.asarray([x['key'] for x in iface]);pairs=np.asarray([x['model_pairs'] for x in iface])
    native=np.asarray([x['native_dockq'] for x in iface],np.float64);iptm=np.asarray([x['shipped_iptm'] for x in iface],np.float64)
    with np.load(BANK/'val'/f'{ident}.npz',allow_pickle=False) as z:
        assert str(z['source_hash'])==entry['source_hash'] and str(z['input_id'])==ident
        assert np.array_equal(z['interfaces'],keys) and np.array_equal(z['model_chain_pairs'],pairs)
        assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
        assert np.allclose(z['native_dockq'],native,rtol=0,atol=5e-8) and np.allclose(z['shipped_iptm'],iptm,rtol=0,atol=1e-12)
        checksums=json.loads(str(z['archive_sha256_json']));no_contact=z['no_contact_reference'];policies=z['atom_policy']
    canonical=np.sort(pairs,axis=2);lookup={};unique=[];ids=[]
    for i,seq in enumerate(canonical):
        name=tuple(map(tuple,seq.tolist()))
        if name not in lookup:lookup[name]=len(unique);unique.append(i)
        ids.append(lookup[name])
    ids=np.asarray(ids,dtype=np.int32);up=canonical[unique]
    deltas=[[None]*450 for _ in unique];counts=np.empty((len(unique),450),dtype=np.int64)
    contact5=np.empty_like(counts,dtype=bool)
    archives=defaultdict(dict)
    for j,pose in enumerate(plan['poses']):archives[pose['archive']][pose['member']]=j
    assert len(archives)==15 and set(archives)==set(checksums)
    fallback=0;seen_all=set()
    for archive,members in archives.items():
        path=F/archive;assert sha(path)==checksums[archive]
        seen=set();proc=subprocess.Popen(['zstd','-qdc','--',str(path)],stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as stream:
                for member in stream:
                    if member.name not in members:continue
                    assert member.isfile() and member.name not in seen
                    seen.add(member.name);j=members[member.name];assert j not in seen_all;seen_all.add(j)
                    selected={tuple(p) for p in up[:,j]}
                    coords,fb=parse_pose(stream.extractfile(member).read(),{c for p in selected for c in p})
                    fallback+=fb;computed={p:pair_geometry(coords[p[0]],coords[p[1]]) for p in selected}
                    for i,p in enumerate(up[:,j]):
                        d,c5=computed[tuple(p)];deltas[i][j]=d;counts[i,j]=len(d);contact5[i,j]=c5
            assert proc.wait(timeout=30)==0 and seen==set(members)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close();release_cache(path)
    assert len(seen_all)==450
    # Cache-defined no-contact rows must have no native DockQ contacts; exact for all-atom policies.
    raw_undefined=~contact5[ids]
    all_atoms=policies=='all_atoms'
    mismatch=int((raw_undefined[all_atoms]!=no_contact[all_atoms]).sum())
    assert mismatch==0,(ident,mismatch)
    tmp=VAL/'shards'/f'.{ident}.{os.getpid()}.part';tmp.mkdir()
    import shutil
    try:
        for i,x in enumerate(deltas):
            d=np.concatenate(x,axis=0);assert d.shape==(int(counts[i].sum()),3) and d.dtype==np.float32 and np.isfinite(d).all()
            write_npz(tmp/f'geometry_{i:03d}.npz',schema=SCHEMA,input_id=ident,source_hash=entry['source_hash'],
                      geometry_id=i,delta=d,counts=counts[i],model_pairs=up[i],seed_ids=SEEDS,sample_ids=SAMPLES)
        write_npz(tmp/'metadata.npz',schema=SCHEMA,input_id=ident,source_hash=entry['source_hash'],
                  interfaces=keys,model_pairs=pairs,geometry_ids=ids,counts=counts[ids],
                  shipped_iptm=iptm,native_dockq=native,seed_ids=SEEDS,sample_ids=SAMPLES,
                  representative_fallbacks=fallback,reused_pilot_geometries=0,atom_policies=policies,
                  no_contact_reference=no_contact,contact5=contact5[ids])
        tmp.rename(root)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return dict(input_id=ident,status='complete',seconds=time.monotonic()-t0,interfaces=len(keys),
                geometries=len(unique),interface_pairs=int(counts[ids].sum()),stored_pairs=int(counts.sum()),
                representative_fallbacks=fallback,all_atom_no_contact_mismatches=mismatch)


def verify_and_schedule(entries):
    val=pd.read_csv(OUT/'val_index_pre_geometry.csv',keep_default_na=False,dtype={k:str for k in KEY})
    tr=pd.read_csv(OUT/'train_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
    rows=[];pairs=shared=geometries=empty=fallback=0
    for e in entries:
        ident=e['input_id'];root=VAL/'shards'/ident;assert valid_input(e)
        plan=val_plan(e)
        with np.load(root/'metadata.npz',allow_pickle=False) as z:
            assert z['interfaces'].tolist()==[x['key'] for x in plan['interfaces']]
            assert z['model_pairs'].tolist()==[x['model_pairs'] for x in plan['interfaces']]
            if not plan['interfaces']:
                assert z['native_dockq'].shape==z['shipped_iptm'].shape==(0,450)
                continue
            assert np.array_equal(z['native_dockq'],np.asarray([x['native_dockq'] for x in plan['interfaces']]))
            assert np.array_equal(z['shipped_iptm'],np.asarray([x['shipped_iptm'] for x in plan['interfaces']]))
            ids=z['geometry_ids'];cnt=z['counts'];pairs+=int(cnt.sum());empty+=int((cnt==0).sum())
            fallback+=int(z['representative_fallbacks'])
            for j in sorted(set(ids.tolist())):
                i=int(np.flatnonzero(ids==j)[0]);geometries+=1
                with np.load(root/f'geometry_{j:03d}.npz',allow_pickle=False) as g:
                    d=g['delta'];assert d.dtype==np.float32 and d.shape==(int(cnt[i].sum()),3) and np.isfinite(d).all()
                    assert np.array_equal(g['counts'],cnt[i]) and np.array_equal(g['model_pairs'],np.sort(z['model_pairs'][i],axis=1))
                    shared+=len(d)
            for i,key in enumerate(z['interfaces'].tolist()):
                rows.append(dict(zip(KEY,[ident,*key]),interface_index=i,geometry_id=int(ids[i]),pairs=int(cnt[i].sum()),empty_poses=int((cnt[i]==0).sum())))
    data=pd.DataFrame(rows);assert len(data)==1029 and data.input_id.nunique()==363
    val=val.drop(columns=['interface_index']).merge(data,on=KEY,how='inner',validate='one_to_one')
    assert len(val)==1029
    val.to_csv(OUT/'val_index.csv',index=False)
    info=dict(inputs=364,scored_inputs=363,empty_inputs=1,interfaces=1029,geometries=geometries,pairs=pairs,shared_pairs=shared,empty_poses=empty,fallbacks=fallback,
              pose_interface_examples=1029*450,cache_bytes=sum(p.stat().st_size for p in (VAL/'shards').rglob('*.npz')),failures=[])
    atomic_json(VAL/'summary.json',info);print(json.dumps(info,indent=2),flush=True)
    # Pre-generate all draws; each rank has its own epoch-specific reproducible random stream.
    labels=sorted(tr.merged_group.unique());assert len(labels)==GROUPS
    members=[np.flatnonzero(tr.merged_group.to_numpy()==g) for g in labels]
    steps=(DRAWS+2)//3;assert steps==2262
    schedule=np.full((EPOCHS,steps,3),-1,dtype=np.int32);reports=[]
    for ep in range(EPOCHS):
        for rank in range(3):
            rng=np.random.default_rng(np.random.SeedSequence([SEED,ep+1,rank]))
            n=steps if rank==0 else steps-1
            families=rng.integers(0,GROUPS,size=n)
            schedule[ep,:n,rank]=[rng.choice(members[g]) for g in families]
        real=schedule[ep][schedule[ep]>=0];assert len(real)==DRAWS and (schedule[ep,-1,1:]==-1).all()
        count=Counter(tr.iloc[real].merged_group)
        reports.append(dict(epoch=ep+1,seed=SEED,draws=len(real),unique_interfaces=len(set(real.tolist())),
                            unique_inputs=int(tr.iloc[real].input_id.nunique()),families_drawn=len(count),
                            sha256=hashlib.sha256(schedule[ep].tobytes()).hexdigest(),
                            family_draw_counts={g:int(count[g]) for g in labels}))
    np.save(OUT/'schedule.npy',schedule)
    atomic_json(OUT/'schedule_audit.json',dict(seed=SEED,epochs=EPOCHS,draws_per_epoch=DRAWS,rank_streams='SeedSequence([seed, epoch, rank])',
                                               schedule_sha256=sha(OUT/'schedule.npy'),epochs_detail=reports))
    assert sha(OUT/'train_index.csv') and sha(OUT/'val_index.csv')
    atomic_json(OUT/'ready.json',dict(train_index_sha256=sha(OUT/'train_index.csv'),val_index_sha256=sha(OUT/'val_index.csv'),
                                     schedule_sha256=sha(OUT/'schedule.npy'),val_summary_sha256=sha(VAL/'summary.json')))


def run(workers):
    OUT.mkdir(parents=True,exist_ok=True);VAL.mkdir(parents=True,exist_ok=True);(VAL/'shards').mkdir(exist_ok=True)
    index=json.loads((BANK/'plan_index.json').read_text())
    entries=sorted([e for e in index['inputs'] if e['split']=='val'],key=lambda e:e['input_id'])
    assert len(entries)==364 and sum(e['interfaces'] for e in entries)==1029
    inspect_split(entries)
    start=time.monotonic();pending=[e for e in sorted(entries,key=lambda e:-e['tokens']) if not valid_input(e)]
    active={};failed=[];complete=len(entries)-len(pending);prev=None;quota=75
    pool=ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            prev,ram,host,(cores,job,hostcores)=resource(prev)
            cap=max(1,min(75,int(95-max(0,cores-job)),int(os.cpu_count()-55-max(0,hostcores-job))))
            if os.cpu_count()-hostcores<50:cap=min(cap,max(1,int(64-max(0,cores-job))))
            if cap!=quota:
                subprocess.run(['systemctl','--user','set-property','--runtime','sabdab2-issue38-prepare.service',f'CPUQuota={cap*100}%'],check=True,stdout=subprocess.DEVNULL);quota=cap
            if ram>190e9 or host<200e9 or cores>100 or quota_headroom()<100e9:raise RuntimeError('Preprocessing resource guard')
            limit=min(workers,cap) if ram<165e9 else min(workers,24)
            while pending and len(active)<limit and cores<95 and ram<170e9:
                e=pending.pop(0);active[pool.submit(build,e)]=e
            if not active:time.sleep(2);continue
            done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                e=active.pop(future)
                try:r=future.result();complete+=1
                except Exception as exc:r=dict(input_id=e['input_id'],status='failed',error=repr(exc));failed.append(r);print(r,flush=True)
                with (VAL/'results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            status=dict(completed=complete,total=364,failed=len(failed),active=len(active),seconds=time.monotonic()-start,
                        account_cores=cores,account_ram_gb=ram/1e9,host_free_cores=os.cpu_count()-hostcores,quota_headroom_gb=quota_headroom()/1e9)
            atomic_json(VAL/'progress.json',status)
            if done and (complete//20!=(complete-len(done))//20 or not pending):print(json.dumps(status),flush=True)
            if len(failed)>=5:raise RuntimeError('Val cache validation failures')
    except BaseException:
        for p in list(pool._processes.values()):p.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    if failed:raise RuntimeError(f'{len(failed)} Val failures')
    verify_and_schedule(entries)
    print(f'Val cache and draw schedule ready after {time.monotonic()-start:.2f}s',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=56);a=p.parse_args();run(a.workers)
