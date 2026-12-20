"""Complete #36 sparse coordinate cache for frozen Train, deduplicated by mapped chain-pair sequence."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
PILOT=F/'training_ready/issue36-pose-distance-pilot'
BASE=F/'training_ready/issue34-full-features'
OUT=F/'training_ready/issue36-full-geometry'
legacy=Path(__file__).resolve().parent.parent/'issue36_pose_distance_pilot'
sys.path.insert(0,str(legacy if legacy.exists() else PILOT))
from stage import BANK, TRAIN_HASH, SEEDS, SAMPLES, load_plan, validate_snapshot, output_valid, sha, release_cache, atomic_json, resource, parse_pose, pair_deltas

SCHEMA='issue36-sparse-geometry-v1'
EXPECTED_INPUTS=2135
EXPECTED_INTERFACES=6784
EXPECTED_SHARED_GEOMETRIES=4214
EXPECTED_PAIRS=741469530
EXPECTED_STORED_PAIRS=462000226
RESERVE=100e9
PILOT_BY_INPUT=defaultdict(list)
if (PILOT/'manifest.json').is_file():
    pilot_manifest=json.loads((PILOT/'manifest.json').read_text())
    for entry in pilot_manifest['groups']:PILOT_BY_INPUT[entry['input_id']].append(entry)


def quota_headroom():
    lines=subprocess.check_output(['quota','-w'],text=True).splitlines()
    numbers=[s.split() for s in lines if s.lstrip().startswith('/dev/')]
    assert len(numbers)==1,numbers
    _,used,_,limit,*_=numbers[0]
    return (int(limit.rstrip('*'))-int(used.rstrip('*')))*1024


def signatures(pairs,counts):
    """Group identical sequences of unordered model-chain pairs over all 450 poses."""
    canonical=np.sort(pairs,axis=2)
    unique=[];ids=[];lookup={}
    for i,seq in enumerate(canonical):
        k=tuple(tuple(p) for p in seq.tolist())
        if k not in lookup:
            lookup[k]=len(unique)
            unique.append(i)
        j=lookup[k]
        assert np.array_equal(counts[i],counts[unique[j]])
        ids.append(j)
    return canonical,np.asarray(unique,dtype=np.int32),np.asarray(ids,dtype=np.int32)


def write_npz(path,**arrays):
    with path.open('wb') as f:
        np.savez(f,**arrays)
        f.flush();os.fsync(f.fileno())
    release_cache(path)


def valid_input(entry,deep=False):
    root=OUT/'shards'/entry['input_id']
    metadata=root/'metadata.npz'
    if not metadata.exists():return False
    with np.load(metadata,allow_pickle=False) as z:
        if str(z['schema'])!=SCHEMA or str(z['source_hash'])!=entry['source_hash']:
            raise ValueError(f'Existing cache schema or provenance differs: {entry["input_id"]}')
        assert str(z['input_id'])==entry['input_id']
        assert z['interfaces'].shape==(entry['interfaces'],3)
        assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
        ids=z['geometry_ids'];counts=z['counts']
        assert ids.shape==(entry['interfaces'],) and counts.shape==(entry['interfaces'],450)
        n=int(ids.max())+1
        assert sorted(set(ids.tolist()))==list(range(n))
        for j in range(n):
            p=root/f'geometry_{j:03d}.npz'
            assert p.is_file()
            if deep:
                i=int(np.flatnonzero(ids==j)[0])
                with np.load(p,allow_pickle=False) as g:
                    assert str(g['schema'])==SCHEMA and str(g['source_hash'])==entry['source_hash']
                    assert np.array_equal(g['counts'],counts[i]) and np.array_equal(g['model_pairs'],np.sort(z['model_pairs'][i],axis=1))
                    assert g['delta'].dtype==np.float32 and g['delta'].shape==(int(counts[i].sum()),3)
                    assert np.isfinite(g['delta']).all()
        return True


def build(entry):
    started=time.monotonic()
    ident=entry['input_id'];root=OUT/'shards'/ident
    if valid_input(entry):return dict(input_id=ident,status='reused',seconds=0)
    plan=load_plan(entry)
    assert output_valid(BASE/'shards'/f'{ident}.npz',entry)
    iface=plan['interfaces']
    keys=np.asarray([x['key'] for x in iface])
    pairs=np.asarray([x['model_pairs'] for x in iface])
    iptm=np.asarray([x['shipped_iptm'] for x in iface],dtype=np.float64)
    dockq=np.asarray([x['native_dockq'] for x in iface],dtype=np.float64)
    with np.load(BASE/'shards'/f'{ident}.npz',allow_pickle=False) as prior:
        assert np.array_equal(prior['interfaces'],keys) and np.array_equal(prior['model_chain_pairs'],pairs)
        assert np.array_equal(prior['seed_ids'],SEEDS) and np.array_equal(prior['sample_ids'],SAMPLES)
        assert np.array_equal(prior['shipped_iptm'],iptm) and np.array_equal(prior['native_dockq'],dockq)
        counts=prior['geometry'][:,:,8].astype(np.int64)
        checksums=json.loads(str(prior['archive_sha256_json']))
    canonical,unique,geometry_ids=signatures(pairs,counts)
    uc=counts[unique];up=canonical[unique]
    offsets=np.concatenate([np.zeros((len(uc),1),dtype=np.int64),np.cumsum(uc,axis=1)],axis=1)
    deltas=[np.empty((int(off[-1]),3),dtype=np.float32) for off in offsets]
    # Reuse exact checked pilot arrays and canonicalize signs to ordered chain IDs.
    reused=set()
    for record in PILOT_BY_INPUT.get(ident,[]):
        i=int(record['index']);j=int(geometry_ids[i])
        if j in reused:continue
        path=PILOT/'groups'/f'{record["slot"]:03d}.npz'
        with np.load(path,allow_pickle=False) as z:
            assert str(z['source_hash'])==entry['source_hash'] and int(z['interface_index'])==i
            assert z['interface'].tolist()==keys[i].tolist() and z['model_pairs'].tolist()==pairs[i].tolist()
            assert np.array_equal(z['counts'],counts[i]) and np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
            assert np.array_equal(z['iptm'],iptm[i].astype(np.float32)) and np.array_equal(z['dockq'],dockq[i].astype(np.float32))
            x=z['delta'];assert x.shape==deltas[j].shape and x.dtype==np.float32 and np.isfinite(x).all()
            deltas[j][:]=x
            for k in range(450):
                if pairs[i,k,0]!=canonical[i,k,0]:
                    deltas[j][offsets[j,k]:offsets[j,k+1]]*=-1
            reused.add(j)
    todo=[j for j in range(len(unique)) if j not in reused]
    fallback=0
    if todo:
        archives=defaultdict(dict)
        for i,pose in enumerate(plan['poses']):
            archives[pose['archive']][pose['member']]=i
        assert len(archives)==15 and set(archives)==set(checksums)
        seen_all=set()
        for archive,members in archives.items():
            path=F/archive
            assert sha(path)==checksums[archive],archive
            seen=set();proc=subprocess.Popen(['zstd','-qdc','--',str(path)],stdout=subprocess.PIPE)
            try:
                with tarfile.open(fileobj=proc.stdout,mode='r|') as stream:
                    for member in stream:
                        if member.name not in members:continue
                        assert member.isfile() and member.name not in seen
                        seen.add(member.name);k=members[member.name]
                        assert k not in seen_all;seen_all.add(k)
                        selected={tuple(up[j,k]) for j in todo}
                        coords,fb=parse_pose(stream.extractfile(member).read(),{c for pair in selected for c in pair})
                        fallback+=fb
                        computed={p:pair_deltas(coords[p[0]],coords[p[1]]) for p in selected}
                        for j in todo:
                            pair=tuple(up[j,k]);d=computed[pair]
                            assert len(d)==uc[j,k],(ident,k,pair,len(d),uc[j,k])
                            deltas[j][offsets[j,k]:offsets[j,k+1]]=d
                assert proc.wait(timeout=30)==0 and seen==set(members)
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
                proc.stdout.close();release_cache(path)
        assert len(seen_all)==450
    tmp=OUT/'shards'/f'.{ident}.{os.getpid()}.part'
    tmp.mkdir()
    try:
        for j,x in enumerate(deltas):
            assert x.shape==(int(uc[j].sum()),3) and np.isfinite(x).all()
            write_npz(tmp/f'geometry_{j:03d}.npz',schema=SCHEMA,input_id=ident,source_hash=entry['source_hash'],
                      geometry_id=j,delta=x,counts=uc[j],model_pairs=up[j],seed_ids=SEEDS,sample_ids=SAMPLES)
        write_npz(tmp/'metadata.npz',schema=SCHEMA,input_id=ident,source_hash=entry['source_hash'],
                  interfaces=keys,model_pairs=pairs,geometry_ids=geometry_ids,counts=counts,
                  shipped_iptm=iptm,native_dockq=dockq,seed_ids=SEEDS,sample_ids=SAMPLES,
                  representative_fallbacks=fallback,reused_pilot_geometries=len(reused))
        assert not root.exists()
        tmp.rename(root)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return dict(input_id=ident,status='complete',seconds=time.monotonic()-started,
                interfaces=len(keys),geometries=len(unique),interface_pairs=int(counts.sum()),
                stored_pairs=int(uc.sum()),reused_pilot_geometries=len(reused),representative_fallbacks=fallback)


def entries():
    a=json.loads((BANK/'plan_index.json').read_text())
    out=sorted([e for e in a['inputs'] if e['split']=='train'],key=lambda e:e['input_id'])
    assert len(out)==EXPECTED_INPUTS and sum(e['interfaces'] for e in out)==EXPECTED_INTERFACES
    return out


def verify_all(all_entries):
    """Full independent metadata and geometry audit; write a compact explicit lookup CSV."""
    import csv
    interfaces=geometries=interface_pairs=stored_pairs=fallback=reused=empty=0
    rows=[]
    for e in all_entries:
        ident=e['input_id'];assert valid_input(e,deep=True)
        root=OUT/'shards'/ident
        with np.load(root/'metadata.npz',allow_pickle=False) as z, np.load(BASE/'shards'/f'{ident}.npz',allow_pickle=False) as old:
            for k,prior in [('interfaces','interfaces'),('model_pairs','model_chain_pairs'),('shipped_iptm','shipped_iptm'),('native_dockq','native_dockq')]:
                assert np.array_equal(z[k],old[prior]),(ident,k)
            counts=z['counts'];assert np.array_equal(counts,old['geometry'][:,:,8])
            canon,unique,ids=signatures(z['model_pairs'],counts)
            assert np.array_equal(z['geometry_ids'],ids)
            interfaces+=len(ids);geometries+=len(unique);interface_pairs+=int(counts.sum());stored_pairs+=int(counts[unique].sum())
            fallback+=int(z['representative_fallbacks']);reused+=int(z['reused_pilot_geometries']);empty+=int((counts==0).sum())
            for i,key in enumerate(z['interfaces'].tolist()):
                rows.append(dict(input_id=ident,interface_index=i,instance=key[0],ref_chain1=key[1],ref_chain2=key[2],
                                 geometry_id=int(ids[i]),pairs=int(counts[i].sum()),empty_poses=int((counts[i]==0).sum()),
                                 source_hash=e['source_hash'],metadata_path=f'shards/{ident}/metadata.npz',
                                 geometry_path=f'shards/{ident}/geometry_{int(ids[i]):03d}.npz'))
    assert interfaces==EXPECTED_INTERFACES and geometries==EXPECTED_SHARED_GEOMETRIES
    assert interface_pairs==EXPECTED_PAIRS and stored_pairs==EXPECTED_STORED_PAIRS
    assert len(rows)==interfaces and len({(x['input_id'],x['interface_index']) for x in rows})==interfaces
    with (OUT/'interface_index.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    bytes_used=sum(p.stat().st_size for p in (OUT/'shards').rglob('*.npz'))
    return dict(inputs=len(all_entries),interfaces=interfaces,unique_geometries=geometries,
                physical_poses=len(all_entries)*450,pose_interface_examples=interfaces*450,interface_pairs=interface_pairs,
                stored_pairs=stored_pairs,empty_poses=empty,reused_pilot_geometries=reused,
                representative_fallbacks=fallback,cache_bytes=bytes_used,snapshot_sha256=TRAIN_HASH,schema=SCHEMA)


def load_group(input_id,interface_index,root=OUT):
    """Same four arrays as #36's pilot loader; geometry orientation is canonical."""
    path=root/'shards'/input_id
    with np.load(path/'metadata.npz',allow_pickle=False) as z:
        i=int(interface_index);assert 0<=i<len(z['interfaces'])
        j=int(z['geometry_ids'][i]);score=z['shipped_iptm'][i].astype(np.float32)
        target=z['native_dockq'][i].astype(np.float32);counts=z['counts'][i]
        pairs=np.sort(z['model_pairs'][i],axis=1);source=str(z['source_hash'])
    with np.load(path/f'geometry_{j:03d}.npz',allow_pickle=False) as g:
        assert str(g['source_hash'])==source and np.array_equal(g['counts'],counts)
        assert np.array_equal(g['model_pairs'],pairs)
        delta=g['delta']
    assert delta.shape==(int(counts.sum()),3) and counts.shape==score.shape==target.shape==(450,)
    return delta,counts,score,target


def run(workers):
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'shards').mkdir(exist_ok=True)
    start=time.monotonic();validate_snapshot()
    all_entries=entries()
    pending=[e for e in sorted(all_entries,key=lambda e:(-e['tokens'],e['input_id'])) if not valid_input(e)]
    complete=len(all_entries)-len(pending);failed=[];active={};prev=None;quota=85
    print(f'{complete} verified inputs, {len(pending)} pending; quota {quota_headroom()/1e9:.2f} GB free',flush=True)
    pool=ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            prev,ram,host_ram,(cores,job,host_cores)=resource(prev)
            other=max(0,cores-job);host_other=max(0,host_cores-job)
            cap=min(85,int(95-other),int(os.cpu_count()-55-host_other))
            if os.cpu_count()-host_cores<50 or host_other+85>os.cpu_count()-50:
                cap=min(cap,int(64-other))
            cap=max(1,cap)
            if cap!=quota:
                subprocess.run(['systemctl','--user','set-property','--runtime','sabdab2-issue36-full-geometry.service',f'CPUQuota={cap*100}%'],
                               check=True,stdout=subprocess.DEVNULL);quota=cap
            if ram>=190e9 or host_ram<200e9 or cores>100:raise RuntimeError(f'Resource guard ram={ram} host={host_ram} cpu={cores}')
            headroom=quota_headroom()
            limit=min(workers,quota) if ram<165e9 else min(workers,24)
            if headroom<RESERVE+1e9:limit=0
            while pending and len(active)<limit and ram<170e9 and cores<95:
                e=pending.pop(0);active[pool.submit(build,e)]=e
            if not active:
                if pending and headroom<RESERVE+1e9:raise RuntimeError(f'Quota headroom {headroom/1e9:.2f} GB; completed shards preserved')
                time.sleep(2);continue
            done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                e=active.pop(future)
                try:r=future.result();complete+=1
                except Exception as exc:r=dict(input_id=e['input_id'],status='failed',error=repr(exc));failed.append(r);print(r,flush=True)
                with (OUT/'results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            status=dict(completed=complete,total=EXPECTED_INPUTS,failed=len(failed),active=len(active),workers=limit,
                        seconds=time.monotonic()-start,account_cores=cores,account_ram_gb=ram/1e9,
                        host_available_gb=host_ram/1e9,host_free_cores=os.cpu_count()-host_cores,
                        quota_headroom_gb=headroom/1e9,job_cpu_quota=quota)
            atomic_json(OUT/'progress.json',status)
            with (OUT/'resources.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
            if done and (complete//50!=(complete-len(done))//50 or not pending):print(json.dumps(status),flush=True)
            if len(failed)>=10:raise RuntimeError('Ten failed inputs; stop and inspect before resuming')
    except BaseException:
        for p in list(pool._processes.values()):p.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    if failed:raise RuntimeError(f'{len(failed)} failed inputs; completed shards preserved')
    elapsed=time.monotonic()-start
    print('All input shards staged; performing full coverage verification',flush=True)
    audit=verify_all(all_entries)
    audit.update(build_seconds=elapsed,total_seconds=time.monotonic()-start,quota_headroom_bytes=quota_headroom(),failures=[])
    atomic_json(OUT/'summary.json',audit);print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=64);a=p.parse_args();run(a.workers)
