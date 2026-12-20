"""CPU-only staging of precisely 300 complete Train interface groups for issue #36."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
BASE=F/'training_ready/issue34-full-features'
OUT=F/'training_ready/issue36-pose-distance-pilot'
legacy=Path(__file__).resolve().parent.parent/'issue34_full_train'
sys.path.insert(0,str(legacy if legacy.exists() else BASE))
from extract import BANK, TRAIN_HASH, SEEDS, SAMPLES, load_plan, validate_snapshot, output_valid, sha, release_cache, atomic_json, resource

NUM_GROUPS=300
STEPS=100
SEED=20261219
PROTEIN_STANDARD=set('ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL UNK'.split())


def choose():
    """Stratify the 300-group sample across measured full-bank pair-count workload."""
    validate_snapshot()
    entries=sorted([x for x in json.loads((BANK/'plan_index.json').read_text())['inputs'] if x['split']=='train'],
                   key=lambda x:x['input_id'])
    meta=pd.read_csv(BASE/'interface_index.csv',keep_default_na=False)
    by_input=meta.groupby('input_id',sort=False)
    records=[]
    for e in entries:
        ident=e['input_id'];p=BASE/'shards'/f'{ident}.npz'
        assert output_valid(p,e)
        m=by_input.get_group(ident).reset_index(drop=True)
        with np.load(p,allow_pickle=False) as z:
            assert z['interfaces'].tolist()==m[['instance','ref_chain1','ref_chain2']].values.tolist()
            counts=z['geometry'][:,:,8].astype(np.int64) # strict 10 A all-heavy unique residue pairs
            for i,r in m.iterrows():
                records.append(dict(entry=e,index=int(i),input_id=ident,instance=r.instance,
                                    ref_chain1=r.ref_chain1,ref_chain2=r.ref_chain2,group=r.merged_group,
                                    tokens=int(e['tokens']),pair_count=int(counts[i].sum()),
                                    empty_poses=int((counts[i]==0).sum())))
    assert len(records)==6784 and len(entries)==2135
    records.sort(key=lambda x:(x['pair_count'],x['input_id'],x['index']))
    rng=np.random.default_rng(SEED);selected=[];seen=set()
    # One sample per equally sized workload stratum, unique model inputs wherever possible.
    for n,ids in enumerate(np.array_split(np.arange(len(records)),NUM_GROUPS)):
        choices=[int(j) for j in ids if records[j]['input_id'] not in seen]
        if not choices:choices=[int(j) for j in ids]
        # Include the largest measured workload to verify memory at that extreme.
        j=choices[-1] if n==NUM_GROUPS-1 else int(rng.choice(choices))
        e=dict(records[j]);e['slot']=n;selected.append(e);seen.add(e['input_id'])
    assert len(selected)==NUM_GROUPS and len({(e['input_id'],e['index']) for e in selected})==NUM_GROUPS
    # Consecutive workload triples balance rank work, and randomize their order.
    triples=[selected[i:i+3] for i in range(0,len(selected),3)]
    order=rng.permutation(len(triples))
    schedule=[]
    for i in order:
        group=triples[int(i)]
        r=rng.permutation(3)
        schedule.append([group[int(x)]['slot'] for x in r])
    assert len(schedule)==STEPS and sorted(sum(schedule,[]))==list(range(NUM_GROUPS))
    full_counts=np.array([e['pair_count'] for e in records]);sample_counts=np.array([e['pair_count'] for e in selected])
    full_tokens=np.array([e['tokens'] for e in records]);sample_tokens=np.array([e['tokens'] for e in selected])
    info=dict(snapshot_sha256=TRAIN_HASH,seed=SEED,groups=selected,schedule=schedule,
              full_interfaces=len(records),full_inputs=len(entries),full_pose_interface_examples=len(records)*450,
              full_unique_poses=len(entries)*450,full_pair_count=int(full_counts.sum()),
              full_empty_poses=sum(x['empty_poses'] for x in records),selected_pairs=int(sample_counts.sum()),
              selected_empty_poses=sum(x['empty_poses'] for x in selected),
              selected_families=len({e['group'] for e in selected}),selected_inputs=len(seen),selected_unique_poses=450*len(seen),
              full_pair_quantiles=np.quantile(full_counts,[0,.25,.5,.75,.95,1]).tolist(),
              selected_pair_quantiles=np.quantile(sample_counts,[0,.25,.5,.75,.95,1]).tolist(),
              full_token_quantiles=np.quantile(full_tokens,[0,.25,.5,.75,.95,1]).tolist(),
              selected_token_quantiles=np.quantile(sample_tokens,[0,.25,.5,.75,.95,1]).tolist())
    atomic_json(OUT/'manifest.json',info)
    print(json.dumps({k:v for k,v in info.items() if k not in ('groups','schedule')},indent=2),flush=True)
    return info


def parse_pose(raw,requested):
    """Native distogram representative atoms and precise all-heavy geometry."""
    block=gemmi.cif.read_string(raw).sole_block()
    def col(n):return list(block.find_values('_atom_site.'+n))
    chains=np.asarray(col('auth_asym_id'));n=len(chains)
    residue=np.asarray(col('auth_seq_id'),dtype=np.int32)
    label_res=np.asarray(col('label_seq_id'),dtype=np.int32)
    names=np.asarray(col('label_atom_id'));resname=np.asarray(col('label_comp_id'))
    elements=np.asarray(col('type_symbol'));xyz=np.column_stack([np.asarray(col('Cartn_'+axis),dtype=np.float64) for axis in 'xyz'])
    assert n and len(residue)==len(label_res)==len(names)==len(resname)==len(elements)==len(xyz)==n
    assert np.array_equal(residue,label_res) and np.isfinite(xyz).all()
    for field,allowed in [('group_PDB',{'ATOM'}),('pdbx_PDB_model_num',{'1'}),
                          ('label_alt_id',{'.','?'}),('pdbx_PDB_ins_code',{'.','?'})]:
        values=col(field);assert len(values)==n and set(values)<=allowed,field
    assert not any(x in ('','.','?') for x in elements)
    heavy=~np.isin(np.char.upper(elements),['H','D','T'])
    out={};fallback=0
    for chain in requested:
        take=(chains==chain)&heavy
        assert take.any()
        c=xyz[take];r=residue[take];atoms=names[take];residue_names=resname[take]
        unique,first,ri=np.unique(r,return_index=True,return_inverse=True)
        assert set(residue_names)<=PROTEIN_STANDARD,(chain,set(residue_names)-PROTEIN_STANDARD)
        # Standard protein tokens: CB except glycine CA, exactly the native Protenix rule.
        wanted=np.where(residue_names=='GLY','CA','CB')
        selected=np.flatnonzero(atoms==wanted)
        chosen=first.copy()
        assert len(np.unique(ri[selected]))==len(selected)
        chosen[ri[selected]]=selected
        fallback+=len(unique)-len(selected)
        reps=c[chosen].astype(np.float32)
        out[chain]=(c,ri,reps,cKDTree(c))
    return out,fallback


def pair_deltas(a,b):
    _,ra,rep_a,tree_a=a;_,rb,rep_b,tree_b=b
    contacts=tree_a.sparse_distance_matrix(tree_b,10.,output_type='ndarray')
    use=contacts['v']<10.
    stride=len(rep_b)
    ids=np.unique(ra[contacts['i'][use]].astype(np.int64)*stride+rb[contacts['j'][use]])
    ia=ids//stride;ib=ids%stride
    return rep_a[ia]-rep_b[ib]


def stage_one(e):
    t0=time.monotonic();ident=e['input_id'];slot=e['slot'];entry=e['entry'];idx=e['index']
    out=OUT/'groups'/f'{slot:03d}.npz'
    if out.exists():
        with np.load(out,allow_pickle=False) as z:
            assert str(z['source_hash'])==entry['source_hash'] and int(z['interface_index'])==idx and len(z['delta'])==e['pair_count']
        return dict(slot=slot,status='reused',seconds=0)
    plan=load_plan(entry);iface=plan['interfaces'][idx]
    assert iface['key']==[e['instance'],e['ref_chain1'],e['ref_chain2']]
    chains=iface['model_pairs'];iptm=np.asarray(iface['shipped_iptm'],dtype=np.float32);dockq=np.asarray(iface['native_dockq'],dtype=np.float32)
    with np.load(BASE/'shards'/f'{ident}.npz',allow_pickle=False) as z:
        assert str(z['source_hash'])==entry['source_hash'] and z['model_chain_pairs'][idx].tolist()==chains
        assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
        assert np.array_equal(z['shipped_iptm'][idx].astype(np.float32),iptm)
        assert np.array_equal(z['native_dockq'][idx].astype(np.float32),dockq)
        counts=z['geometry'][idx,:,8].astype(np.int64);checksums=json.loads(str(z['archive_sha256_json']))
    assert counts.sum()==e['pair_count'] and (counts==0).sum()==e['empty_poses']
    offsets=np.concatenate([np.zeros(1,dtype=np.int64),np.cumsum(counts)])
    delta=np.empty((offsets[-1],3),dtype=np.float32)
    archives=defaultdict(dict)
    for j,pose in enumerate(plan['poses']):
        archives[pose['archive']][pose['member']]=j
    assert len(archives)==15 and set(archives)==set(checksums)
    seen_all=set();fallback=0
    for archive,members in archives.items():
        path=F/archive
        assert sha(path)==checksums[archive],archive
        seen=set();proc=subprocess.Popen(['zstd','-qdc','--',str(path)],stdout=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as stream:
                for member in stream:
                    if member.name not in members:continue
                    assert member.isfile() and member.name not in seen
                    seen.add(member.name);j=members[member.name]
                    assert j not in seen_all;seen_all.add(j)
                    a,b=chains[j];assert a!=b
                    coords,fb=parse_pose(stream.extractfile(member).read(),{a,b})
                    d=pair_deltas(coords[a],coords[b])
                    assert len(d)==counts[j],(ident,j,len(d),counts[j],a,b)
                    delta[offsets[j]:offsets[j+1]]=d
                    fallback+=fb
            assert proc.wait(timeout=30)==0 and seen==set(members)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close();release_cache(path)
    assert len(seen_all)==450 and np.isfinite(delta).all()
    tmp=out.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez(f,source_hash=entry['source_hash'],interface_index=idx,input_id=ident,
                 interface=np.asarray(iface['key']),model_pairs=np.asarray(chains),seed_ids=SEEDS,sample_ids=SAMPLES,
                 delta=delta,counts=counts,iptm=iptm,dockq=dockq,representative_fallbacks=fallback)
        f.flush();os.fsync(f.fileno())
    tmp.replace(out);release_cache(out)
    return dict(slot=slot,input_id=ident,status='complete',seconds=time.monotonic()-t0,
                pairs=len(delta),empty_poses=int((counts==0).sum()),representative_fallbacks=fallback)


def run(workers):
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'groups').mkdir(exist_ok=True)
    start=time.monotonic();info=json.loads((OUT/'manifest.json').read_text()) if (OUT/'manifest.json').exists() else choose()
    pending=list(info['groups']);active={};complete=0;failed=[];prev=None
    pool=ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            prev,ram,host,(cores,job,host_cores)=resource(prev)
            if ram>=190e9 or host<200e9 or cores>100:raise RuntimeError(f'Resource guard ram={ram} host={host} cpu={cores}')
            limit=min(workers,64) if os.cpu_count()-host_cores>=50 and ram<160e9 else min(workers,24)
            while pending and len(active)<limit and ram<170e9 and cores<95:
                e=pending.pop(0);active[pool.submit(stage_one,e)]=e
            if not active:time.sleep(2);continue
            done,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in done:
                e=active.pop(future)
                try:r=future.result();complete+=1
                except Exception as exc:r=dict(slot=e['slot'],input_id=e['input_id'],status='failed',error=repr(exc));failed.append(r);print(r,flush=True)
                with (OUT/'stage_results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            status=dict(completed=complete,total=NUM_GROUPS,failed=len(failed),active=len(active),seconds=time.monotonic()-start,
                        account_ram_gb=ram/1e9,account_cores=cores,host_available_gb=host/1e9,host_free_cores=os.cpu_count()-host_cores)
            atomic_json(OUT/'stage_progress.json',status)
            with (OUT/'stage_resources.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
            if done and (complete//10!=(complete-len(done))//10 or not pending):print(json.dumps(status),flush=True)
            if failed:raise RuntimeError('Staging failure; stop before GPU handoff')
    except BaseException:
        for p in list(pool._processes.values()):p.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    holders=[]
    for e in info['groups']:
        with np.load(OUT/'groups'/f'{e["slot"]:03d}.npz',allow_pickle=False) as z:
            assert z['counts'].sum()==e['pair_count'] and len(z['counts'])==450
            holders.append(int(z['representative_fallbacks']))
    atomic_json(OUT/'stage_summary.json',dict(completed=complete,failures=failed,seconds=time.monotonic()-start,
                                              manifest_sha256=sha(OUT/'manifest.json'),representative_fallbacks=sum(holders)))
    assert complete==NUM_GROUPS


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=56);a=p.parse_args();run(a.workers)
