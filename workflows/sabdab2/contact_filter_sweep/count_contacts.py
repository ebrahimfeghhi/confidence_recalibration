"""CPU-only, resumable unique heavy-atom cross-residue contact counts."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

import gemmi
import numpy as np
from scipy.spatial import cKDTree

TRAIN_HASH = '8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4'


def atomic_json(path, data):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data, indent=2)+'\n')
    temp.replace(path)


def load_plan(plan_root, entry):
    with gzip.open(plan_root/'plans'/f'{entry["input_id"]}.json.gz','rt') as f:
        plan = json.load(f)
    digest = plan.pop('source_hash')
    assert digest == entry['source_hash'] == hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    plan['source_hash'] = digest
    assert plan['split']=='train' and len(plan['poses'])==450
    assert [(p['seed'],p['sample']) for p in plan['poses']]==[(s,p) for s in range(500000,500015) for p in range(30)]
    return plan


def parse_pose(raw, requested):
    block = gemmi.cif.read_string(raw).sole_block()
    def column(name):
        return list(block.find_values('_atom_site.'+name))
    chains = np.asarray(column('auth_asym_id'))
    n = len(chains)
    residue = np.asarray(column('auth_seq_id'),dtype=np.int32)
    elements = np.asarray(column('type_symbol'))
    xyz = np.column_stack([np.asarray(column('Cartn_'+axis),dtype=np.float64) for axis in 'xyz'])
    if n==0 or not (len(residue)==len(elements)==len(xyz)==n) or not np.isfinite(xyz).all():
        raise ValueError('Missing/inconsistent/nonfinite atom coordinates')
    for field, allowed in [('group_PDB',{'ATOM'}),('pdbx_PDB_model_num',{'1'}),('label_alt_id',{'.','?'}),('pdbx_PDB_ins_code',{'.','?'})]:
        values=column(field)
        if len(values)!=n or not set(values)<=allowed:raise ValueError(f'Unexpected or missing {field}')
    if any(x in ('','.','?') for x in elements):raise ValueError('Missing element identity')
    heavy=~np.isin(elements,['H','D','T','h','d','t'])
    out={}
    for chain in requested:
        select=(chains==chain)&heavy
        if not select.any():raise ValueError(f'Mapped chain {chain} has no heavy atoms')
        coord=xyz[select]
        _, residue_indices=np.unique(residue[select],return_inverse=True)
        out[chain]=(coord,residue_indices,cKDTree(coord))
    return out


def unique_contacts(a,b):
    """Same strict distance boundary as issue #25: distance < 8 Å."""
    xyz_a,res_a,tree_a=a
    xyz_b,res_b,tree_b=b
    contacts=tree_a.sparse_distance_matrix(tree_b,8.0,output_type='ndarray')
    eligible=contacts['v']<8.0
    if not eligible.any():return 0
    stride=int(res_b.max())+1
    pairs=res_a[contacts['i'][eligible]].astype(np.int64)*stride+res_b[contacts['j'][eligible]]
    return int(np.unique(pairs).size)


def release_cache(path):
    try:
        with path.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def output_valid(path,entry):
    if not path.exists():return False
    with np.load(path,allow_pickle=False) as data:
        return str(data['source_hash'])==entry['source_hash'] and data['counts'].shape==(entry['interfaces'],450) and (data['counts']>=0).all()


def count_input(fold,plan_root,out,entry):
    started=time.monotonic();plan=load_plan(plan_root,entry);ident=plan['input_id']
    out_path=out/'counts'/f'{ident}.npz'
    if output_valid(out_path,entry):return {'input_id':ident,'status':'reused','seconds':0}
    groups=defaultdict(dict)
    for j,pose in enumerate(plan['poses']):
        member=pose['member'];archive=pose['archive']
        if member in groups[archive]:raise ValueError('Duplicate archive member in plan')
        groups[archive][member]=j
    interfaces=plan['interfaces'];pairs=[tuple(tuple(sorted(pair)) for pair in item['model_pairs']) for item in interfaces]
    assert all(len(x)==450 and all(len(set(pair))==2 for pair in x) for x in pairs)
    counts=np.full((len(interfaces),450),-1,dtype=np.int32)
    for archive,members in groups.items():
        path=fold/archive
        seen=set()
        proc=subprocess.Popen(['zstd','-dc',str(path)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
                for member in tar:
                    if member.name not in members:continue
                    if not member.isfile() or member.name in seen:raise ValueError('Duplicate or invalid pose member')
                    seen.add(member.name);j=members[member.name]
                    raw=tar.extractfile(member).read()
                    pose_pairs={pairs[i][j] for i in range(len(interfaces))}
                    chain_coords=parse_pose(raw,{c for pair in pose_pairs for c in pair})
                    cache={pair:unique_contacts(chain_coords[pair[0]],chain_coords[pair[1]]) for pair in pose_pairs}
                    for i in range(len(interfaces)):counts[i,j]=cache[pairs[i][j]]
            error=proc.stderr.read();ret=proc.wait(timeout=30)
            if ret:raise ValueError(f'Archive decompression failed: {error.decode()[:300]}')
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            proc.stdout.close();proc.stderr.close()
            release_cache(path)
        if seen!=set(members):raise ValueError(f'Missing pose members in {archive}: {set(members)-seen}')
    if (counts<0).any():raise ValueError('Incomplete contact count grid')
    temp=out_path.with_suffix('.part')
    with temp.open('wb') as f:
        np.savez_compressed(f,source_hash=plan['source_hash'],input_id=ident,counts=counts,interfaces=np.array([r['key'] for r in interfaces]),seed_ids=np.array([p['seed'] for p in plan['poses']]),sample_ids=np.array([p['sample'] for p in plan['poses']]))
        f.flush();os.fsync(f.fileno())
    temp.replace(out_path);release_cache(out_path)
    return {'input_id':ident,'status':'complete','seconds':time.monotonic()-started,'poses':450,'interfaces':len(interfaces)}


def validate_snapshot(plan_root, original):
    digest=hashlib.sha256();rows=0
    with gzip.open(plan_root/'scores_snapshot.csv.gz','rb') as f:
        digest.update(f.readline())
        for line in f:
            if line.startswith(b'train,'):digest.update(line);rows+=1
    with gzip.open(original,'rb') as f:old=hashlib.file_digest(f,'sha256').hexdigest()
    if rows!=3365100 or digest.hexdigest()!=old or old!=TRAIN_HASH:raise ValueError('Training snapshot differs from issue #26')


def resource(previous,fold):
    cgroup=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    now=time.monotonic();cpu=int((cgroup/'cpu.stat').read_text().splitlines()[0].split()[1]);ram=int((cgroup/'memory.current').read_text())
    if previous is None:previous=(now,cpu,0.)
    elif now-previous[0]>=2:previous=(now,cpu,(cpu-previous[1])/1e6/(now-previous[0]))
    cores=previous[2];host=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    if ram>=170e9 or host<200e9 or cores>64:raise RuntimeError(f'Account safety guard: RAM {ram/1e9:.1f} GB, host {host/1e9:.1f} GB, cores {cores:.1f}')
    return previous,ram,host,cores


def run(fold,plan_root,out,original,workers):
    out.mkdir(parents=True,exist_ok=True);(out/'counts').mkdir(exist_ok=True)
    validate_snapshot(plan_root,original)
    index=json.loads((plan_root/'plan_index.json').read_text());entries=sorted([x for x in index['inputs'] if x['split']=='train'],key=lambda x:(-x['tokens'],x['input_id']))
    assert len(entries)==2135 and sum(e['interfaces'] for e in entries)==6784
    pending=[e for e in entries if not output_valid(out/'counts'/f'{e["input_id"]}.npz',e)];complete=len(entries)-len(pending);failed=[];start=time.monotonic();previous=None;active={};limit=min(workers,24)
    print(f'Contact sweep: {complete} verified shards; {len(pending)} remaining',flush=True)
    pool=ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            previous,ram,host,cores=resource(previous,fold)
            if ram<145e9 and cores<48:limit=workers
            elif ram>=150e9 or cores>=55:limit=max(4,limit-4)
            while pending and len(active)<limit and ram<155e9 and cores<58:
                entry=pending.pop(0);active[pool.submit(count_input,fold,plan_root,out,entry)]=entry
            if not active:
                time.sleep(3);continue
            done,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
            for future in done:
                e=active.pop(future)
                try:r=future.result();complete+=1
                except Exception as exc:r={'input_id':e['input_id'],'status':'failed','error':str(exc)};failed.append(r);print(r,flush=True)
                with (out/'results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            if done or not (pending or active):
                status={'completed':complete,'total':len(entries),'failed':len(failed),'active':len(active),'workers':limit,'elapsed_seconds':time.monotonic()-start,'ram_gb':ram/1e9,'host_available_gb':host/1e9,'account_cores':cores}
                atomic_json(out/'progress.json',status)
                if done and (complete//25!=(complete-len(done))//25 or not pending):print(json.dumps(status),flush=True)
    except BaseException:
        for proc in list(pool._processes.values()):proc.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    atomic_json(out/'count_summary.json',{'completed':complete,'total':len(entries),'failures':failed,'seconds':time.monotonic()-start,'source_sha256':TRAIN_HASH})
    if failed:raise RuntimeError(f'{len(failed)} inputs failed; inspect and resume before ranking')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=Path);p.add_argument('plan_root',type=Path);p.add_argument('out',type=Path);p.add_argument('original',type=Path);p.add_argument('--workers',type=int,default=32);a=p.parse_args();assert 1<=a.workers<=32;run(a.fold,a.plan_root,a.out,a.original,a.workers)
