"""Audit and recover native global iPTM from the original 15-seed SAbDab2 archives.

No model inference. The archive-plan identity and digest precede score extraction.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess as sp
import tarfile
import time
import traceback
from datetime import datetime, timezone

import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
P=F/'train_pose15'; A=F/'training_ready/pose-to-pose-dockq-15seeds'; D=F/'training_ready/issue45-global-iptm'
SOURCE=P/'sabdab2_train_val_master.csv'; OUTPUT=P/'sabdab2_train_val_master_global_iptm.csv'; OUTPUT_PARTIAL=P/'sabdab2_train_val_master_global_iptm_with_partial.csv'
OLDER=F.parent.parent/'training/fold'; SEEDS=range(500000,500015)
EXPECTED=2499*15
AUDIT=None; WORK=None


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda:f.read(4<<20),b''):h.update(data)
    return h.hexdigest()


def drop_cache(p):
    with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)


def atomic(p,value):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)


def archive_master():
    marker=D/'source_master.json'
    if marker.exists():
        info=json.loads(marker.read_text());assert Path(info['archive']).is_file() and digest(Path(info['archive']))==info['sha256'];return info
    name=f'sabdab2_train_val_master.archive-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.csv'
    dest=P/name;tmp=dest.with_suffix('.tmp');h=hashlib.sha256()
    with SOURCE.open('rb') as source,tmp.open('wb') as target:
        before=os.fstat(source.fileno());size=0
        for chunk in iter(lambda:source.read(8<<20),b''):
            h.update(chunk);target.write(chunk);size+=len(chunk)
        target.flush();os.fsync(target.fileno())
        after=os.fstat(source.fileno());assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns) and size==before.st_size
        os.posix_fadvise(source.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    assert digest(tmp)==h.hexdigest();tmp.replace(dest);drop_cache(dest)
    info=dict(source=str(SOURCE),archive=str(dest),sha256=h.hexdigest(),bytes=size,source_inode=before.st_ino,source_mtime_ns=before.st_mtime_ns)
    atomic(marker,info);return info


def tasks():
    inventory=json.loads((P/'inventory_train_val.json').read_text());seen=set();out=[]
    for path in sorted((A/'plans').glob('*.json.gz')):
        with gzip.open(path,'rt') as f:plan=json.load(f)
        source_hash=plan.pop('source_hash');assert hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()==source_hash
        ident,split=plan['input_id'],plan['split'];assert ident in inventory['inputs'] and inventory['split_by_input'][ident]==split and split in ('train','val')
        job,=json.loads(Path(inventory['inputs'][ident]['job']).read_text());chains=sorted(e['proteinChain']['id'][0] for e in job['sequences'])
        with np.load(A/split/f'{ident}.npz',allow_pickle=False) as z:
            assert str(z['source_hash'])==source_hash and len(z['seed_ids'])==450 and len(z['sample_ids'])==450
            hashes=json.loads(str(z['archive_sha256_json'])); assert np.array_equal(z['seed_ids'],np.repeat(list(SEEDS),30));assert np.array_equal(z['sample_ids'],np.tile(np.arange(30),15))
        for i,seed in enumerate(SEEDS):
            group=plan['poses'][i*30:(i+1)*30];assert [(r['seed'],r['sample']) for r in group]==[(seed,j) for j in range(30)]
            relative,={r['archive'] for r in group};members=[r['member'] for r in group];assert len(set(members))==30
            kind='pytorch_import' if members[0].startswith('archived_') else 'cuda_cached' if relative.startswith('train_generation/') else 'cuda_pose_only'
            assert all(x.startswith('archived_') for x in members) if kind=='pytorch_import' else members==[f'pose_sample{j}.cif' for j in range(30)]
            key=f'{ident}-s{seed}';assert key not in seen;seen.add(key)
            out.append(dict(key=key,input_id=ident,split=split,seed=seed,backend=kind,archive=relative,archive_sha256=hashes[relative],members=members,chains=chains,tokens=plan['tokens']))
    assert len(out)==EXPECTED and len(seen)==EXPECTED
    assert Counter(x['split'] for x in out)=={'train':2135*15,'val':364*15}
    return out,inventory


def initialize(audit,work):
    global AUDIT,WORK
    AUDIT=audit;WORK=work


def validate_scalar(data,chains,backend):
    value=data['iptm'];assert isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and 0<=value<=1
    if backend=='cuda':
        assert sorted(data['chain_pair_iptm_chain_ids'])==chains and sorted(set(data['chain_ids']))==chains
    else:
        assert len(data['chain_iptm'])==len(chains) and len(data['chain_pair_iptm'])==len(chains)
    return value


def match_cif(old_bytes,new_bytes,chains):
    import gemmi
    tags=['label_asym_id','label_seq_id','label_comp_id','label_atom_id','Cartn_x','Cartn_y','Cartn_z']
    def atoms(raw):
        block=gemmi.cif.read_string(raw.decode()).sole_block();rows=[tuple(row) for row in block.find('_atom_site.',tags)]
        identities=[tuple(gemmi.cif.as_string(x) for x in row[:4]) for row in rows]
        xyz=np.array([r[4:] for r in rows],dtype=np.float64)
        return identities,xyz
    a,xyz=atoms(old_bytes);b,new=atoms(new_bytes);assert len(a)==len(b) and np.array_equal(xyz,new)
    mapping={}
    for left,right in zip(a,b,strict=True):
        assert left[1:]==right[1:] and mapping.setdefault(left[0],right[0])==right[0]
    assert len(set(mapping.values()))==len(mapping) and sorted(mapping.values())==chains


def old_unit(task,code):
    matching=AUDIT.get(task['input_id'],{}).get(code,[])
    candidates={Path(v).parent.parent for v in matching if Path(v).parent.parent.name.startswith(f"{task['seed']}-")}
    valid=[u for u in candidates if (u/'run.json').is_file()]
    if len(valid)!=1:return None
    unit=valid[0];info=json.loads((unit/'run.json').read_text())
    assert info['pdb']==code and int(info['seed'])==task['seed'] and info['kind']=='free' and int(info['n_sample'])==5 and int(info['n_cycle'])==10
    return unit


def extract(task):
    path=F/task['archive']; members=task['members']; chains=task['chains']; kind=task['backend']; results=[]
    try:
        assert path.is_file() and digest(path)==task['archive_sha256'],f'archive missing or digest mismatch: {path}'
        expected=set(members); found=set(); summaries={};cifs={}
        retain_cif=kind=='pytorch_import' or task['key'] in WORK
        with sp.Popen(['zstd','-qdc',str(path)],stdout=sp.PIPE) as process:
            with tarfile.open(fileobj=process.stdout,mode='r|') as tar:
                for item in tar:
                    assert item.isfile() and item.name not in found
                    found.add(item.name)
                    if item.name in expected and retain_cif:cifs[item.name]=tar.extractfile(item).read()
                    elif item.name.endswith('summary_confidences.json'):
                        summaries[item.name]=tar.extractfile(item).read()
            process.stdout.read();process.stdout.close();assert process.wait()==0
        assert expected<=found and {m for m in found if m.endswith('.cif')}==expected
        if kind=='cuda_cached':
            receipt=json.loads((path.parent/'verified.json').read_text());index=json.loads((path.parent/'trunk.json').read_text())
            assert receipt['input_id']==task['input_id'] and receipt['seed']==task['seed'] and receipt['poses']==30 and receipt['passes']==10 and receipt['pose_archive_sha256']==task['archive_sha256']
            assert index['seed']==task['seed'] and sorted(index['chain_ids'])==chains
            assert [(v['sample_id'],Path(v['pose_cif']).name,Path(v['summary_confidences']).name) for v in index['poses']]==[(i,members[i],f'pose_sample{i}_summary_confidences.json') for i in range(30)]
        code=members[0].split('_')[1] if kind=='pytorch_import' else None
        unit=old_unit(task,code) if code else None
        for i,member in enumerate(members):
            score=None;provenance='';conf_hash='';reason='';option='';errors=[]
            if kind=='pytorch_import':
                old_id=int(re.fullmatch(r'archived_[^_]+_sample_(\d+)\.cif',member)[1]);assert member.split('_')[1]==code
                if old_id<5 and unit:
                    try:
                        cif=unit/'predictions'/f'{code}_sample_{old_id}.cif';conf=unit/'predictions'/f'{code}_summary_confidence_sample_{old_id}.json'
                        match_cif(cif.read_bytes(),cifs[member],chains);raw=conf.read_bytes();score=validate_scalar(json.loads(raw),chains,'pytorch');provenance=str(conf);conf_hash=hashlib.sha256(raw).hexdigest()
                    except (OSError,ValueError,KeyError,AssertionError) as e:errors.append(f'original PyTorch summary verification failed: {e!r}')
                if score is None:
                    reason='pytorch_extra_pose_no_saved_global_iptm' if old_id>=5 else 'pytorch_original_summary_unavailable_or_unverified'
                    option='recover original full-complex confidence or exact original PyTorch trunk and replay confidence on saved coordinates'
            else:
                name=f'pose_sample{i}_summary_confidences.json'
                if name in summaries:
                    try:
                        raw=summaries[name];score=validate_scalar(json.loads(raw),chains,'cuda');provenance=f'{path}::{name}';conf_hash=hashlib.sha256(raw).hexdigest()
                    except (ValueError,KeyError,AssertionError) as e:errors.append(f'archived summary verification failed: {e!r}')
                # Residual work files are accepted only when the matching archived coordinate bytes agree.
                if score is None and task['key'] in WORK:
                    conflicting=False
                    for folder in WORK[task['key']]:
                        try:
                            cif=folder/member;conf=folder/name;assert cif.read_bytes()==cifs[member];raw=conf.read_bytes();value=validate_scalar(json.loads(raw),chains,'cuda')
                            if score is not None and score!=value:
                                conflicting=True;errors.append('multiple verified-coordinate residual summaries disagree')
                            score=value;provenance=str(conf);conf_hash=hashlib.sha256(raw).hexdigest()
                        except (OSError,ValueError,KeyError,AssertionError) as e:errors.append(f'residual work candidate unverified: {folder}: {e!r}')
                    if conflicting:score=None;provenance='';conf_hash=''
                if score is None:
                    reason='cuda_cached_summary_missing_or_invalid' if kind=='cuda_cached' else 'cuda_pose_only_archive_no_saved_global_iptm'
                    option='exact cached confidence replay on saved coordinates' if kind=='cuda_cached' else 'locate exact original confidence/trunk; otherwise approved trunk replay with explicitly measured fidelity'
            results.append(dict(sample_id=i,member=member,global_iptm=score,source=provenance,summary_sha256=conf_hash,reason=reason,remaining_options=option,validation_errors=' | '.join(errors)))
        drop_cache(path)
    except Exception as e:
        results=[dict(sample_id=i,member=member,global_iptm=None,source='',summary_sha256='',reason='archive_verification_failed',remaining_options='locate and verify original archive or alternate copy',validation_errors=traceback.format_exc()) for i,member in enumerate(members)]
    return task['key'],results


def work_candidates():
    out=defaultdict(list)
    for base in (P/'work',P/'spool'):
        for path in base.iterdir():
            if not path.is_dir():continue
            match=re.match(r'(msa_[a-f0-9]+-s\d+)(?:-|$)',path.name)
            if match and (path/'pose_sample0_summary_confidences.json').exists():out[match[1]].append(path)
    return out


def main(workers,repair=False):
    D.mkdir(exist_ok=True);info=archive_master();jobs,inventory=tasks();atomic(D/'inventory_summary.json',dict(bundles=len(jobs),unique_poses=len(jobs)*30,backend_counts={f'{k[0]}:{k[1]}':v for k,v in Counter((r['split'],r['backend']) for r in jobs).items()},source_master=info))
    audit=json.loads((P/'archive_input_audit.json').read_text())['matches'];work=work_candidates()
    database=D/'recovery.sqlite';db=sqlite3.connect(database);db.execute('CREATE TABLE IF NOT EXISTS recovered(key TEXT PRIMARY KEY, payload TEXT NOT NULL)');done={r[0] for r in db.execute('SELECT key FROM recovered')};todo=[j for j in jobs if j['key'] not in done]
    if repair:
        bad={key for key,payload in db.execute('SELECT key,payload FROM recovered') if any(r['reason']=='archive_verification_failed' for r in json.loads(payload))}
        retry=bad | set(work);todo=[j for j in jobs if j['key'] in retry];done-=retry;print('Retrying',len(todo),'bundles',flush=True)
    # Start original full-summary bundles first; imported PyTorch and pose-only follow.
    todo.sort(key=lambda j:({'cuda_cached':0,'pytorch_import':1,'cuda_pose_only':2}[j['backend']],j['key']))
    start=time.time();n=len(done);recovered=0
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(audit,work)) as pool:
        for key,out in pool.map(extract,todo,chunksize=4):
            db.execute('INSERT OR REPLACE INTO recovered VALUES (?,?)',(key,json.dumps(out,separators=(',',':'))));n+=1;recovered+=sum(r['global_iptm'] is not None for r in out)
            if n%100==0:
                db.commit();atomic(D/'progress.json',dict(completed_bundles=n,target_bundles=len(jobs),recovered_since_launch=recovered,time=time.time(),elapsed=time.time()-start));print(n,recovered,flush=True)
    db.commit();db.close();atomic(D/'extraction_finished.json',dict(completed_bundles=n,target_bundles=len(jobs),time=time.time()));assert n==len(jobs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);p.add_argument('--repair',action='store_true');args=p.parse_args();main(args.workers,args.repair)
