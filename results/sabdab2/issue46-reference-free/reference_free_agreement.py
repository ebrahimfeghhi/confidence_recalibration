"""Reference-free symmetric antibody–antigen pose agreement using existing DockQ.

Uses only model-input chain roles/sequences and predicted coordinates for agreement.
For the retrospective comparison, native-mapped agreement is loaded separately.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tarfile
import tempfile
import time
import traceback

import gemmi
import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue46-reference-free'
SHORT=F/'training_ready/issue44-short-diffusion'
OLD=F/'training_ready/pose-to-pose-dockq-15seeds'
OUT=D/'scores';SCRATCH=Path('/dev/shm')/f'issue46-ref-free-{os.getuid()}'
SAMPLES=5;SEEDS=range(500000,500005)
sys.path.insert(0,str(Path.home()/'pose-variance-figure-publication/workflows/paper'))


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):h.update(chunk)
    return h.hexdigest()


def drop_cache(p):
    with p.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)


def atomic(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(p)


def initialize():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)


def model_groups():
    """Role and sequence identities from the model-input job, verified consistent across references."""
    inv=json.loads((F/'train_pose15/inventory_train_val.json').read_text());roles=defaultdict(dict)
    with (F/'msa_only_jobs/chain_roles.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            ident=r['input_id']
            if ident not in inv['inputs'] or r['instance'] not in inv['inputs'][ident]['instances']:continue
            role='ab' if r['role'] in ('heavy','light') else 'ag' if r['role']=='antigen' else None
            assert role and roles[ident].setdefault(r['model_chain'],role)==role
    chunks=defaultdict(list)
    for r in json.loads((SHORT/'metadata_audit.json').read_text())['rows']:chunks[r['input_id']].append(r)
    assert len(chunks)==2499 and sum(map(len,chunks.values()))==12495
    jobs=[]
    for ident,rows in sorted(chunks.items()):
        job,=json.loads(Path(inv['inputs'][ident]['job']).read_text());groups=defaultdict(list)
        for entry in job['sequences']:
            p=entry['proteinChain'];chain,=p['id'];assert p['count']==1
            groups[roles[ident][chain],p['sequence']].append(chain)
        assert set(roles[ident])=={c for v in groups.values() for c in v}
        assert len(groups) and sorted(r['seed'] for r in rows)==list(SEEDS)
        jobs.append(dict(input_id=ident,split=rows[0]['split'],tokens=rows[0]['tokens'],rows=sorted(rows,key=lambda r:r['seed']),
                         ab_groups=[sorted(g) for (role,seq),g in sorted(groups.items()) if role=='ab'],
                         ag_groups=[sorted(g) for (role,seq),g in sorted(groups.items()) if role=='ag']))
    return jobs


def permutations(groups):
    return [dict(zip([c for g in groups for c in g], [c for group in order for c in group],strict=True))
            for order in itertools.product(*(list(itertools.permutations(g)) for g in groups))]


def best_pair(i,j,pairs,perms,contacts,dq):
    """A single role/sequence-preserving mapping maximizes the symmetric score.

    Empty reference directions have score zero. A contacting reference pair whose
    mapped model pair has no contacts contributes zero to that direction.
    """
    src=[p for p in pairs if contacts[i,p]];dst=[p for p in pairs if contacts[j,p]]
    best=None
    for mapping in perms:
        inverse={v:k for k,v in mapping.items()}
        def direction(ref,model,contacting,mapping):
            values=[]
            for p in contacting:
                q=(mapping[p[0]],mapping[p[1]])
                values.append(dq[ref,p,model,q] if contacts[model,q] else 0.0)
            return float(np.mean(values)) if values else 0.0
        forward=direction(i,j,src,mapping);reverse=direction(j,i,dst,inverse)
        result=((forward+reverse)/2,forward,reverse,mapping,len(src),len(dst))
        if best is None or result[0]>best[0]:best=result
    return best


def score_poses(paths,ab_groups,ag_groups):
    from dockq_torch import dockq_matrix
    pairs=[(a,b) for ag in ab_groups for bg in ag_groups for a in ag for b in bg]
    perms=permutations(ab_groups+ag_groups);contacts={};dq={}
    # All atom contacts are used as in the existing directional DockQ implementation.
    # If identical copies differ only in terminal OXT, omit it consistently for their entire group.
    policies=[]
    for ag in ab_groups:
        for bg in ag_groups:
            members=[(a,b) for a in ag for b in bg]
            keys=[(i,p) for i in range(len(paths)) for p in members]
            items=[(paths[i],p[0],p[1]) for i,p in keys]
            try:
                measured=dockq_matrix(items,device='cpu',verbose=False,check_layout=True,components=True,distance_chunk=1)
                policy='all_atoms'
            except ValueError as error:
                if 'layout differs' not in str(error) and 'shapes' not in str(error):raise
                measured=dockq_matrix(items,device='cpu',verbose=False,check_layout=True,components=True,distance_chunk=1,skip=('OXT',));policy='omit_terminal_OXT'
            policies.append(policy);matrix=measured['dockq'];no=measured['no_iface']
            assert np.isfinite(matrix).all() and np.all(matrix[no,:]==0)
            for x,(i,p) in enumerate(keys):
                contacts[i,p]=not bool(no[x])
                for y,(j,q) in enumerate(keys):dq[i,p,j,q]=float(matrix[x,y])
    out=[]
    for i,j in itertools.combinations(range(len(paths)),2):
        value,forward,reverse,mapping,n1,n2=best_pair(i,j,pairs,perms,contacts,dq)
        out.append(dict(pose1=i,pose2=j,score=value,forward=forward,reverse=reverse,mapping=mapping,reference_contacts1=n1,reference_contacts2=n2))
    assert all(0<=r['score']<=1.000001 for r in out)
    return dict(mean=float(np.mean([r['score'] for r in out])),pairs=out,atom_policies=policies,empty_poses=sum(not any(contacts[i,p] for p in pairs) for i in range(len(paths))))


def read_original(row,folder):
    archive=Path(row['source_cache'])/'poses.tar.zst';assert digest(archive)==row['pose_sha256']
    wanted={f'pose_sample{i}.cif' for i in range(SAMPLES)};paths=[]
    with sp.Popen(['zstd','-qdc',str(archive)],stdout=sp.PIPE) as process:
        with tarfile.open(fileobj=process.stdout,mode='r|') as tar:
            for member in tar:
                if member.name in wanted:
                    wanted.remove(member.name);path=folder/member.name;path.write_bytes(tar.extractfile(member).read());paths.append(path)
        process.stdout.read();process.stdout.close();assert process.wait()==0
    drop_cache(archive);assert not wanted;return [folder/f'pose_sample{i}.cif' for i in range(SAMPLES)]


def read_short(row,folder):
    key=f"{row['input_id']}-s{row['seed']}";source=SHORT/'coordinates'/key
    receipt=json.loads((source/'complete.json').read_text());path=source/'coordinates.npz'
    assert receipt['seed']==row['seed'] and receipt['input_id']==row['input_id'] and receipt['steps']==20 and receipt['source_archive_sha256']==row['pose_sha256'] and digest(path)==receipt['coordinates_sha256']
    with np.load(path,allow_pickle=False) as z:
        coords=z['coordinates'][:SAMPLES];doc=gemmi.cif.read_string(z['template_cif'].tobytes().decode());seeds=z['diffusion_seeds'][:SAMPLES]
    drop_cache(path);assert np.array_equal(seeds,[row['seed']+(i<<32) for i in range(SAMPLES)])
    atoms=doc.sole_block().find('_atom_site.',['Cartn_x','Cartn_y','Cartn_z']);assert len(atoms)==coords.shape[1]
    for i,pose in enumerate(coords):
        for atom,xyz in zip(atoms,pose,strict=True):
            for j,value in enumerate(xyz):atom[j]=f'{value:.3f}'
        doc.write_file(str(folder/f'short_sample{i}.cif'))
    return [folder/f'short_sample{i}.cif' for i in range(SAMPLES)]


def native_mapped_mean(matrix,interfaces):
    if not len(interfaces):return None
    tri=np.triu_indices(SAMPLES,1);sym=(matrix+matrix.transpose(0,2,1))/2;per=sym[:,tri[0],tri[1]].mean(1);refs=interfaces[:,0]
    return float(np.mean([per[refs==r].mean() for r in np.unique(refs)]))


def score_input(job):
    ident=job['input_id'];target=OUT/(ident+'.json');start=time.monotonic()
    if target.exists():return ident
    source=OLD/job['split']/f'{ident}.npz'
    with np.load(source,allow_pickle=False) as z:
        baseline=z['dockq'];interfaces=z['interfaces'];seeds=z['seed_ids'];samples=z['sample_ids']
    drop_cache(source);results=[]
    for row in job['rows']:
        seed=row['seed'];key=f'{ident}-s{seed}'
        with tempfile.TemporaryDirectory(prefix=f'{key}-',dir=SCRATCH) as temp:
            folder=Path(temp);old_paths=read_original(row,folder);new_paths=read_short(row,folder)
            old=score_poses(old_paths,job['ab_groups'],job['ag_groups']);new=score_poses(new_paths,job['ab_groups'],job['ag_groups'])
            indices=np.flatnonzero((seeds==seed)&(samples<SAMPLES));assert len(indices)==SAMPLES and np.array_equal(samples[indices],np.arange(SAMPLES))
            old_native=native_mapped_mean(baseline[:,indices][:,:,indices],interfaces)
            new_path=SHORT/'cpu_scores'/key/'agreement.npz';receipt=json.loads((new_path.parent/'complete.json').read_text());assert digest(new_path)==receipt['agreement_sha256']
            with np.load(new_path,allow_pickle=False) as z:
                assert np.array_equal(z['interfaces'],interfaces);new_native=native_mapped_mean(z['dockq'][:,:SAMPLES,:SAMPLES],interfaces)
            results.append(dict(input_id=ident,split=job['split'],seed=seed,tokens=job['tokens'],old_free=old['mean'],new_free=new['mean'],old_native=old_native,new_native=new_native,old_details=old,new_details=new))
    atomic(target,dict(input_id=ident,split=job['split'],seeds=results,seconds=time.monotonic()-start));print('DONE',ident,round(time.monotonic()-start,2),flush=True);return ident


def unit_tests():
    # Two identical antigens: swapping copies is a single joint permitted assignment.
    p=[('A','B'),('A','C')];perms=permutations([['A'],['B','C']]);contacts={(0,p[0]):True,(0,p[1]):False,(1,p[0]):False,(1,p[1]):True};dq={(i,a,j,b):1.0 for i in range(2) for j in range(2) for a in p for b in p}
    score,*_,mapping,_,_=best_pair(0,1,p,perms,contacts,dq);assert score==1 and mapping['B']=='C'
    # One empty pose, then both empty: neither can get artificial agreement.
    contacts[1,p[1]]=False;assert best_pair(0,1,p,perms,contacts,dq)[0]==0
    contacts[0,p[0]]=False;assert best_pair(0,1,p,perms,contacts,dq)[0]==0
    # Two contacting reference interfaces, only one survives in model: forward is 1/2, reverse 1.
    contacts={(0,p[0]):True,(0,p[1]):True,(1,p[0]):True,(1,p[1]):False};score,forward,reverse,*_=best_pair(0,1,p,perms,contacts,dq);assert (score,forward,reverse)==(.75,.5,1)


def safety(previous):
    import psutil
    now=time.monotonic();cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice');cpu=int((cg/'cpu.stat').read_text().split()[1]);ram=int((cg/'memory.current').read_text());host=psutil.virtual_memory().available;free=(100-psutil.cpu_percent())/100*psutil.cpu_count()
    cores=(cpu-previous[1])/1e6/(now-previous[0]) if previous else 0;safe=ram<185e9 and host>210e9 and free>55 and cores<60
    return (now,cpu),safe,dict(account_cpu=cores,account_ram_gb=ram/1e9,host_available_gb=host/1e9,host_free_cores=free)


def main(workers,pilot):
    unit_tests();D.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True);SCRATCH.mkdir(mode=0o700,exist_ok=True)
    jobs=model_groups();jmap={j['input_id']:j for j in jobs}
    if pilot:
        # Include ordinary small/medium/large and a three-copy symmetry example.
        chosen=[]
        for size in (250,750,1500):chosen.append(min(jobs,key=lambda j:abs(j['tokens']-size)))
        chosen.append(min((j for j in jobs if any(len(g)==3 for g in j['ab_groups']+j['ag_groups'])),key=lambda j:abs(j['tokens']-650)))
        jobs=list({j['input_id']:j for j in chosen}.values())
    # Longest inputs first so that one large complex cannot dominate the final tail.
    jobs.sort(key=lambda j:j['tokens']**2 * sum(len(a)*len(b) for a in j['ab_groups'] for b in j['ag_groups']))
    done={j['input_id'] for j in jobs if (OUT/(j['input_id']+'.json')).exists()};todo=[j for j in jobs if j['input_id'] not in done]
    pending={};failures={};previous=None;start=time.time()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize) as pool:
        while todo or pending:
            previous,safe,usage=safety(previous)
            if safe:
                while todo and len(pending)<workers:
                    task=todo.pop();pending[pool.submit(score_input,task)]=task['input_id']
            if pending:
                completed,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in completed:
                    key=pending.pop(future)
                    try:future.result();done.add(key)
                    except Exception as e:failures[key]=repr(e);traceback.print_exception(type(e),e,e.__traceback__)
            else:time.sleep(5)
            atomic(D/('pilot_progress.json' if pilot else 'progress.json'),dict(completed_inputs=len(done),target_inputs=len(jobs),active=len(pending),failures=failures,resources=usage,time=time.time(),elapsed=time.time()-start))
    atomic(D/('pilot_finished.json' if pilot else 'finished.json'),dict(completed_inputs=len(done),target_inputs=len(jobs),failures=failures,elapsed=time.time()-start));assert not failures and len(done)==len(jobs)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=24);p.add_argument('--pilot',action='store_true');args=p.parse_args();main(args.workers,args.pilot)
