"""Fixed-trunk sampling noise from 30 short-diffusion poses.

The exact reference-free pairwise measure from issue 46 is used once per seed.
A thousand disjoint groups-of-five comparisons reuse the resulting pair matrix.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import hashlib,json,sys,time,tempfile,traceback,os
from pathlib import Path
import numpy as np
import gemmi

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
PREVIOUS=F/'training_ready/issue46-reference-free'
sys.path.insert(0,str(PREVIOUS))
from reference_free_agreement import model_groups,score_poses,initialize,safety,digest,drop_cache,atomic,SHORT
D=F/'training_ready/issue46-sampling-noise';OUT=D/'scores';SCRATCH=Path('/dev/shm')/f'issue46-noise-{os.getuid()}'
REPEATS=1000;N=30;SIZE=5;USE_CIF=False


def initialize_mode(use_cif):
    global USE_CIF
    initialize();USE_CIF=use_cif


def load_short(row):
    key=f"{row['input_id']}-s{row['seed']}";source=SHORT/'coordinates'/key;receipt=json.loads((source/'complete.json').read_text());p=source/'coordinates.npz'
    assert receipt['seed']==row['seed'] and receipt['input_id']==row['input_id'] and receipt['steps']==20 and receipt['source_archive_sha256']==row['pose_sha256'] and digest(p)==receipt['coordinates_sha256']
    with np.load(p,allow_pickle=False) as z:
        coords=z['coordinates'];template=z['template_cif'].tobytes();seeds=z['diffusion_seeds']
    drop_cache(p);assert coords.shape[0]==N and np.array_equal(seeds,[row['seed']+(i<<32) for i in range(N)])
    return coords,template


def export_short(coords,template,folder):
    doc=gemmi.cif.read_string(template.decode())
    atoms=doc.sole_block().find('_atom_site.',['Cartn_x','Cartn_y','Cartn_z']);assert len(atoms)==coords.shape[1]
    for i,pose in enumerate(coords):
        for atom,xyz in zip(atoms,pose,strict=True):
            for j,value in enumerate(xyz):atom[j]=f'{value:.3f}'
        doc.write_file(str(folder/f'short_sample{i}.cif'))
    return [folder/f'short_sample{i}.cif' for i in range(N)]


def draws(matrix,key):
    # Random independent permutations of 30 indices, split first ten into two disjoint sets.
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f'46:noise:{key}'.encode()).digest()[:8],'little'))
    chosen=np.argsort(rng.random((REPEATS,N)),axis=1)[:,:2*SIZE]
    assert np.all(np.sort(chosen,axis=1)[:,1:]!=np.sort(chosen,axis=1)[:,:-1])
    tri=np.triu_indices(SIZE,1)
    a,b=chosen[:,:SIZE],chosen[:,SIZE:]
    av=matrix[a[:,tri[0]],a[:,tri[1]]].mean(1);bv=matrix[b[:,tri[0]],b[:,tri[1]]].mean(1)
    return av,bv,chosen


def score_input(job):
    ident=job['input_id'];target=OUT/f'{ident}.npz';receipt=OUT/f'{ident}.json';start=time.monotonic()
    if receipt.exists():assert target.exists() and digest(target)==json.loads(receipt.read_text())['sha256'];return ident
    previous=json.loads((PREVIOUS/'scores'/f'{ident}.json').read_text());prior={x['seed']:x['new_free'] for x in previous['seeds']}
    matrices=[];values=[];samples=[];full=[];delta=[];policies=[];empty=[];seeds=[]
    for row in job['rows']:
        seed=row['seed'];key=f'{ident}-s{seed}'
        coords,template=load_short(row)
        if USE_CIF:
            with tempfile.TemporaryDirectory(prefix=key+'-',dir=SCRATCH) as td:
                paths=export_short(coords,template,Path(td));result=score_poses(paths,job['ab_groups'],job['ag_groups'])
        else:
            from fast_coordinates import score_array
            result=score_array(coords,template,job['ab_groups'],job['ag_groups'])
        matrix=np.zeros((N,N),dtype=np.float64)
        for r in result['pairs']:
            i,j=r['pose1'],r['pose2'];matrix[i,j]=matrix[j,i]=r['score']
        assert len(result['pairs'])==N*(N-1)//2 and np.isfinite(matrix).all()
        tri5=np.triu_indices(SIZE,1);first5=float(matrix[:SIZE,:SIZE][tri5].mean());error=abs(first5-prior[seed]);assert error<1e-5,(key,first5,prior[seed],error)
        a,b,chosen=draws(matrix,key);tri=np.triu_indices(N,1)
        matrices.append(matrix[tri]);values.append(np.stack((a,b)));samples.append(chosen.astype(np.uint8));full.append(float(matrix[tri].mean()));delta.append(error);policies.append(result['atom_policies']);empty.append(result['empty_poses']);seeds.append(seed)
    tmp=target.with_suffix('.tmp.npz');np.savez_compressed(tmp,input_id=np.str_(ident),split=np.str_(job['split']),seed_ids=np.asarray(seeds),pair_scores=np.asarray(matrices),sampled_agreements=np.asarray(values),subset_indices=np.asarray(samples),full_agreement=np.asarray(full),first5_abs_error=np.asarray(delta),empty_poses=np.asarray(empty));tmp.replace(target)
    atomic(receipt,dict(input_id=ident,split=job['split'],seeds=len(seeds),seconds=time.monotonic()-start,sha256=digest(target),engine='cif' if USE_CIF else 'array',atom_policies=policies,max_first5_abs_error=max(delta)));print('DONE',ident,round(time.monotonic()-start,2),flush=True);return ident


def main(workers,pilot,use_cif):
    D.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True);SCRATCH.mkdir(mode=0o700,exist_ok=True)
    jobs=model_groups()
    if pilot:
        chosen=[min(jobs,key=lambda j:abs(j['tokens']-n)) for n in (250,750,1500)];chosen.append(min((j for j in jobs if any(len(g)==3 for g in j['ab_groups']+j['ag_groups'])),key=lambda j:abs(j['tokens']-650)));jobs=list({j['input_id']:j for j in chosen}.values())
    jobs.sort(key=lambda j:j['tokens']**2 * sum(len(a)*len(b) for a in j['ab_groups'] for b in j['ag_groups']))
    done={j['input_id'] for j in jobs if (OUT/f"{j['input_id']}.json").is_file()};todo=[j for j in jobs if j['input_id'] not in done];pending={};failures={};previous=None;start=time.time()
    with ProcessPoolExecutor(max_workers=workers,initializer=initialize_mode,initargs=(use_cif,)) as pool:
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
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=48);p.add_argument('--pilot',action='store_true');p.add_argument('--cif',action='store_true');a=p.parse_args();main(a.workers,a.pilot,a.cif)
