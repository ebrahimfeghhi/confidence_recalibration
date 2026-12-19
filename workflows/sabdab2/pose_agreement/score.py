"""Resumable CPU directional pose-to-pose DockQ with bounded worker concurrency."""
import argparse,gzip,hashlib,json,os,sys,tempfile,time,subprocess as sp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
from prepare import atomic_json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'paper'))


def initialize():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)


def release_file_cache(path):
    """Advise Linux that this work unit is finished reading a file."""
    if hasattr(os, 'posix_fadvise'):
        try:
            with path.open('rb') as handle:
                os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass  # An advisory optimization; resource guards remain authoritative.


def plan_load(output,ident):
    with gzip.open(output/'plans'/f'{ident}.json.gz','rt') as f:return json.load(f)


def score_input(fold,output,entry):
    from dockq_torch import dockq_matrix
    ident=entry['input_id'];doc=plan_load(output,ident);assert doc['source_hash']==entry['source_hash'];n=len(doc['poses'])
    path=output/doc['split']/f'{ident}.npz';start=time.monotonic()
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if str(z['source_hash'])==doc['source_hash'] and z['dockq'].shape==(entry['interfaces'],n,n):return {'input_id':ident,'split':doc['split'],'status':'reused','seconds':0,'interfaces':entry['interfaces'],'poses':n}
    archives=defaultdict(list)
    for i,pose in enumerate(doc['poses']):archives[pose['archive']].append((i,pose))
    coords=[None]*n;archive_hashes={}
    count=len(doc['interfaces']);matrices=np.empty((count,n,n),np.float32);no_contact=np.empty((count,n),bool);policy=[]
    with tempfile.TemporaryDirectory(prefix=f'{ident}-',dir=output/'tmp') as temp:
        temp=Path(temp)
        for j,(key,rows) in enumerate(sorted(archives.items())):
            source=fold/key;assert source.is_file();target=temp/str(j);target.mkdir()
            members=[r['member'] for _,r in rows]
            if len(set(members))!=len(members) or any(Path(m).is_absolute() or '..' in Path(m).parts for m in members):raise ValueError('Unsafe or duplicate archive members')
            with source.open('rb') as f:archive_hashes[key]=hashlib.file_digest(f,'sha256').hexdigest()
            sp.run(['tar','--zstd','-xf',str(source),'-C',str(target),'--',*members],check=True,stdout=sp.DEVNULL,stderr=sp.PIPE,timeout=180)
            release_file_cache(source)
            for i,r in rows:
                p=target/r['member'];assert p.is_file() and p.stat().st_size>0;coords[i]=p
        assert all(coords)
        reused={}
        for i,interface in enumerate(doc['interfaces']):
            pairs=tuple(map(tuple,interface['model_pairs']));assert len(pairs)==n
            if pairs in reused:
                j=reused[pairs];matrices[i]=matrices[j];no_contact[i]=no_contact[j];policy.append(policy[j]);continue
            items=[(p,a,b) for p,(a,b) in zip(coords,pairs,strict=True)]
            try:
                scores=dockq_matrix(items,device='cpu',verbose=False,check_layout=True,distance_chunk=2,components=True)
                atom_policy='all_atoms'
            except ValueError as exc:
                # Older exports can differ only in terminal OXT; use one common
                # exclusion across all poses if this resolves the strict layout check.
                if 'layout differs' not in str(exc) and 'shapes' not in str(exc):raise
                scores=dockq_matrix(items,device='cpu',verbose=False,check_layout=True,distance_chunk=2,components=True,skip=('OXT',))
                atom_policy='omit_terminal_OXT'
            dq=scores['dockq'];flag=scores['no_iface'];assert dq.shape==(n,n) and flag.shape==(n,) and np.isfinite(dq).all() and dq.min()>=-1e-6 and dq.max()<=1.00001
            matrices[i]=dq;no_contact[i]=flag;reused[pairs]=i;policy.append(atom_policy)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,source_hash=doc['source_hash'],input_id=ident,seed_ids=np.array([p['seed'] for p in doc['poses']]),sample_ids=np.array([p['sample'] for p in doc['poses']]),interfaces=np.asarray([i['key'] for i in doc['interfaces']],str).reshape(count,3),model_chain_pairs=np.asarray([i['model_pairs'] for i in doc['interfaces']],str).reshape(count,n,2),dockq=matrices,native_dockq=np.asarray([i['native_dockq'] for i in doc['interfaces']],np.float32),shipped_iptm=np.asarray([i['shipped_iptm'] for i in doc['interfaces']],np.float64),no_contact_reference=no_contact,atom_policy=np.asarray(policy,str),archive_sha256_json=json.dumps(archive_hashes,sort_keys=True));f.flush();os.fsync(f.fileno())
        tmp.replace(path)
        release_file_cache(path)
    return {'input_id':ident,'split':doc['split'],'status':'complete','seconds':time.monotonic()-start,'poses':n,'interfaces':count,'oxt_omitted_interfaces':policy.count('omit_terminal_OXT')}


def quota(fold):
    dev=sp.check_output(['findmnt','-T',str(fold),'-n','-o','SOURCE'],text=True,timeout=10).strip()
    for line in sp.check_output(['quota','-w','-p'],text=True,timeout=15).splitlines():
        words=line.split()
        if words[:1]==[dev]:return (int(words[3])-int(words[1].rstrip('*')))*1024
    raise RuntimeError('Cannot read home quota')


def resource(previous,fold,output):
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice');now=time.monotonic();ram=int((cg/'memory.current').read_text());host=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'));cpu=int((cg/'cpu.stat').read_text().splitlines()[0].split()[1]);free=quota(fold)
    if previous is None:previous=(now,cpu,0.)
    elif now-previous[0]>=2.0:previous=(now,cpu,(cpu-previous[1])/1e6/(now-previous[0]))
    cores=previous[2]
    with (output/'logs/resource.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'account_ram':ram,'host_available':host,'account_cores':cores,'free_quota':free})+'\n')
    if ram>=170e9 or host<200e9 or cores>64 or free<115e9:raise RuntimeError(f'Agreement safety stop: RAM {ram/1e9:.1f} GB, host {host/1e9:.1f} GB, CPU {cores:.1f}, quota free {free/1e9:.1f} GB')
    return previous,ram,cores


def run(fold,output,workers):
    index=json.loads((output/'plan_index.json').read_text());entries=sorted(index['inputs'],key=lambda d:(d['split']!='train',-d['estimated_peak_bytes'],d['input_id']))
    pending=[];results=[]
    for e in entries:
        path=output/e['split']/f"{e['input_id']}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                if str(z['source_hash'])==e['source_hash'] and len(z['seed_ids'])==e['poses'] and len(z['interfaces'])==e['interfaces']:
                    results.append({**e,'status':'reused','seconds':0});continue
        pending.append(e)
    print(f"Resuming with {len(results)} verified existing matrices and {len(pending)} remaining inputs",flush=True)
    active={};previous=None;start=time.monotonic();pool=ProcessPoolExecutor(max_workers=workers,initializer=initialize);limit=min(24,workers)
    try:
        while pending or active:
            previous,ram,cores=resource(previous,fold,output)
            if len(results)>=24 and ram<135e9 and cores<48:limit=workers
            if ram>=150e9 or cores>=55:limit=max(8,limit-4)
            used=sum(e['estimated_peak_bytes'] for e in active.values())
            while pending and len(active)<limit and used+pending[0]['estimated_peak_bytes']<=45e9 and ram<155e9 and cores<58:
                entry=pending.pop(0);used+=entry['estimated_peak_bytes'];active[pool.submit(score_input,fold,output,entry)]=entry
            if not active:
                time.sleep(3);continue
            done,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
            for f in done:
                e=active.pop(f)
                try:r=f.result()
                except Exception as exc:r={**e,'status':'failed','error':f'{type(exc).__name__}: {exc}'}
                results.append(r)
                with (output/'logs/results.jsonl').open('a') as file:file.write(json.dumps(r)+'\n')
                if r['status']=='failed':print('FAILED',e['input_id'],r['error'],flush=True)
            if done and (len(results)//25!=(len(results)-len(done))//25 or len(results)==len(entries)):
                status={'completed':len(results),'total':len(entries),'failed':sum(r['status']=='failed' for r in results),'active':len(active),'worker_limit':limit,'elapsed_seconds':time.monotonic()-start,'ram_gb':ram/1e9,'cores':cores};atomic_json(output/'progress.json',status);print(json.dumps(status),flush=True)
    except BaseException:
        for proc in list(pool._processes.values()):proc.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    failed=[r for r in results if r['status']=='failed'];atomic_json(output/'summary.json',{'coverage':index['coverage'],'completed_inputs':len(results)-len(failed),'failures':failed,'elapsed_seconds':time.monotonic()-start});print(f'Finished {len(results)} inputs, failures={len(failed)}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=32);a=p.parse_args();assert 1<=a.workers<=36;run(a.fold,a.output,a.workers)
