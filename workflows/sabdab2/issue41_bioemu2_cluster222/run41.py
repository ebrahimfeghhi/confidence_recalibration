"""Persistent native direct inference, resumable coordinate shards, safe folding handoff."""
from collections import defaultdict
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess as sp
import sys
import time

import numpy as np
from prepare41 import D,F,HOME,BACKEND,WEIGHTS,RESERVE,quota_headroom,resources,read_idx
from select41 import sha,atomic,seed,GRID

RUN=D/'run';OUT=D/'results';PY=HOME/'Protenix/.venv/bin/python';UNIT='issue41-bioemu2.service'
HELPER=HOME/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
STOP_GUARD=F/'train_pose15/stop_after_wave.json'


def handoff():
    spec=importlib.util.spec_from_file_location('handoff41',HELPER);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    h.OUTPUT=RUN;h.STATE=RUN/'handoff.json';h.PILOT=UNIT;return h


def frozen():
    path=D/'manifest.json';assert sha(path)==(D/'manifest.sha256').read_text().strip();m=json.loads(path.read_text());s=D/'selection.json';assert sha(s)==m['selection_sha256'];selection=json.loads(s.read_text())
    assert len(m['inputs'])==len(selection['groups'])==222 and m['predictions']==299700 and m['original_poses']==99900
    assert sha(BACKEND)==m['native_binary_sha256'] and sha(WEIGHTS/'bioemu2.int8.bin.zst')==m['weights_sha256']
    return m,selection


def fit_rmsd(x,y):
    a,b=x.mean(0),y.mean(0);u,_,vt=np.linalg.svd((x-a).T@(y-b));s=np.eye(3);s[2,2]=np.linalg.det(u@vt);r=u@s@vt
    return float(np.sqrt(np.mean(np.sum(((x-a)@r-(y-b))**2,axis=-1))))


def write_xyz(feature,idx,xyz,padded):
    x0=np.zeros((padded,3),dtype='<f4');x0[:len(xyz)]=xyz;cond=np.zeros_like(x0);x=xyz.astype(np.float64);cond[:len(xyz)]=x-x.mean(0)
    with (feature/'model.bin').open('r+b') as f:
        for name,arr in [('x0',x0),('coords_cond',cond)]:
            off,n=map(int,idx[name][2:]);assert n==arr.size;raw=arr.tobytes();f.seek(off*4);f.write(raw);f.flush();f.seek(off*4);assert f.read(len(raw))==raw


def read_endpoint(path,expected):
    keys=[];xyz=[]
    for line in path.read_text().splitlines():
        if line.startswith(('ATOM  ','HETATM')):
            keys.append((line[21],int(line[22:26]),line[12:16].strip(),line[17:20].strip()));xyz.append(tuple(float(line[j:j+8]) for j in (30,38,46)))
    arr=np.asarray(xyz,dtype='<f4');assert keys==expected and arr.shape==(len(keys),3) and np.isfinite(arr).all()
    return arr


def wait(cond,proc,seconds):
    end=time.monotonic()+seconds
    while not cond():
        if proc.poll() is not None:raise RuntimeError(f'Native worker exited {proc.returncode}')
        if time.monotonic()>end:raise TimeoutError('Native worker timed out')
        time.sleep(.025)


def claim(card,inputs):
    with (RUN/'claims.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);claims=json.loads((RUN/'claims.json').read_text())
        queue_path=D/'priority_order.json'
        if queue_path.exists():
            order=json.loads(queue_path.read_text());assert order['selection_sha256']==(D/'selection.sha256').read_text().strip()
            by_id={g['input_id']:g for g in inputs};ids=[r['input_id'] for r in order['ordered']];assert len(ids)==len(set(ids))==len(by_id) and set(ids)==set(by_id)
            ordered=[by_id[ident] for ident in ids]
        else:
            ordered=sorted(inputs,key=lambda x:(-x['tokens'],x['input_id']))
        for g in ordered:
            ident=g['input_id']
            if ident in claims or (OUT/ident/'complete.json').exists():continue
            claims[ident]=dict(card=card,time=time.time());atomic(RUN/'claims.json',claims);return g
    return None


def coordinate_digest(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f4').tobytes()).hexdigest()


def shard(path,g,group,manifest):
    path.mkdir(parents=True,exist_ok=True);coords_path=path/'displaced.npy';exists=coords_path.exists();shape=(450,3,g['atoms'],3)
    coords=np.lib.format.open_memmap(coords_path,mode='r+' if exists else 'w+',dtype='<f4',shape=None if exists else shape)
    assert coords.shape==shape and coords.dtype==np.dtype('<f4')
    db=sqlite3.connect(path/'endpoints.sqlite',timeout=30);db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE IF NOT EXISTS endpoints(pose_index INTEGER NOT NULL,replica INTEGER NOT NULL,seed INTEGER NOT NULL,coordinate_sha256 TEXT NOT NULL,irmsd_json TEXT NOT NULL,native_seconds REAL NOT NULL,wall_seconds REAL NOT NULL,cache TEXT NOT NULL,PRIMARY KEY(pose_index,replica))');db.commit()
    old={(p,r):(s,d) for p,r,s,d in db.execute('SELECT pose_index,replica,seed,coordinate_sha256 FROM endpoints')}
    assert exists or not old
    for (p,r),(s,d) in old.items():assert 0<=p<450 and 0<=r<3 and s==group['poses'][p]['replica_seeds'][r] and coordinate_digest(coords[p,r])==d
    meta=dict(input_id=g['input_id'],shape=list(shape),dtype='<f4',coordinate_units='angstrom',layout='[original_pose_index,replica,native_atom_index,xyz]',template_path=f'../../inputs/{g["input_id"]}/base_features/confidence.template.json',template_sha256=g['features_sha256']['confidence.template.json'],original_starts_path=f'../../inputs/{g["input_id"]}/starts.npy',starts_sha256=g['starts_sha256'],original_pose_hashes_path=f'../../inputs/{g["input_id"]}/source_pose_hashes.json',selection_sha256=manifest['selection_sha256'],lag_ns=1000,denoising_steps=200,passes=4,replicas=3,native_binary_sha256=manifest['native_binary_sha256'])
    if (path/'metadata.json').exists():assert json.loads((path/'metadata.json').read_text())==meta
    else:atomic(path/'metadata.json',meta)
    return coords,db,old


def worker(card):
    manifest,selection=frozen();group_by={g['input_id']:g for g in selection['groups']};h=handoff();state=h.readstate();assert state['approved'] and state['status']=='running' and str(card) in state['cards']
    directory=RUN/f'gpu{card}';directory.mkdir(exist_ok=True);serve=directory/f'serve-{time.time_ns()}';serve.mkdir();scratch=directory/f'scratch-{time.time_ns()}';scratch.mkdir();feature=directory/'features';env=h.worker_env(state['cards'][str(card)])
    env.update(TMPDIR=str(directory/'tmp'),CUDA_CACHE_PATH=str(directory/'cuda-cache'));Path(env['TMPDIR']).mkdir(exist_ok=True);Path(env['CUDA_CACHE_PATH']).mkdir(exist_ok=True)
    cmd=[str(BACKEND),str(serve),f'--weights={WEIGHTS}',f'--serve={serve}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    proc=None;count=0;serial=0;last_input=None;began=time.time()
    def progress(ident=None,p=None,r=None):atomic(directory/'progress.json',dict(card=card,input_id=ident,pose_index=p,replica=r,predictions=count,time=time.time(),began=began,native_pid=proc.pid if proc else None))
    try:
        with (directory/'native.log').open('w') as log:proc=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=BACKEND.parent)
        wait(lambda:'bioemu2: serving ' in (directory/'native.log').read_text(),proc,180);progress()
        while not (D/'stop_requested').exists():
            g=claim(card,manifest['inputs'])
            if g is None:break
            ident=g['input_id'];group=group_by[ident];source=D/'inputs'/ident;dest=OUT/ident
            if feature.exists():shutil.rmtree(feature)
            shutil.copytree(source/'base_features',feature);assert all(sha(feature/k)==v for k,v in g['features_sha256'].items()) and sha(source/'starts.npy')==g['starts_sha256']
            assert sha(source/'mask_offsets.npy')==g['mask_offsets_sha256'] and sha(source/'mask_indices.npy')==g['mask_indices_sha256'] and sha(source/'mask_counts.npy')==g['mask_counts_sha256']
            starts=np.load(source/'starts.npy',mmap_mode='r',allow_pickle=False);offsets=np.load(source/'mask_offsets.npy',allow_pickle=False);masks=np.load(source/'mask_indices.npy',allow_pickle=False);counts=np.load(source/'mask_counts.npy',allow_pickle=False);assert starts.shape==(450,g['atoms'],3) and counts.shape==(450,g['interfaces']) and len(offsets)==450*g['interfaces']+1 and np.array_equal(np.diff(offsets),counts.ravel())
            idx=read_idx(feature);assert float(idx['meta/dt'][2])==1000000 and int(idx['meta/propagation_steps'][2])==1;atoms=json.loads((feature/'confidence.template.json').read_text())['atoms'];expected=[(a[1],int(a[2]),a[4],a[3]) for a in atoms]
            coords,db,old=shard(dest,g,group,manifest)
            try:
                for p in range(450):
                    if (D/'stop_requested').exists():return
                    missing=[r for r in range(3) if (p,r) not in old]
                    if not missing:continue
                    x=np.asarray(starts[p]);write_xyz(feature,idx,x,g['padded_atoms']);mask_list=[masks[offsets[p*g['interfaces']+i]:offsets[p*g['interfaces']+i+1]] for i in range(g['interfaces'])]
                    for r in missing:
                        serial+=1;job_id=f'{ident}-{p}-{r}-{serial}';progress(ident,p,r);start=time.monotonic()
                        try:
                            assert not list(scratch.iterdir())
                            endpoint=scratch/'endpoint.pdb';job=serve/f'{job_id}.job';tmp=job.with_suffix('.tmp');tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={group["poses"][p]["replica_seeds"][r]}\n');tmp.replace(job)
                            marker=serve/f'{job_id}.done';log_path=serve/f'{job_id}.log';wait(marker.exists,proc,300);native_seconds=time.monotonic()-start;log=log_path.read_text();assert marker.read_text().strip()=='0',log[-1500:]
                            cache=re.search(r'trunk cache (hit|miss)',log);assert cache and (cache[1]=='hit')==(ident==last_input),log[-1500:];last_input=ident
                            assert 'propagating 1 step(s)' in log and re.search(r'sampler [\d.]+ ms \(1 sample\(s\), 200 steps\)',log),log[-1500:]
                            y=read_endpoint(endpoint,expected);scores=[fit_rmsd(y[mask].astype(float),x[mask].astype(float)) if len(mask)>=3 else None for mask in mask_list]
                            coords[p,r]=y;coords.flush();digest=coordinate_digest(y);assert coordinate_digest(coords[p,r])==digest
                            current_seed=group['poses'][p]['replica_seeds'][r];db.execute('INSERT INTO endpoints VALUES(?,?,?,?,?,?,?,?)',(p,r,current_seed,digest,json.dumps(scores,allow_nan=False),native_seconds,time.monotonic()-start,cache[1]));db.commit();count+=1;progress(ident,p,r)
                            # Keep the full endpoint in the verified shard, and retain only first-load logs plus diagnostics.
                            endpoint.unlink();marker.unlink()
                            for sidecar in ('endpoint_confidences.json','endpoint_summary_confidences.json'):
                                (scratch/sidecar).unlink(missing_ok=True)
                            if cache[1]=='miss':shutil.copy2(log_path,dest/'first_native.log')
                            log_path.unlink()
                        except BaseException as exc:
                            with (dest/"failures.jsonl").open("a") as failure:
                                failure.write(json.dumps(dict(input_id=ident,pose_index=p,replica=r,seed=group["poses"][p]["replica_seeds"][r],time=time.time(),error=repr(exc)))+"\n")
                            raise
                assert db.execute('SELECT COUNT(*) FROM endpoints').fetchone()[0]==1350
                coords.flush();db.execute('PRAGMA wal_checkpoint(TRUNCATE)');db.close();del coords
                atomic(dest/'complete.json',dict(input_id=ident,endpoint_count=1350,shape=[450,3,g['atoms'],3],coordinate_file_sha256=sha(dest/'displaced.npy'),index_sha256=sha(dest/'endpoints.sqlite'),time=time.time()))
            finally:
                try:db.close()
                except Exception:pass
        progress()
    finally:
        if proc is not None and proc.poll() is None:
            (serve/'quit.job').write_text('quit\n')
            try:proc.wait(15)
            except sp.TimeoutExpired:proc.terminate();proc.wait(15)


def restore():
    h=handoff()
    if not h.STATE.exists():return
    state=h.readstate()
    if state.get('verified_after_restore'):return
    try:h.restore()
    except Exception as e:h.log(f'Initial folding restoration check: {e!r}')
    end=time.monotonic()+600;verified=False;progress={}
    while time.monotonic()<end:
        s=h.readstate();progress={k:h.fold_count(int(k))-r['fold_count_before'] for k,r in s['cards'].items()}
        verified=h.active(h.UNIT) and all(v>=1 for v in progress.values())
        if not h.active(h.UNIT) and (F/'train_pose15/both-wave3-complete.json').exists():verified=True;s['natural_completion']=True;atomic(h.STATE,s)
        if verified:break
        time.sleep(3)
    s=h.readstate();s.update(restored=verified,verified_after_restore=verified,restore_progress=progress,restore_verified_at=time.time(),stop_guard_sha256_after=sha(STOP_GUARD));atomic(h.STATE,s);assert verified,progress
    h.log(f'Folding restoration verified: {progress}')


def run(cards,approved):
    assert approved;manifest,selection=frozen();assert quota_headroom()>manifest['required_free_bytes']+RESERVE
    h=handoff();assert h.active(h.UNIT) and set(cards)<=set(h.CARDS)
    RUN.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    if h.STATE.exists():
        old=h.readstate();assert old.get('verified_after_restore'),old;h.STATE.rename(RUN/f'handoff-{time.time_ns()}.json')
    atomic(RUN/'claims.json',{});(D/'stop_requested').unlink(missing_ok=True)
    state=dict(approved=True,cards={},restored=False,status='starting',before=h.snapshot(),start_time=time.time(),stop_guard_sha256_before=sha(STOP_GUARD),expected_predictions=299700);atomic(h.STATE,state);workers={}
    try:
        for card in cards:h.pause_card(card,state)
        assert all(h.gpu_status()[c]['pids']=={h.CARDS[c]} for c in cards);state.update(status='running',gpu_start=time.time());atomic(h.STATE,state)
        for card in cards:
            with (RUN/f'gpu{card}.log').open('w') as log:workers[card]=sp.Popen([str(PY),str(D/'run41.py'),'worker',str(card)],stdout=log,stderr=sp.STDOUT,start_new_session=True)
        previous=None
        with (RUN/'telemetry.jsonl').open('a') as log:
            while any(proc.poll() is None for proc in workers.values()):
                previous,stats=resources(previous);gs=h.gpu_status();assert h.active(h.UNIT) and sha(STOP_GUARD)==state['stop_guard_sha256_before']
                sample={}
                for card,proc in workers.items():
                    assert proc.poll() in (None,0),f'GPU {card} worker failed';g=gs[card];assert h.CARDS[card] in g['pids'] and g['memory_mib']<94000
                    for pid in g['pids']-{h.CARDS[card]}:
                        if not Path(f'/proc/{pid}').exists():continue
                        child=h.proc(pid)
                        if child is not None:assert child['ppid']==proc.pid and Path(child['cmd'][0])==BACKEND
                    heartbeat=RUN/f'gpu{card}/progress.json'
                    if proc.poll() is None and time.time()-max(heartbeat.stat().st_mtime if heartbeat.exists() else 0,state['gpu_start'])>600:raise RuntimeError(f'GPU {card} stalled')
                    sample[str(card)]=dict(memory_mib=g['memory_mib'],utilization=g['utilization'],pids=sorted(g['pids']))
                log.write(json.dumps(dict(time=time.time(),gpus=sample,**stats))+'\n');log.flush();time.sleep(5)
            assert all(p.poll()==0 for p in workers.values())
        if (D/'stop_requested').exists():
            state['status']='paused'
        else:
            assert len(list(OUT.glob('*/complete.json')))==222
            state['status']='complete'
    except BaseException as e:
        state.update(status='failed',failure=repr(e));raise
    finally:
        for p in workers.values():h.stop_process(p)
        state['gpu_end']=time.time();atomic(h.STATE,state);restore()


def watchdog():
    h=handoff()
    if not h.STATE.exists():return
    s=h.readstate()
    if h.active(UNIT):
        heartbeat=RUN/'telemetry.jsonl';latest=max(heartbeat.stat().st_mtime if heartbeat.exists() else 0,s.get('gpu_start',s['start_time']))
        if time.time()-latest>900:
            h.log('Independent watchdog: stale supervisor telemetry; restoring folding');(D/'stop_requested').touch();sp.run(['systemctl','--user','stop',UNIT],timeout=850,check=False);restore()
    elif not s.get('verified_after_restore'):restore()


if __name__=='__main__':
    def interruption(sig,frame):raise SystemExit(f'Signal {sig}')
    signal.signal(signal.SIGTERM,interruption);parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True);launch=sub.add_parser('run');launch.add_argument('--approved',action='store_true');launch.add_argument('--cards',nargs='+',type=int,default=[3,4,7]);w=sub.add_parser('worker');w.add_argument('card',type=int);sub.add_parser('restore');sub.add_parser('watchdog');args=parser.parse_args()
    if args.action=='run':run(args.cards,args.approved)
    elif args.action=='worker':worker(args.card)
    elif args.action=='restore':restore()
    else:watchdog()
