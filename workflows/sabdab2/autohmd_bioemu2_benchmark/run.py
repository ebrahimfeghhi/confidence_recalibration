"""Approved-only persistent-GPU driver. Preparation never calls this entry point."""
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
import subprocess as sp
import sys
import time

import numpy as np

from prepare_inputs import HOME,F,BACKEND,WEIGHTS,CHAINS,LABELS,sha,atomic,idx_read,field,seed

D=F/'autohmd-bioemu2-benchmark'
RUN=D/'run'
PY=HOME/'Protenix/.venv/bin/python'
UNIT='autohmd-bioemu2-benchmark.service'
HELPER=HOME/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
CG=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')


def handoff():
    spec=importlib.util.spec_from_file_location('approved_handoff',HELPER);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
    h.OUTPUT=RUN;h.STATE=RUN/'handoff.json';h.PILOT=UNIT
    return h


def frozen():
    path=D/'manifest.json';assert sha(path)==(D/'manifest.sha256').read_text().strip();m=json.loads(path.read_text())
    assert len(m['complexes'])==30 and len(m['rng_seeds'])==len(set(m['rng_seeds']))==180
    assert (m['replicas'],m['lag_ns'],m['propagation_steps'],m['denoising_steps'],m['passes'])==(3,1,70,200,4)
    assert sha(BACKEND)==m['native_binary_sha256'] and sha(WEIGHTS/'bioemu2.int8.bin.zst')==m['weights_sha256']
    return m


def fitted_rmsd(mobile,reference):
    a,b=mobile.mean(0),reference.mean(0);u,_,vt=np.linalg.svd((mobile-a).T@(reference-b));s=np.eye(3);s[2,2]=np.linalg.det(u@vt);r=u@s@vt
    return float(np.sqrt(np.mean(np.sum(((mobile-a)@r-(reference-b))**2,axis=-1))))


def frame_scores(x,y,masks):
    return {name:fitted_rmsd(y[ids].astype(float),x[ids].astype(float)) for name,ids in masks.items()}


def claim(card,complexes):
    with (RUN/'claims.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        claims=json.loads((RUN/'claims.json').read_text())
        for comp in sorted(complexes,key=lambda x:(-x['tokens'],x['complex_id'])):
            cid=comp['complex_id']
            if (RUN/'done'/f'{cid}.json').exists() or cid in claims:continue
            claims[cid]=dict(card=card,time=time.time());atomic(RUN/'claims.json',claims);return comp
    return None


def write_xyz(feature,idx,xyz,padded):
    x0=np.zeros((padded,3),dtype='<f4');x0[:len(xyz)]=xyz;cond=np.zeros_like(x0);x=xyz.astype(np.float64);cond[:len(xyz)]=x-x.mean(0)
    with (feature/'model.bin').open('r+b') as f:
        for name,arr in [('x0',x0),('coords_cond',cond)]:
            off,n=map(int,idx[name][2:]);assert n==arr.size;raw=arr.tobytes();f.seek(off*4);f.write(raw);f.flush();f.seek(off*4);assert f.read(len(raw))==raw


def read_endpoint(path,expected):
    keys=[];xyz=[]
    for l in path.read_text().splitlines():
        if l.startswith(('ATOM  ','HETATM')):
            keys.append((l[21],int(l[22:26]),l[12:16].strip(),l[17:20].strip()));xyz.append(tuple(float(l[j:j+8]) for j in (30,38,46)))
    x=np.array(xyz,dtype=np.float32);assert keys==expected and x.shape==(len(keys),3) and np.isfinite(x).all()
    return x


def wait(cond,proc,seconds):
    end=time.monotonic()+seconds
    while not cond():
        if proc.poll() is not None:raise RuntimeError(f'Native worker exited {proc.returncode}')
        if time.monotonic()>end:raise TimeoutError('Native operation timed out')
        time.sleep(.05)


def worker(card):
    m=frozen();h=handoff();state=h.readstate();assert state['approved'] and str(card) in state['cards'] and state['status']=='running'
    env=h.worker_env(state['cards'][str(card)]);directory=RUN/f'gpu{card}';directory.mkdir(exist_ok=True)
    serve=directory/f'serve-{time.time_ns()}';serve.mkdir();scratch=directory/'scratch';scratch.mkdir(exist_ok=True);feature=directory/'features'
    env.update(TMPDIR=str(directory/'tmp'),CUDA_CACHE_PATH=str(directory/'cuda-cache'))
    Path(env['TMPDIR']).mkdir(exist_ok=True);Path(env['CUDA_CACHE_PATH']).mkdir(exist_ok=True)
    cmd=[str(BACKEND),str(serve),f'--weights={WEIGHTS}',f'--serve={serve}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    proc=None;completed=0;last_complex=None;serial=0
    def progress(task=None):atomic(directory/'progress.json',dict(card=card,task=task,steps=completed,time=time.time(),native_pid=proc.pid if proc else None))
    try:
        with (directory/'native.log').open('w') as log:proc=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=BACKEND.parent)
        wait(lambda:'bioemu2: serving ' in (directory/'native.log').read_text(),proc,150);progress()
        while not (D/'stop_requested').exists():
            comp=claim(card,m['complexes'])
            if comp is None:break
            cid=comp['complex_id'];source=D/'inputs'/cid
            if feature.exists():shutil.rmtree(feature)
            shutil.copytree(source/'base_features',feature)
            assert all(sha(feature/k)==v for k,v in comp['base_feature_sha256'].items()) and sha(source/'starts.npy')==comp['starts_sha256']
            starts=np.load(source/'starts.npy',allow_pickle=False);atoms=json.loads((feature/'confidence.template.json').read_text())['atoms'];expected=[(a[1],int(a[2]),a[4],a[3]) for a in atoms]
            idx=idx_read(feature/'model.idx');assert float(idx['meta/dt'][2])==1000 and int(idx['meta/propagation_steps'][2])==70
            for replica in range(3):
                if (D/'stop_requested').exists():return
                for pose_index,label in enumerate(LABELS):
                    dest=D/'results'/cid/label/f'r{replica:02d}';dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.with_suffix('.json').exists():
                        old=json.loads(dest.with_suffix('.json').read_text());assert old['status']=='complete' and sha(dest.with_suffix('.npy'))==old['coords_sha256'];continue
                    serial+=1;job_id=f'{cid}-{label}-{replica}-{serial}';start=time.monotonic();progress(job_id)
                    rec=dict(complex_id=cid,label=label,replica=replica,seed=seed(cid,label,replica),lag_ns=1,steps=70,denoising_steps=200,actual_dt_ps=1000,source_sha256=comp['poses'][label]['source']['sha256'],native_binary_sha256=m['native_binary_sha256'])
                    assert not list(scratch.iterdir())
                    try:
                        write_xyz(feature,idx,starts[pose_index],comp['padded_atoms'])
                        endpoint=scratch/'endpoint.pdb';job=serve/f'{job_id}.job';tmp=job.with_suffix('.tmp');tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={rec["seed"]}\n');tmp.replace(job)
                        marker=serve/f'{job_id}.done';wait(marker.exists,proc,1400);log=(serve/f'{job_id}.log').read_text();assert marker.read_text().strip()=='0',log[-1000:]
                        cache=re.search(r'trunk cache (hit|miss)',log);assert cache and (cache[1]=='hit')==(cid==last_complex),log[-1000:];last_complex=cid
                        assert 'propagating 70 step(s)' in log and re.search(r'sampler [\d.]+ ms \(70 sample\(s\), 200 steps\)',log),log[-1000:]
                        frames=np.stack([read_endpoint(endpoint if k==0 else scratch/f'endpoint_sample-{k}.pdb',expected) for k in range(70)])
                        assert len(list(scratch.glob('*.pdb')))==70
                        scores=[frame_scores(starts[pose_index],y,comp['mask_indices'][label]) for y in frames]
                        arr=dest.with_suffix('.npy');part=arr.with_suffix('.tmp')
                        with part.open('wb') as f:np.save(f,frames,allow_pickle=False);f.flush();os.fsync(f.fileno())
                        part.replace(arr);rec.update(status='complete',frames=scores,coords_sha256=sha(arr),cache=cache[1],seconds=time.monotonic()-start)
                        atomic(dest.with_suffix('.json'),rec);completed+=70;progress(job_id)
                    finally:
                        for p in scratch.iterdir():
                            if p.is_file():p.unlink()
            atomic(RUN/'done'/f'{cid}.json',dict(complex_id=cid,card=card,time=time.time()))
        progress()
    finally:
        if proc is not None and proc.poll() is None:
            (serve/'quit.job').write_text('quit\n')
            try:proc.wait(15)
            except sp.TimeoutExpired:proc.terminate();proc.wait(15)


def resources(previous):
    now=time.monotonic();ram=int((CG/'memory.current').read_text());cpu=int((CG/'cpu.stat').read_text().splitlines()[0].split()[1]);mem=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'));host=np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    free_cores=os.cpu_count();cores=0.
    if previous:
        dt=now-previous[0];cores=(cpu-previous[1])/1e6/dt;d=host-previous[2];free_cores-=(d.sum()-d[3]-d[4])/os.sysconf('SC_CLK_TCK')/dt
    assert ram<190e9 and mem>200e9 and cores<64 and free_cores>50,(ram,mem,cores,free_cores)
    q=next(l.split() for l in sp.check_output(['quota','-w'],text=True).splitlines() if '/dev/' in l);assert (int(q[3])-int(q[1].rstrip('*')))*1024>100e9
    return (now,cpu,host),dict(account_ram_bytes=ram,account_cores=cores,host_available_bytes=mem,host_free_cores=free_cores)


def restore():
    h=handoff();h.restore()


def run(cards,approved):
    assert approved,'GPU launch requires explicit approval';m=frozen();h=handoff();assert h.active(h.UNIT) and set(cards)<=set(h.CARDS)
    RUN.mkdir(exist_ok=True);(RUN/'done').mkdir(exist_ok=True)
    if h.STATE.exists():
        old=h.readstate();assert old.get('restored'),old;h.STATE.rename(RUN/f'handoff-{time.time_ns()}.json')
    (D/'stop_requested').unlink(missing_ok=True);atomic(RUN/'claims.json',{})
    state=dict(approved=True,cards={},restored=False,status='starting',before=h.snapshot(),start_time=time.time());atomic(h.STATE,state);workers={}
    try:
        for card in cards:h.pause_card(card,state)
        assert all(h.gpu_status()[c]['pids']=={h.CARDS[c]} for c in cards);state.update(status='running',gpu_start=time.time());atomic(h.STATE,state)
        for card in cards:
            with (RUN/f'gpu{card}.log').open('w') as log:workers[card]=sp.Popen([str(PY),str(D/'run.py'),'worker',str(card)],stdout=log,stderr=sp.STDOUT,start_new_session=True)
        prev=None
        with (RUN/'telemetry.jsonl').open('a') as log:
            while any(proc.poll() is None for proc in workers.values()):
                prev,stats=resources(prev);gs=h.gpu_status();assert h.active(h.UNIT)
                for card,proc in workers.items():
                    assert proc.poll() in (None,0),f'GPU {card} worker failed';g=gs[card];assert h.CARDS[card] in g['pids'] and g['memory_mib']<94000
                    for pid in g['pids']-{h.CARDS[card]}:
                        if not Path(f'/proc/{pid}').exists():continue
                        child=h.proc(pid)
                        if child is not None:assert child['ppid']==proc.pid and Path(child['cmd'][0])==BACKEND
                log.write(json.dumps(dict(time=time.time(),**stats))+'\n');log.flush();time.sleep(5)
            assert all(p.poll()==0 for p in workers.values()) and len(list((RUN/'done').glob('*.json')))==len(m['complexes'])
        state['status']='complete'
    except BaseException as e:
        state.update(status='failed',failure=repr(e));raise
    finally:
        for p in workers.values():h.stop_process(p)
        state['gpu_end']=time.time();atomic(h.STATE,state);restore()
    sp.run([str(PY),str(D/'analyze.py'),str(D),str(D/'analysis')],check=True)


if __name__=='__main__':
    def stop(sig,frame):raise SystemExit(f'Signal {sig}')
    signal.signal(signal.SIGTERM,stop)
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True);launch=sub.add_parser('run');launch.add_argument('--approved',action='store_true');launch.add_argument('--cards',nargs='+',type=int,default=[3,4,7]);w=sub.add_parser('worker');w.add_argument('card',type=int);sub.add_parser('restore');args=parser.parse_args()
    if args.action=='run':run(args.cards,args.approved)
    elif args.action=='worker':worker(args.card)
    else:restore()
