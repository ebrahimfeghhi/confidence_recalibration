"""Resident native workers, balanced whole-pair scheduling, adaptive direct/sequential dispatch."""
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import sys
import time
import traceback

import numpy as np
from prepare40 import D,F,NATIVE,PREV,WEIGHTS,LAGS,LABELS,sha,atomic,read_idx,conditioning,rng_seed
BACKEND=PREV/'optimized/source'
SEQ_BACKEND=D/'seq_backend/source'
from metrics40 import Stability

HELPER=Path.home()/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
spec=importlib.util.spec_from_file_location('handoff',HELPER);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
h.OUTPUT=D/'run';h.OUTPUT.mkdir(exist_ok=True);h.STATE=h.OUTPUT/'handoff.json';h.PILOT='issue40-adaptive-bioemu2.service'
CARDS=(3,4,7);CG=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
P=Path.home()/'Protenix/.venv/bin/python'
STOP_GUARD=F/'train_pose15/stop_after_wave.json'
WATCHDOG=json.loads((D/'deadline.json').read_text()).get('watchdog_unit','issue40-adaptive-bioemu2-watchdog.timer')
METRICS=('irmsd','lrmsd','fnat','dockq_similarity')
DIRECTION={'irmsd':-1,'lrmsd':-1,'fnat':1,'dockq_similarity':1}

def frozen():
    m=json.loads((D/'manifest.json').read_text())
    assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text().strip()
    assert len(m['groups'])==96 and m['steps']==200 and m['passes']==4
    assert sha(NATIVE/'source/cf-bioemu2')==m['native_binary_sha256']
    validation=json.loads((PREV/'run/optimization_validation/validation.json').read_text())
    assert validation['accepted'] and validation['anchor_rmsd_angstrom']==0
    assert sha(BACKEND/'cf-bioemu2')==validation['optimized_binary_sha256']
    return m

def remaining():
    return json.loads((D/'deadline.json').read_text())['dispatch_deadline']-time.time()

def stopped():
    return (D/'stop_requested').exists() or remaining()<30

def quota():
    line=next(l.split() for l in h.command('quota','-w').splitlines() if '/dev/' in l)
    return (int(line[3])-int(line[1].rstrip('*')))*1024

def resources(prev):
    now=time.monotonic();ram=int((CG/'memory.current').read_text())
    cpu=int((CG/'cpu.stat').read_text().splitlines()[0].split()[1])
    mem=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    host=np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    cores=hostcores=0.
    if prev:
        dt=now-prev[0];cores=(cpu-prev[1])/1e6/dt;d=host-prev[2];hostcores=(d.sum()-d[3]-d[4])/os.sysconf('SC_CLK_TCK')/dt
    assert ram<190e9 and mem>200e9 and cores<64 and os.cpu_count()-hostcores>50,(ram,mem,cores,hostcores)
    assert quota()>100e9
    return (now,cpu,host),dict(account_ram_bytes=ram,host_available_bytes=mem,account_cores=cores,host_free_cores=os.cpu_count()-hostcores)

def order_groups(m):
    by={}
    for g in m['groups']:by.setdefault(g['round_id'],[]).append(g)
    # Preserve matched rounds in the order; put heavy pairs first for load balance.
    seq=[]
    for r in sorted(by,key=lambda r:(r!=0,-max(g['tokens'] for g in by[r]),r)):
        seq.extend(sorted(by[r],key=lambda g:g['original_group']))
    assert len(seq)==96
    return seq

def tasks_file(mode):
    return h.OUTPUT/f'{mode}-tasks.json'

def init_tasks(mode,m,selected=None):
    if tasks_file(mode).exists():return
    gs=order_groups(m)
    tasks=[dict(task=g['pair_id'],pair_id=g['pair_id'],replica=-1,lags=list(LAGS)) for g in gs] if mode=='direct' else [dict(task=f'{g["pair_id"]}-r{r}',pair_id=g['pair_id'],replica=r,lags=selected) for r in range(3) for g in gs]
    atomic(tasks_file(mode),tasks)

def claim(mode,card):
    path=h.OUTPUT/f'{mode}-claims.json';tasks=json.loads(tasks_file(mode).read_text())
    with (h.OUTPUT/f'{mode}-claims.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        claims=json.loads(path.read_text()) if path.exists() else {}
        done={t['task'] for t in tasks if (h.OUTPUT/'task_done'/mode/(t['task']+'.json')).exists()}
        if len(done)==len(tasks):return 'complete'
        # Finish a common sequential replica round before dispatching next.
        first=min(t['replica'] for t in tasks if t['task'] not in done)
        for t in tasks:
            if t['replica']==first and t['task'] not in done and t['task'] not in claims:
                claims[t['task']]=dict(card=card,time=time.time());atomic(path,claims);return t
    return None

def result_path(mode,g,lag,rep,label):
    return D/'results'/mode/g/f'lag{lag:04d}'/f'r{rep:02d}-{label}'

def meta_patch(feature,base_idx,lag_ps,steps):
    assert float(np.float32(lag_ps))==lag_ps and lag_ps>0
    lines=[]
    for line in base_idx.splitlines():
        a=line.split()
        if len(a)>=3 and a[1]=='meta/dt':line=f'm meta/dt {lag_ps:g}'
        if len(a)>=3 and a[1]=='meta/propagation_steps':line=f'm meta/propagation_steps {steps}'
        lines.append(line)
    p=feature/'model.idx';tmp=p.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)
    idx=read_idx(feature);assert float(idx['meta/dt'][2])==lag_ps and int(idx['meta/propagation_steps'][2])==steps
    return idx

def write_xyz(feature,idx,xyz,padded):
    x0,cond=conditioning(xyz,padded);proof={}
    with (feature/'model.bin').open('r+b') as f:
        for key,arr in [('x0',x0),('coords_cond',cond)]:
            off,n=map(int,idx[key][2:]);assert arr.size==n;raw=arr.tobytes();f.seek(off*4);f.write(raw);f.flush();f.seek(off*4);assert f.read(len(raw))==raw;proof[key]=hashlib.sha256(raw).hexdigest()
    return proof

def read_endpoint(path,expected):
    vals=[];keys=[]
    for l in path.read_text().splitlines():
        if l.startswith(('ATOM  ','HETATM')):
            keys.append((l[21],int(l[22:26]),l[12:16].strip(),l[17:20].strip()));vals.append(tuple(float(l[j:j+8]) for j in (30,38,46)))
    arr=np.array(vals,dtype=np.float32)
    assert keys==expected and arr.shape==(len(expected),3) and np.isfinite(arr).all()
    return arr

def wait_for(cond,p,seconds):
    end=time.monotonic()+seconds
    while not cond():
        if p.poll() is not None:raise RuntimeError(f'Native worker exited {p.returncode}')
        if time.monotonic()>end:raise RuntimeError('Native job timed out')
        time.sleep(.02)

def worker(card,mode):
    m=frozen();backend=SEQ_BACKEND if mode=='seq' else BACKEND
    if mode=='seq':
        v=json.loads((D/'sequential_validation.json').read_text());assert v['accepted'] and sha(backend/'cf-bioemu2')==v['binary_sha256']
        validation_sha=v['binary_sha256']
    else:validation_sha=json.loads((PREV/'run/optimization_validation/validation.json').read_text())['optimized_binary_sha256']
    lookup={g['pair_id']:g for g in m['groups']};record=h.readstate()['cards'][str(card)]
    directory=h.OUTPUT/f'{mode}-gpu{card}';directory.mkdir(exist_ok=True);serve=directory/f'serve-{time.time_ns()}';serve.mkdir()
    scratch=directory/'scratch';scratch.mkdir(exist_ok=True);feature=directory/'features'
    env=h.worker_env(record);env.update(TMPDIR=str(directory/'tmp'),CUDA_CACHE_PATH=str(directory/'cuda-cache'))
    Path(env['TMPDIR']).mkdir(exist_ok=True);Path(env['CUDA_CACHE_PATH']).mkdir(exist_ok=True)
    cmd=[str(backend/'cf-bioemu2'),str(serve),f'--weights={WEIGHTS}',f'--serve={serve}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    native=None;done_count=jobs=failed=0;began=time.monotonic();serial=0;last_key=None
    def progress(status,task=None):
        atomic(directory/'progress.json',dict(card=card,mode=mode,status=status,steps=done_count,jobs=jobs,failed_jobs=failed,task=task,wall_seconds=time.monotonic()-began,native_pid=native.pid if native else None,time=time.time()))
    try:
        with (directory/'worker.log').open('w') as log:
            native=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=backend)
        wait_for(lambda:'bioemu2: serving ' in (directory/'worker.log').read_text(),native,150)
        progress('ready')
        while not stopped():
            task=claim(mode,card)
            if task=='complete':break
            if task is None:time.sleep(.5);progress('waiting');continue
            result_mode=task.get('result_mode','seq' if mode=='seq' else 'direct')
            g=lookup[task['pair_id']];pid=g['pair_id'];src=D/'inputs'/pid
            if feature.exists():shutil.rmtree(feature)
            shutil.copytree(src/'base_features',feature)
            for name,digest in g['base_feature_sha256'].items():assert sha(feature/name)==digest
            assert sha(src/'starts.npy')==g['starts_sha256']
            starts=np.load(src/'starts.npy',allow_pickle=False);atoms=json.loads((feature/'confidence.template.json').read_text())['atoms']
            expected=[(a[1],int(a[2]),a[4],a[3]) for a in atoms]
            metrics=[Stability(x,g['mask_indices'][l],atoms,g['model_pair'],g['antigen_chain']) for x,l in zip(starts,LABELS)]
            base_idx=(feature/'model.idx').read_text();task_ok=True
            for lag in task['lags']:
                steps=1 if result_mode=='direct' else task.get('steps',20)
                ps=(lag/steps)*1000
                idx=meta_patch(feature,base_idx,ps,steps)
                reps=(range(10 if lag==5000 else 0,30) if mode=='direct30' else range(10) if mode=='direct' else task.get('trajectory_replicas',[task['replica']]))
                for rep in reps:
                    # The two original poses are always dispatched consecutively.
                    if stopped():task_ok=False;break
                    for j,label in enumerate(LABELS):
                        dest=result_path(result_mode,pid,lag,rep,label);dest.parent.mkdir(parents=True,exist_ok=True)
                        if dest.with_suffix('.json').exists():continue
                        seed=rng_seed(pid,result_mode,lag,rep,label);serial+=1;job_id=f'{pid}-{lag}-{rep}-{label}-{serial}'
                        now=time.monotonic()
                        rec=dict(pair_id=pid,group=g['group'],round_id=g['round_id'],mode=result_mode,lag_ns=lag,step_lag_ns=lag/steps,
                                 actual_dt_ps=ps,replica=rep,pose_type=label,seed=seed,steps=steps,denoising_steps=200,passes=4,card=card,
                                 source_sha256=g['poses'][label]['coordinate_sha256'],native_binary_sha256=validation_sha)
                        try:
                            proof=write_xyz(feature,idx,starts[j],g['padded_atoms']);assert not list(scratch.iterdir())
                            endpoint=scratch/'endpoint.pdb';job=serve/f'{job_id}.job';tmp=job.with_suffix('.tmp')
                            tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={seed}\n');tmp.replace(job)
                            marker=serve/f'{job_id}.done';wait_for(marker.exists,native,max(240,steps*20));native_end=time.monotonic()
                            log=serve/f'{job_id}.log';content=log.read_text();assert marker.read_text().strip()=='0',content[-1500:]
                            cache=re.search(r'trunk cache (hit|miss) \(hits=(\d+), misses=(\d+)\)',content)
                            sampler=re.search(r'sampler ([\d.]+) ms \((\d+) sample\(s\), (\d+) steps\)',content)
                            assert cache and sampler and sampler.groups()[1:]==(str(steps),'200'),content[-1500:]
                            assert f'propagating {steps} step(s)' in content
                            key=(pid,ps,steps);assert (cache.group(1)=='hit')==(key==last_key),content[-1500:];last_key=key
                            frames=np.stack([read_endpoint(endpoint if k==0 else scratch/f'endpoint_sample-{k}.pdb',expected) for k in range(steps)])
                            assert len(list(scratch.glob('*.pdb')))==steps
                            vals=[metrics[j].frame(fr) for fr in frames]
                            arr=dest.with_suffix('.npy');part=arr.with_suffix('.tmp')
                            with part.open('wb') as f:np.save(f,frames,allow_pickle=False);f.flush();os.fsync(f.fileno())
                            part.replace(arr)
                            rec.update(status='complete',conditioning=proof,coords_sha256=sha(arr),coordinate_units='angstrom',
                                       frames=vals,cache=cache.group(1),native_seconds=native_end-now,wall_seconds=time.monotonic()-now,native_log_sha256=sha(log))
                            atomic(dest.with_suffix('.json'),rec);done_count+=steps;jobs+=1
                        except Exception as e:
                            rec.update(status='failed',error=repr(e),wall_seconds=time.monotonic()-now)
                            atomic(dest.with_suffix('.json'),rec);failed+=1
                            if native.poll() is not None or 'timed out' in str(e) or failed>20:raise
                            # A native protocol/identity violation is systemic; do not continue silently.
                            if isinstance(e,AssertionError):raise
                        finally:
                            for f in scratch.iterdir():
                                if f.is_file():f.unlink()
                        progress('running',task['task'])
                    if not task_ok:break
                if not task_ok:break
            if not task_ok:break
            end=h.OUTPUT/'task_done'/mode;end.mkdir(parents=True,exist_ok=True)
            atomic(end/(task['task']+'.json'),dict(card=card,task=task['task'],time=time.time()))
            h.log(f'{mode} GPU {card}: completed {task["task"]}, {done_count} propagation steps')
        progress('complete' if not stopped() else 'stopped')
    finally:
        if native is not None and native.poll() is None:
            (serve/'quit.job').write_text('quit\n')
            try:native.wait(10)
            except sp.TimeoutExpired:native.terminate();native.wait(10)

def record(mode,g,lag,rep,label):
    p=result_path(mode,g,lag,rep,label).with_suffix('.json')
    return json.loads(p.read_text()) if p.exists() else None

def summarize_direct(m):
    rows={};common=[]
    for g in m['groups']:
        pid=g['pair_id'];d={(lag,r,l):record('direct',pid,lag,r,l) for lag in LAGS for r in range(10) for l in LABELS}
        if all(x and x['status']=='complete' and x['frames'][0]['irmsd'] is not None for x in d.values()):common.append(g);rows[pid]=d
    if not common:return None
    def table(metric):
        cohort=[g for g in common if all(x['frames'][0][metric] is not None for x in rows[g['pair_id']].values())]
        scores=[]
        for lag in LAGS:
            reps=[]
            for r in range(10):
                z={}
                for group in ('rescue','retention'):
                    items=[g for g in cohort if g['group']==group]
                    diff=[DIRECTION[metric]*(rows[g['pair_id']][lag,r,'acceptable']['frames'][0][metric]-rows[g['pair_id']][lag,r,'incorrect']['frames'][0][metric]) for g in items]
                    z[group]=dict(n=len(diff),success=sum(x>1e-6 for x in diff),ties=sum(abs(x)<=1e-6 for x in diff),rate=float(np.mean(np.array(diff)>1e-6)) if diff else None)
                if any(z[g]['n']==0 for g in z):return []
                reps.append(dict(replica=r,**z,balanced_accuracy=(z['rescue']['rate']+z['retention']['rate'])/2))
            scores.append(dict(lag_ns=lag,balanced_accuracy=float(np.mean([v['balanced_accuracy'] for v in reps])),replicas=reps,
                               rescue_rate=float(np.mean([v['rescue']['rate'] for v in reps])),retention_rate=float(np.mean([v['retention']['rate'] for v in reps]))))
        return scores
    all_scores={k:table(k) for k in METRICS};s=all_scores['irmsd']
    if not s:return None
    chosen=[70]+[r['lag_ns'] for r in sorted([r for r in s if r['lag_ns']!=70],key=lambda x:(-x['balanced_accuracy'],x['lag_ns']))[:2]]
    result=dict(common_pairs=[g['pair_id'] for g in common],common_counts={k:sum(g['group']==k for g in common) for k in ('rescue','retention')},scores=all_scores,selected=chosen)
    atomic(D/'adaptive_decision.json',result);return result

def validate_sequential(m,state):
    """Cold original chain-20 versus patched resident miss and hit, both original poses."""
    if (D/'sequential_validation.json').exists():
        v=json.loads((D/'sequential_validation.json').read_text())
        assert v['accepted'] and sha(SEQ_BACKEND/'cf-bioemu2')==v['binary_sha256'];return
    g=next(x for x in m['groups'] if x['pair_id']=='pilot')
    src=D/'inputs/pilot';vdir=D/'seq_backend/gpu_validation';vdir.mkdir(exist_ok=False)
    feature=vdir/'features';shutil.copytree(src/'base_features',feature)
    base_idx=(feature/'model.idx').read_text();idx=meta_patch(feature,base_idx,3500,20)
    starts=np.load(src/'starts.npy',allow_pickle=False)
    atoms=json.loads((feature/'confidence.template.json').read_text())['atoms']
    expected=[(a[1],int(a[2]),a[4],a[3]) for a in atoms]
    record=state['cards']['3'];env=h.worker_env(record)
    env.update(TMPDIR=str(vdir/'tmp'),CUDA_CACHE_PATH=str(vdir/'cuda-cache'))
    Path(env['TMPDIR']).mkdir();Path(env['CUDA_CACHE_PATH']).mkdir()
    common=[f'--weights={WEIGHTS}','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    guards=None
    def guard(p):
        nonlocal guards
        guards,_=resources(guards);z=h.gpu_status()[3]
        assert z['pids']<={record['holder_pid'],p.pid} and z['memory_mib']<94000,z
    def read_frames(path):
        return np.stack([read_endpoint(path if k==0 else path.parent/f'endpoint_sample-{k}.pdb',expected) for k in range(20)])
    references=[];seeds=[]
    for j,l in enumerate(LABELS):
        seed=rng_seed('pilot','sequential-cache-validation',70,0,l);seeds.append(seed)
        write_xyz(feature,idx,starts[j],g['padded_atoms'])
        o=vdir/f'cold-{l}';o.mkdir();endpoint=o/'endpoint.pdb';log=o/'native.log'
        with log.open('w') as f:
            p=sp.Popen([str(BACKEND/'cf-bioemu2'),str(feature),*common,f'--seed={seed}',f'--out={endpoint}'],stdout=f,stderr=sp.STDOUT,env=env,cwd=BACKEND,start_new_session=True)
        try:
            began=time.monotonic()
            while p.poll() is None:
                guard(p);assert time.monotonic()-began<240;time.sleep(1)
            assert p.returncode==0,log.read_text()[-2000:]
            assert 'propagating 20 step(s)' in log.read_text() and re.search(r'sampler [\d.]+ ms \(20 sample\(s\), 200 steps\)',log.read_text())
            references.append(read_frames(endpoint))
        finally:h.stop_process(p)
    serve=vdir/'serve';serve.mkdir();startup=vdir/'worker.log';p=None;out=[]
    try:
        with startup.open('w') as f:p=sp.Popen([str(SEQ_BACKEND/'cf-bioemu2'),str(serve),*common,f'--serve={serve}','--cache-trunk'],stdout=f,stderr=sp.STDOUT,env=env,cwd=SEQ_BACKEND,start_new_session=True)
        began=time.monotonic()
        while 'bioemu2: serving ' not in startup.read_text():
            guard(p);assert p.poll() is None and time.monotonic()-began<120;time.sleep(.5)
        for j,l in enumerate(LABELS):
            write_xyz(feature,idx,starts[j],g['padded_atoms'])
            path=vdir/f'cached-{l}';path.mkdir();endpoint=path/'endpoint.pdb'
            job=serve/f'{l}.job';tmp=job.with_suffix('.tmp')
            tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={seeds[j]}\n');tmp.replace(job)
            marker=serve/f'{l}.done';began=time.monotonic()
            while not marker.exists():
                guard(p);assert p.poll() is None and time.monotonic()-began<240;time.sleep(.5)
            log=(serve/f'{l}.log').read_text();assert marker.read_text().strip()=='0',log[-2000:]
            assert ('trunk cache '+('miss' if j==0 else 'hit')) in log and 'propagating 20 step(s)' in log
            assert re.search(r'sampler [\d.]+ ms \(20 sample\(s\), 200 steps\)',log)
            candidate=read_frames(endpoint);delta=candidate.astype(float)-references[j].astype(float)
            result=dict(pose=l,seed=seeds[j],frames=20,cache='miss' if j==0 else 'hit',max_coordinate_error_angstrom=float(np.max(np.abs(delta))),max_atom_error_angstrom=float(np.sqrt(np.max(np.sum(delta**2,axis=-1)))),rmsd_angstrom=float(np.sqrt(np.mean(np.sum(delta**2,axis=-1)))))
            assert result['max_coordinate_error_angstrom']<=.0011 and result['rmsd_angstrom']<=.0005,result
            out.append(result);h.log(f'Sequential validation {l}: {result}')
        (serve/'quit.job').write_text('quit\n');p.wait(20);assert p.returncode==0
        atomic(D/'sequential_validation.json',dict(accepted=True,mode='diagnostic only; not included in study',lag_ns=70,steps=20,actual_dt_ps=3500,frames=out,
                   binary_sha256=sha(SEQ_BACKEND/'cf-bioemu2'),reference_binary_sha256=sha(BACKEND/'cf-bioemu2'),patch_sha256=sha(D/'seq_backend/trunk-cache-sequential.patch')))
    finally:
        if p is not None:h.stop_process(p)

def restore():
    if not h.STATE.exists():return
    s=h.readstate()
    if s.get('verified_after_restore'):return
    try:h.restore()
    except Exception as e:h.log(f'Initial folding resume check: {e!r}')
    start=time.monotonic();progress={};fresh={}
    while time.monotonic()-start<600:
        s=h.readstate();gpu=h.gpu_status();active=h.active(h.UNIT)
        for k,r in s['cards'].items():
            card=int(k);count=h.fold_count(card)-r['fold_count_before']
            new=fresh.setdefault(k,set())
            for pid in gpu[card]['pids']-{r['holder_pid'],r['child_pid']}:
                p=h.proc(pid)
                if p and p['ppid']==r['worker_pid'] and p['cmd'][0].endswith('/cf-af3'):new.add(pid)
            progress[k]=dict(fold_count_delta=count,new_exporter_pids=sorted(new))
        verified=active and all(v['fold_count_delta']>=2 for v in progress.values())
        if not active and (F/'train_pose15/both-wave3-complete.json').exists():
            s['natural_stop']=True;verified=True
        if verified:break
        time.sleep(3)
    s=h.readstate();s.update(restored=bool(verified),verified_after_restore=bool(verified),new_folding_progress=progress,
                             restore_verified_at=time.time(),stop_guard_sha256_after=sha(STOP_GUARD))
    atomic(h.STATE,s);assert verified,progress
    h.log(f'Folding verified restored: {progress}')

def supervise_stage(mode,m,state,selected=None):
    init_tasks(mode,m,selected);workers={}
    state['stage']=mode;state[f'{mode}_start']=time.time();atomic(h.STATE,state)
    previous=None
    try:
        for c in CARDS:
            with (h.OUTPUT/f'{mode}-gpu{c}.log').open('w') as log:
                workers[c]=sp.Popen([str(P),str(D/'run40.py'),'worker',str(c),mode],stdout=log,stderr=sp.STDOUT,start_new_session=True)
        with (h.OUTPUT/'telemetry.jsonl').open('a') as f:
            while any(p.poll() is None for p in workers.values()):
                if remaining()<0:
                    (D/'stop_requested').touch();break
                previous,stats=resources(previous)
                gs=h.gpu_status();sample={}
                for card,p in workers.items():
                    record=state['cards'][str(card)];g=gs[card];assert record['holder_pid'] in g['pids']
                    for pid in g['pids']-{record['holder_pid']}:
                        if not Path(f'/proc/{pid}').exists():continue
                        proc=h.proc(pid)
                        if proc is None:continue
                        assert Path(f'/proc/{pid}').stat().st_uid==os.getuid() and proc['ppid']==p.pid and Path(proc['cmd'][0])==(SEQ_BACKEND if mode=='seq' else BACKEND)/'cf-bioemu2',(card,pid)
                    assert g['memory_mib']<94000
                    sample[str(card)]={**g,'pids':sorted(g['pids'])}
                # Verify both the folding service and the original stopping condition.
                assert h.active(h.UNIT) and sha(STOP_GUARD)==state['stop_guard_sha256_before']
                for c,p in workers.items():
                    if p.poll() not in (None,0):raise RuntimeError(f'{mode} worker GPU {c} failed: {p.returncode}')
                    hb=h.OUTPUT/f'{mode}-gpu{c}'/'progress.json'
                    if p.poll() is None and time.time()-max(hb.stat().st_mtime if hb.exists() else 0,state[f'{mode}_start'])>600:
                        raise RuntimeError(f'{mode} worker GPU {c} stalled')
                f.write(json.dumps(dict(time=time.time(),stage=mode,gpus=sample,**stats))+'\n');f.flush()
                time.sleep(5)
        if remaining()>0:assert all(p.poll()==0 for p in workers.values())
    finally:
        for p in workers.values():h.stop_process(p)
        state[f'{mode}_end']=time.time();atomic(h.STATE,state)

def direct30_complete(m):
    missing=[];completed=0
    for g in m['groups']:
        pid=g['pair_id']
        for lag in (5000,7500,10000):
            for rep in range(30):
                for label in LABELS:
                    row=record('direct',pid,lag,rep,label)
                    if row is None or row['status']!='complete':
                        missing.append((pid,lag,rep,label));continue
                    assert row['steps']==1 and row['actual_dt_ps']==lag*1000 and row['seed']==rng_seed(pid,'direct',lag,rep,label),row
                    completed+=1
    result=dict(expected=17280,completed=completed,missing=missing,time=time.time())
    atomic(D/'direct30_coverage.json',result)
    return completed==17280

def run():
    assert not h.STATE.exists()
    m=frozen();assert sha(WEIGHTS/'bioemu2.int8.bin.zst')==m['weight_sha256']
    assert h.active(h.UNIT) and h.active(WATCHDOG) and h.active('sabdab2-stop-after20.service')
    assert json.loads(STOP_GUARD.read_text())['target_seeds_per_input']==20
    state=dict(cards={},restored=False,status='starting',before=h.snapshot(),stop_guard_sha256_before=sha(STOP_GUARD),start_time=time.time())
    atomic(h.STATE,state)
    try:
        for c in CARDS:h.pause_card(c,state)
        assert all(h.gpu_status()[c]['pids']=={h.CARDS[c]} for c in CARDS)
        state.update(status='running',gpu_start=time.time());atomic(h.STATE,state)
        if (D/'adaptive_decision.json').exists() and len(list((h.OUTPUT/'task_done/direct').glob('*.json')))==96:
            choice=json.loads((D/'adaptive_decision.json').read_text())
            assert choice['common_counts']=={'rescue':49,'retention':47} and choice['selected']==[70,10,250]
            prior=json.loads((h.OUTPUT/'handoff.phase2.json').read_text())
            state.update(direct_start=prior['direct_start'],direct_end=prior['direct_end'])
            atomic(h.STATE,state)
            h.log('Preserving all 11,520 original direct propagations')
        else:
            supervise_stage('direct',m,state)
            choice=summarize_direct(m) if remaining()>300 else None
        if (D/'direct30_override.json').exists() and remaining()>300:
            h.log('Prioritizing 30 direct replicas at 5, 7.5 and 10 us')
            supervise_stage('direct30',m,state)
            if not direct30_complete(m):
                h.log('Direct extension incomplete; preserving coverage and restoring folding')
                choice=None
            else:
                atomic(D/'direct30_complete.json',dict(completed=time.time(),additional_predictions=15360))
        if choice and remaining()>300:
            h.log(f'Adaptive selection from {choice["common_counts"]}: {choice["selected"]}')
            state['stage']='sequential_cache_validation';atomic(h.STATE,state)
            validate_sequential(m,state)
            supervise_stage('seq',m,state,choice['selected'])
        else:h.log('No common direct cohort or remaining time; skip sequential stage')
        state['status']='completed_or_time_budget'
    except BaseException as e:
        state.update(status='failed',failure=repr(e));raise
    finally:
        state['gpu_end']=time.time();atomic(h.STATE,state);restore()

def fallback():
    if not h.STATE.exists():return
    if h.active(h.PILOT):
        (D/'stop_requested').touch()
        sp.run(['systemctl','--user','stop',h.PILOT],timeout=850,check=False)
    restore()

def interruption(sig,frame):
    raise SystemExit(f'Interrupted by signal {sig}')

if __name__=='__main__':
    mode=sys.argv[1]
    signal.signal(signal.SIGTERM,interruption)
    if mode=='run':run()
    elif mode=='worker':worker(int(sys.argv[2]),sys.argv[3])
    elif mode=='restore':restore()
    elif mode=='fallback':fallback()
    else:raise ValueError(mode)
