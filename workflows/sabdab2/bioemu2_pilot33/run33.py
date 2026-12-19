"""One resident native worker per project GPU, whole-complex scheduling and fail-safe handoff."""
import argparse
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
from prepare33 import D,F,NATIVE,WEIGHTS,sha,atomic,read_idx,conditioning

HELPER=Path.home()/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
spec=importlib.util.spec_from_file_location('handoff',HELPER);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
h.OUTPUT=D/'run';h.OUTPUT.mkdir(exist_ok=True);h.STATE=h.OUTPUT/'handoff.json';h.PILOT='bioemu2-native33-benchmark.service'
CG=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
CARDS=(3,4,7)


def frozen():
    checksum=(D/'manifest.sha256').read_text().strip();assert sha(D/'manifest.json')==checksum
    d=json.loads((D/'manifest.json').read_text());assert len(d['inputs'])==len({e['input_id'] for e in d['inputs']})==len({e['merged_group'] for e in d['inputs']})==50 and d['poses']==22500
    assert sha(NATIVE/'source/cf-bioemu2')==d['native_binary_sha256'] and sha(NATIVE/'trunk-cache.patch')==d['native_patch_sha256']
    return d,checksum


def quota_headroom():
    raw=h.command('quota','-w');q=next(line.split() for line in raw.splitlines() if '/dev/' in line);return (int(q[3])-int(q[1].rstrip('*')))*1024


def guard(previous):
    now=time.monotonic();ram=int((CG/'memory.current').read_text());cpu=int((CG/'cpu.stat').read_text().splitlines()[0].split()[1]);avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'));cores=(cpu-previous[1])/1e6/(now-previous[0]) if previous else 0
    assert ram<190e9 and avail>120e9 and cores<64,(ram,avail,cores)
    return (now,cpu),{'account_ram_bytes':ram,'host_available_bytes':avail,'account_cores':cores}


def claim(card,groups):
    path=h.OUTPUT/'claims.json'
    with (h.OUTPUT/'claims.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);claimed=json.loads(path.read_text()) if path.exists() else {}
        for group in groups:
            ident=group['input_id']
            if ident not in claimed:
                claimed[ident]={'card':card,'claimed_at':time.time()};atomic(path,claimed);return group
    return None


def wait_for(condition,worker,seconds):
    end=time.monotonic()+seconds
    while not condition():
        if worker.poll() is not None:raise RuntimeError(f'Native worker exited {worker.returncode}')
        if time.monotonic()>end:raise RuntimeError('Native job deadline exceeded')
        time.sleep(.02)


def endpoint_pdb(path, expected):
    keys=[];values=[]
    with path.open() as file:
        for line in file:
            if line.startswith(('ATOM  ','HETATM')):
                keys.append((line[21],int(line[22:26]),line[12:16].strip(),line[17:20].strip()));values.append(tuple(float(line[j:j+8]) for j in (30,38,46)))
    arr=np.asarray(values,dtype=np.float32);assert keys==expected and arr.shape==(len(expected),3) and np.isfinite(arr).all()
    return arr


def install_features(group,feature_dir):
    base=D/'inputs'/group['input_id']/'base_features'
    for name,digest in group['base_feature_sha256'].items():assert sha(base/name)==digest
    if feature_dir.exists():shutil.rmtree(feature_dir)
    shutil.copytree(base,feature_dir)
    idx=read_idx(feature_dir);assert [float(idx[k][2]) for k in ('meta/dt','meta/is_dynamics_conditioned','meta/propagation_steps','meta/mode')]==[70000,1,1,1]
    atom_meta=json.loads((feature_dir/'confidence.template.json').read_text())['atoms'];expected=[(a[1],a[2],a[4],a[3]) for a in atom_meta];assert len(expected)==group['atoms']
    return idx,expected


def write_coordinates(feature,idx,xyz,padded):
    x0,cond=conditioning(xyz,padded);proof={}
    # Single feature directory is private to this resident worker. The previous .done barrier is written after M.unload.
    with (feature/'model.bin').open('r+b') as file:
        for key,arr in [('x0',x0),('coords_cond',cond)]:
            offset,count=map(int,idx[key][2:]);assert arr.size==count;payload=arr.tobytes();file.seek(offset*4);file.write(payload);file.flush();file.seek(offset*4);assert file.read(len(payload))==payload;proof[key+'_sha256']=hashlib.sha256(payload).hexdigest()
    assert np.array_equal(x0[:len(xyz)],xyz) and np.isfinite(cond).all()
    return proof


def persist_pose(path,arr,record):
    target=path.with_suffix('.npy');temp=target.with_suffix('.tmp')
    with temp.open('wb') as f:np.save(f,arr,allow_pickle=False);f.flush();os.fsync(f.fileno())
    temp.replace(target);assert np.array_equal(np.load(target,allow_pickle=False),arr)
    record['coordinates_file']=str(target.relative_to(D));record['coordinates_sha256']=sha(target);record['coordinate_units']='angstrom';record['status']='complete'
    atomic(path.with_suffix('.json'),record)


def worker(card):
    manifest,manifest_sha=frozen();state=h.readstate();record=state['cards'][str(card)];directory=h.OUTPUT/f'gpu{card}';directory.mkdir();serve=directory/'serve';serve.mkdir();scratch=directory/'scratch';scratch.mkdir();feature=directory/'features';progress=directory/'progress.json'
    env=h.worker_env(record);env.update(TMPDIR=str(directory/'tmp'),CUDA_CACHE_PATH=str(directory/'cuda-cache'));Path(env['TMPDIR']).mkdir();Path(env['CUDA_CACHE_PATH']).mkdir()
    cmd=[str(NATIVE/'source/cf-bioemu2'),str(serve),f'--weights={WEIGHTS}',f'--serve={serve}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    p=None;group=None;pose=None;completed=0;groups_done=[];began=time.monotonic();total_inference=0.;total_expected=0.;native_hits=0;native_misses=0
    def publish(status,group=None,group_done=0,group_started=None):
        atomic(progress,{'card':card,'status':status,'completed':completed,'groups_done':groups_done,'current_input':group['input_id'] if group else None,'current_tokens':group['tokens'] if group else None,'current_completed':group_done,'current_group_elapsed_seconds':time.monotonic()-group_started if group_started else 0.,'wall_seconds':time.monotonic()-began,'inference_seconds':total_inference,'expected_completed_seconds':total_expected,'native_hits':native_hits,'native_misses':native_misses,'native_pid':p.pid if p else None,'manifest_sha256':manifest_sha})
    try:
        with (directory/'worker.log').open('wb') as log:p=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=NATIVE/'source')
        atomic(directory/'native_pid.json',{'pid':p.pid,'command':cmd})
        wait_for(lambda:'bioemu2: serving ' in (directory/'worker.log').read_text(),p,180);publish('ready');h.log(f'GPU {card} native resident worker ready')
        groups=sorted(manifest['inputs'],key=lambda e:(-e['estimated_seconds'],e['input_id']))
        while (group:=claim(card,groups)) is not None:
            group_started=time.monotonic();ident=group['input_id'];read_dir=D/'inputs'/ident;out_dir=D/'endpoints'/ident;out_dir.mkdir(parents=True);idx,expected=install_features(group,feature);assert sha(read_dir/'start_xyz_angstrom.npy')==group['source_coordinate_array_sha256'];starts=np.load(read_dir/'start_xyz_angstrom.npy',mmap_mode='r');assert starts.shape==(450,group['atoms'],3)
            publish('running',group,0,group_started);h.log(f'GPU {card}: {ident}, {group["tokens"]} tokens, 450 poses')
            for i,pose in enumerate(group['poses']):
                pose_start=time.monotonic();proof=write_coordinates(feature,idx,starts[i],group['padded_atoms']);job_id=f'{group["cohort_index"]:02d}-{i:03d}';name=f's{pose["seed"]}-p{pose["sample"]:02d}';endpoint=scratch/'endpoint.pdb';assert not any(scratch.iterdir());job=serve/f'{job_id}.job';tmp=job.with_suffix('.tmp');tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={pose["rng_seed"]}\n');tmp.replace(job)
                done=serve/f'{job_id}.done';wait_for(done.exists,p,240);native_end=time.monotonic();log=serve/f'{job_id}.log';content=log.read_text();assert done.read_text().strip()=='0',content[-2000:]
                cache=re.search(r'trunk cache (hit|miss) \(hits=(\d+), misses=(\d+)\)',content);assert cache and (cache.group(1)=='hit')==(i>0),content[-2000:];native_hits=int(cache.group(2));native_misses=int(cache.group(3))
                sampler=re.search(r'sampler ([\d.]+) ms \((\d+) sample\(s\), (\d+) steps\)',content);assert sampler and sampler.groups()[1:]==('1','200');assert sorted(x.name for x in scratch.glob('*.pdb'))==['endpoint.pdb']
                arr=endpoint_pdb(endpoint,expected);times={key:float(m.group(1))/1000 for key in ('inputs','trunk','static context','sampler','trunk cache store','trunk cache restore') if (m:=re.search(r'^'+key+r' ([\d.]+) ms',content,re.M))};assert ('trunk' in times)==(i==0)
                memory=re.search(r'memory\s+sampler\s+([\d.]+) GB in use',content);assert memory
                metric={'manifest_sha256':manifest_sha,'input_id':ident,'card':card,'pose_index':i,'seed':pose['seed'],'sample':pose['sample'],'rng_seed':pose['rng_seed'],'source_archive':pose['archive'],'source_member':pose['member'],'source_sha256':pose['source_sha256'],'archive_sha256':pose['archive_sha256'],'conditioning':proof,'native_endpoint_pdb_sha256':sha(endpoint),'native_log':str(log.relative_to(D)),'native_log_sha256':sha(log),'native_wall_seconds':native_end-pose_start,'phase_seconds':times,'native_sampler_memory_gb':float(memory.group(1)),'cache':cache.group(1),'lag_ns':70,'replicas':1,'steps':200}
                persist_pose(out_dir/name,arr,metric);completed+=1;total_inference+=time.monotonic()-pose_start;total_expected+=group['estimated_seconds']/450
                # Only this private scratch directory contains transient per-pose native confidence output.
                for file in scratch.iterdir():assert file.is_file();file.unlink()
                if (i+1)%10==0 or i==0:publish('running',group,i+1,group_started)
                if (i+1)%100==0:h.log(f'GPU {card}: {ident} {i+1}/450; worker total {completed}')
            del starts;groups_done.append(ident);atomic(out_dir/'complete.json',{'input_id':ident,'count':450,'cache_miss':1,'cache_hits':449,'wall_seconds':time.monotonic()-group_started,'card':card,'manifest_sha256':manifest_sha});publish('group_complete',group,450,group_started);h.log(f'GPU {card}: complete {ident} in {time.monotonic()-group_started:.1f}s')
        (serve/'quit.job').write_text('quit\n');p.wait(30);assert p.returncode==0;assert len(re.findall(r'weights up in ',(directory/'worker.log').read_text()))==1;assert native_hits==completed-len(groups_done) and native_misses==len(groups_done);publish('complete')
    except BaseException as exc:
        failure={'card':card,'input_id':group['input_id'] if group else None,'seed':pose['seed'] if pose else None,'sample':pose['sample'] if pose else None,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(),'time':time.time()};atomic(directory/'failure.json',failure);publish('failed',group);raise
    finally:
        if p and p.poll() is None:
            p.terminate()
            try:p.wait(10)
            except sp.TimeoutExpired:p.kill();p.wait(10)


def worker_pid_allowed(pid,process):
    if pid==process.pid:return True
    proc=h.proc(pid)
    return proc and proc['ppid']==process.pid and proc['cmd'] and Path(proc['cmd'][0])==NATIVE/'source/cf-bioemu2'


def progress_snapshot(manifest,started):
    stats={}
    for card in CARDS:
        p=h.OUTPUT/f'gpu{card}/progress.json'
        if p.exists():stats[str(card)]=json.loads(p.read_text())
    done=sum(v['completed'] for v in stats.values());elapsed=time.time()-started
    expected_done=sum(v['expected_completed_seconds'] for v in stats.values());actual=sum(v['inference_seconds'] for v in stats.values());ratio=actual/expected_done if expected_done else 1.
    completed_groups={g for v in stats.values() for g in v['groups_done']};active_groups={v['current_input']:v for v in stats.values() if v.get('current_input') and v['status']=='running'};remaining={}
    for group in manifest['inputs']:
        ident=group['input_id']
        if ident in completed_groups:continue
        if ident in active_groups:
            q=active_groups[ident];n=q['current_completed'];estimate=group['estimated_seconds']*ratio;rate=q['current_group_elapsed_seconds']/n if n>=50 else estimate/450;remaining[ident]=rate*(450-n)
        else:remaining[ident]=group['estimated_seconds']*ratio
    # A dynamic whole-group schedule can finish only as fast as the longest remaining group.
    left=max(sum(remaining.values())/3,max(remaining.values(),default=0.));snapshot={'completed':done,'total':22500,'groups_completed':len(completed_groups),'elapsed_seconds':elapsed,'remaining_seconds_estimate':left,'observed_pose_rate_per_hour':done*3600/elapsed if elapsed else 0.,'cards':stats,'time':time.time()};atomic(h.OUTPUT/'progress.json',snapshot);return snapshot


def resume_finished_card(card,state):
    record=state['cards'][str(card)];current=h.identity(record)
    if current and current['state']=='T':
        assert h.gpu_status()[card]['pids']=={record['holder_pid']}
        os.kill(record['worker_pid'],signal.SIGCONT);record['resumed_at']=time.time();h.atomic(h.STATE,state);h.log(f'GPU {card} all assigned work complete; folding parent resumed')


def main():
    assert not h.STATE.exists();manifest,checksum=frozen();assert sha(WEIGHTS/'bioemu2.int8.bin.zst')==manifest['weights_sha256'];assert h.active(h.UNIT) and h.active('bioemu2-native33-fallback.timer')
    assert quota_headroom()>100e9+manifest['estimated_endpoint_array_bytes_uncompressed']*1.3+2e9;guard(None)
    state={'before':h.snapshot(),'cards':{},'restored':False,'status':'starting','manifest_sha256':checksum};h.atomic(h.STATE,state);processes={};returned=set();time_start=None
    try:
        for card in CARDS:h.pause_card(card,state)
        state['status']='running';state['benchmark_started_at']=time.time();h.atomic(h.STATE,state);time_start=state['benchmark_started_at'];(D/'endpoints').mkdir()
        for card in CARDS:
            with (h.OUTPUT/f'gpu{card}.log').open('wb') as f:processes[card]=sp.Popen([sys.executable,'-B','-u',__file__,'worker',str(card)],stdout=f,stderr=sp.STDOUT,start_new_session=True)
        last_progress=0;last_quota=0;previous=None
        with (h.OUTPUT/'telemetry.jsonl').open('a') as telemetry:
            while any(p.poll() is None for p in processes.values()):
                previous,metric=guard(previous);now=time.time();g=h.gpu_status();selected={}
                if now-last_quota>=60:headroom=quota_headroom();assert headroom>100e9,headroom;last_quota=now
                for card,p in processes.items():
                    if p.poll() not in (None,0):raise RuntimeError(f'GPU {card} worker failed with return code {p.returncode}')
                    if card in returned:continue
                    if p.poll()==0:
                        resume_finished_card(card,state);returned.add(card);continue
                    allowed={h.CARDS[card]}|{pid for pid in g[card]['pids'] if worker_pid_allowed(pid,p)}
                    assert g[card]['pids']<=allowed,(card,g[card]);assert g[card]['memory_mib']<94000,(card,g[card]);selected[str(card)]={'memory_mib':g[card]['memory_mib'],'utilization':g[card]['utilization'],'pids':sorted(g[card]['pids'])}
                assert h.active(h.UNIT),'Folding service unexpectedly inactive during pause'
                telemetry.write(json.dumps(dict(metric,time=now,quota_headroom_bytes=headroom,gpus=selected))+'\n');telemetry.flush()
                if now-last_progress>=30:
                    status=progress_snapshot(manifest,time_start);h.log(f'{status["completed"]}/22500 endpoints, {status["groups_completed"]}/50 complexes; ETA {status["remaining_seconds_estimate"]/3600:.2f} hours');last_progress=now
                time.sleep(2)
        assert all(p.returncode==0 for p in processes.values());status=progress_snapshot(manifest,time_start);assert status['completed']==22500 and status['groups_completed']==50
        state['status']='completed';state['benchmark_ended_at']=time.time()
    except BaseException as exc:
        state['status']='failed';state['failure']=f'{type(exc).__name__}: {exc}';state['benchmark_ended_at']=time.time();raise
    finally:
        # Stop all sampling processes before waking any folding parent. No retry or substitution once frozen.
        for p in processes.values():
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in processes.values():h.stop_process(p)
        if time_start:progress_snapshot(manifest,time_start)
        h.atomic(h.STATE,state);h.restore()


def on_term(*_):raise SystemExit('Interrupted by operator or service watchdog')

if __name__=='__main__':
    signal.signal(signal.SIGTERM,on_term);p=argparse.ArgumentParser();p.add_argument('action',choices=['check','run','worker','restore','fallback']);p.add_argument('card',type=int,nargs='?');a=p.parse_args()
    if a.action=='check':
        m,checksum=frozen();print(json.dumps({'manifest_sha256':checksum,'inputs':len(m['inputs']),'poses':m['poses'],'estimated_wall_seconds':m['estimated_wall_seconds'],'headroom':quota_headroom()}))
    elif a.action=='run':main()
    elif a.action=='worker':worker(a.card)
    elif a.action=='restore':h.restore()
    elif a.action=='fallback':h.fallback()
