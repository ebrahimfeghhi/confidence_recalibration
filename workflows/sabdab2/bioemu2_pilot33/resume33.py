"""Validate the large-token bias cache against one saved endpoint and resume exactly the unfinished frozen poses."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time
import traceback

import numpy as np
import run33 as base
from prepare33 import D,F,NATIVE,WEIGHTS,sha,atomic,read_idx
h=base.h;h.PILOT='bioemu2-native33-resume.service';CARDS=base.CARDS
OPT=D/'optimized/source';ORIGINAL=NATIVE


def existing(group,verify=False):
    out=D/'endpoints'/group['input_id'];done={}
    for i,pose in enumerate(group['poses']):
        path=out/f's{pose["seed"]}-p{pose["sample"]:02d}.json'
        if path.exists():
            record=json.loads(path.read_text());assert record['status']=='complete' and record['source_sha256']==pose['source_sha256'] and record['rng_seed']==pose['rng_seed']
            if verify:assert sha(path.with_suffix('.npy'))==record['coordinates_sha256']
            done[i]=record
    return done


def resume_claim(card,groups):
    path=h.OUTPUT/'resume_claims.json'
    with (h.OUTPUT/'claims.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);claimed=json.loads(path.read_text()) if path.exists() else {}
        for group in groups:
            ident=group['input_id']
            if ident not in claimed and not (D/'endpoints'/ident/'complete.json').exists():
                if len(existing(group))==450:continue
                claimed[ident]={'card':card,'claimed_at':time.time()};atomic(path,claimed);return group
    return None


def validate(record,manifest):
    # One separately authorized numerical/speed check on the largest already-completed input, same coordinates and RNG.
    group=max(manifest['inputs'],key=lambda e:e['tokens']);saved=existing(group,True);i=next(i for i in sorted(saved) if i>=1);pose=group['poses'][i];prior=saved[i];root=h.OUTPUT/'optimization_validation';root.mkdir();feature=root/'features';idx,expected=base.install_features(group,feature);start=np.load(D/'inputs'/group['input_id']/'start_xyz_angstrom.npy',mmap_mode='r')[i];proof=base.write_coordinates(feature,idx,start,group['padded_atoms']);assert proof==prior['conditioning'];path=root/'endpoint.pdb';log=root/'native.log'
    cmd=[str(OPT/'cf-bioemu2'),str(feature),f'--weights={WEIGHTS}',f'--out={path}','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0',f'--seed={pose["rng_seed"]}','--no-fp8','--mem']
    env=h.worker_env(record);env.update(TMPDIR=str(root/'tmp'),CUDA_CACHE_PATH=str(root/'cuda-cache'));Path(env['TMPDIR']).mkdir();Path(env['CUDA_CACHE_PATH']).mkdir();p=None;peak=0;previous=None;started=time.monotonic();result={'input_id':group['input_id'],'tokens':group['tokens'],'pose_index':i,'source_sha256':pose['source_sha256'],'rng_seed':pose['rng_seed'],'reference_coordinates_sha256':prior['coordinates_sha256'],'original_sampler_seconds':prior['phase_seconds']['sampler'],'optimized_binary_sha256':sha(OPT/'cf-bioemu2'),'patch_sha256':sha(D/'optimized/large-tbias.patch'),'comparison_endpoint_count':1,'command':cmd}
    try:
        with log.open('wb') as f:p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,env=env,cwd=OPT,start_new_session=True)
        while p.poll() is None:
            previous,_=base.guard(previous);g=h.gpu_status()[record['card']];assert g['pids']<={record['holder_pid'],p.pid};peak=max(peak,g['memory_mib']);assert peak<94000
            if time.monotonic()-started>180:raise RuntimeError('Optimization parity check timeout')
            time.sleep(.25)
        assert p.returncode==0;content=log.read_text();match=re.search(r'sampler ([\d.]+) ms \((\d+) sample\(s\), (\d+) steps\)',content);assert match and match.groups()[1:]==('1','200') and 'large token-bias cache enabled' in content
        xyz=base.endpoint_pdb(path,expected);ref=np.load(D/prior['coordinates_file'],allow_pickle=False);delta=xyz.astype(np.float64)-ref.astype(np.float64);sampler=float(match.group(1))/1000;native=re.search(r'memory\s+sampler\s+([\d.]+) GB in use',content);assert native
        rmsd=float(np.sqrt(np.mean(np.sum(delta**2,axis=1))));maximum=float(np.sqrt(np.max(np.sum(delta**2,axis=1))));result.update(optimized_sampler_seconds=sampler,optimized_wall_seconds=time.monotonic()-started,anchor_rmsd_angstrom=rmsd,max_atom_deviation_angstrom=maximum,max_coordinate_deviation_angstrom=float(np.max(np.abs(delta))),endpoint_pdb_sha256=sha(path),native_sampler_memory_gb=float(native.group(1)),peak_card_memory_mib=peak,speedup=prior['phase_seconds']['sampler']/sampler)
        assert rmsd<=.02 and maximum<=.10 and result['speedup']>=1.2,(rmsd,maximum,result['speedup']);result['accepted']=True;backend=OPT
    except BaseException as exc:
        result.update(accepted=False,reason=f'{type(exc).__name__}: {exc}',peak_card_memory_mib=peak);backend=ORIGINAL
        # A deliberate cancellation is still a cancellation, not a permit to launch more work.
        if isinstance(exc,(SystemExit,KeyboardInterrupt)):atomic(root/'validation.json',result);raise
    finally:
        if p: h.stop_process(p)
    atomic(root/'validation.json',result);print(json.dumps(result,indent=2),flush=True);return backend


def worker(card,backend):
    manifest,manifest_sha=base.frozen();state=h.readstate();record=state['cards'][str(card)];directory=h.OUTPUT/f'resumed-gpu{card}';directory.mkdir();serve=directory/'serve';serve.mkdir();scratch=directory/'scratch';scratch.mkdir();feature=directory/'features';progress=directory/'progress.json';binary=backend/'cf-bioemu2';binary_sha=sha(binary);variant='large_token_bias_cache' if backend==OPT else 'original32'
    env=h.worker_env(record);env.update(TMPDIR=str(directory/'tmp'),CUDA_CACHE_PATH=str(directory/'cuda-cache'));Path(env['TMPDIR']).mkdir();Path(env['CUDA_CACHE_PATH']).mkdir()
    cmd=[str(binary),str(serve),f'--weights={WEIGHTS}',f'--serve={serve}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    p=None;group=None;pose=None;completed=0;groups_done=[];began=time.monotonic();total_inference=0.;native_hits=0;native_misses=0
    def publish(status,group=None,group_done=0,group_started=None):
        atomic(progress,{'card':card,'status':status,'completed':completed,'groups_done':groups_done,'current_input':group['input_id'] if group else None,'current_tokens':group['tokens'] if group else None,'current_completed':group_done,'current_group_elapsed_seconds':time.monotonic()-group_started if group_started else 0.,'wall_seconds':time.monotonic()-began,'inference_seconds':total_inference,'native_hits':native_hits,'native_misses':native_misses,'native_pid':p.pid if p else None,'manifest_sha256':manifest_sha,'backend':variant})
    try:
        with (directory/'worker.log').open('wb') as f:p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,env=env,cwd=backend)
        atomic(directory/'native_pid.json',{'pid':p.pid,'command':cmd});base.wait_for(lambda:'bioemu2: serving ' in (directory/'worker.log').read_text(),p,180);publish('ready');h.log(f'GPU {card}: resumed {variant} resident worker ready')
        groups=sorted(manifest['inputs'],key=lambda g:(-g['estimated_seconds']*(450-len(existing(g)))/450,g['input_id']))
        while (group:=resume_claim(card,groups)) is not None:
            group_started=time.monotonic();ident=group['input_id'];read_dir=D/'inputs'/ident;out_dir=D/'endpoints'/ident;out_dir.mkdir(parents=True,exist_ok=True);previous=existing(group,True);pending=[i for i in range(450) if i not in previous];assert pending;first=pending[0]
            idx,expected=base.install_features(group,feature);assert sha(read_dir/'start_xyz_angstrom.npy')==group['source_coordinate_array_sha256'];starts=np.load(read_dir/'start_xyz_angstrom.npy',mmap_mode='r');assert starts.shape==(450,group['atoms'],3)
            publish('running',group,len(previous),group_started);h.log(f'GPU {card}: {ident}, {group["tokens"]} tokens, {len(pending)} remaining of 450')
            for n,i in enumerate(pending,1):
                pose=group['poses'][i];pose_start=time.monotonic();proof=base.write_coordinates(feature,idx,starts[i],group['padded_atoms']);job_id=f'{group["cohort_index"]:02d}-{i:03d}';name=f's{pose["seed"]}-p{pose["sample"]:02d}';assert not (out_dir/f'{name}.json').exists();endpoint=scratch/'endpoint.pdb';assert not any(scratch.iterdir());job=serve/f'{job_id}.job';tmp=job.with_suffix('.tmp');tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={pose["rng_seed"]}\n');tmp.replace(job)
                done=serve/f'{job_id}.done';base.wait_for(done.exists,p,240);native_end=time.monotonic();log=serve/f'{job_id}.log';content=log.read_text();assert done.read_text().strip()=='0',content[-2000:];cache=re.search(r'trunk cache (hit|miss) \(hits=(\d+), misses=(\d+)\)',content);assert cache and (cache.group(1)=='hit')==(i!=first),content[-2000:];native_hits=int(cache.group(2));native_misses=int(cache.group(3))
                sampler=re.search(r'sampler ([\d.]+) ms \((\d+) sample\(s\), (\d+) steps\)',content);assert sampler and sampler.groups()[1:]==('1','200');assert sorted(x.name for x in scratch.glob('*.pdb'))==['endpoint.pdb']
                arr=base.endpoint_pdb(endpoint,expected);times={key:float(m.group(1))/1000 for key in ('inputs','trunk','static context','sampler','trunk cache store','trunk cache restore') if (m:=re.search(r'^'+key+r' ([\d.]+) ms',content,re.M))};assert ('trunk' in times)==(i==first);memory=re.search(r'memory\s+sampler\s+([\d.]+) GB in use',content);assert memory
                metric={'manifest_sha256':manifest_sha,'input_id':ident,'card':card,'pose_index':i,'seed':pose['seed'],'sample':pose['sample'],'rng_seed':pose['rng_seed'],'source_archive':pose['archive'],'source_member':pose['member'],'source_sha256':pose['source_sha256'],'archive_sha256':pose['archive_sha256'],'conditioning':proof,'native_endpoint_pdb_sha256':sha(endpoint),'native_log':str(log.relative_to(D)),'native_log_sha256':sha(log),'native_wall_seconds':native_end-pose_start,'phase_seconds':times,'native_sampler_memory_gb':float(memory.group(1)),'cache':cache.group(1),'lag_ns':70,'replicas':1,'steps':200,'backend':variant,'native_binary_sha256':binary_sha,'large_token_bias_cached':'large token-bias cache enabled' in content}
                base.persist_pose(out_dir/name,arr,metric);completed+=1;total_inference+=time.monotonic()-pose_start
                for file in scratch.iterdir():assert file.is_file();file.unlink()
                if n%10==0 or n==1:publish('running',group,len(previous)+n,group_started)
                if (len(previous)+n)%100==0:h.log(f'GPU {card}: {ident} {len(previous)+n}/450; resumed total {completed}')
            del starts;verify=existing(group);assert len(verify)==450;groups_done.append(ident);atomic(out_dir/'complete.json',{'input_id':ident,'count':450,'cache_miss':sum(r['cache']=='miss' for r in verify.values()),'cache_hits':sum(r['cache']=='hit' for r in verify.values()),'wall_seconds':time.monotonic()-group_started+sum(r['native_wall_seconds'] for r in previous.values()),'resumed_segment_wall_seconds':time.monotonic()-group_started,'card':card,'manifest_sha256':manifest_sha});publish('group_complete',group,450,group_started);h.log(f'GPU {card}: complete {ident} in {time.monotonic()-group_started:.1f}s resumed')
        (serve/'quit.job').write_text('quit\n');p.wait(30);assert p.returncode==0;assert len(re.findall(r'weights up in ',(directory/'worker.log').read_text()))==1;assert native_hits==completed-len(groups_done) and native_misses==len(groups_done);publish('complete')
    except BaseException as exc:
        atomic(directory/'failure.json',{'card':card,'input_id':group['input_id'] if group else None,'seed':pose['seed'] if pose else None,'sample':pose['sample'] if pose else None,'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc(),'time':time.time()});publish('failed',group);raise
    finally:
        if p and p.poll() is None:
            p.terminate()
            try:p.wait(10)
            except sp.TimeoutExpired:p.kill();p.wait(10)


def main():
    assert not h.STATE.exists() and (h.OUTPUT/'handoff.phase1.json').exists();manifest,checksum=base.frozen();assert json.loads((h.OUTPUT/'handoff.phase1.json').read_text())['restored'];assert h.active(h.UNIT) and h.active('bioemu2-native33-resume-fallback.timer');base.guard(None);assert base.quota_headroom()>100e9
    state={'before':h.snapshot(),'cards':{},'restored':False,'status':'starting','manifest_sha256':checksum,'transition_from':'handoff.phase1.json'};h.atomic(h.STATE,state);processes={};returned=set();time_start=None
    try:
        record=h.pause_card(3,state);backend=validate(record,manifest);state['backend']=str(backend);h.atomic(h.STATE,state)
        # The validated largest input fits; if parity or speed failed, resume with the original backend automatically.
        for card in (4,7):h.pause_card(card,state)
        state['status']='running';state['benchmark_started_at']=time.time();h.atomic(h.STATE,state);time_start=state['benchmark_started_at'];h.log(f'Resuming pending poses using {backend}')
        for card in CARDS:
            with (h.OUTPUT/f'resumed-gpu{card}.log').open('wb') as f:processes[card]=sp.Popen([sys.executable,'-B','-u',__file__,'worker',str(card),'--backend',str(backend)],stdout=f,stderr=sp.STDOUT,start_new_session=True)
        previous=None;last_quota=0;last_progress=0
        with (h.OUTPUT/'telemetry.jsonl').open('a') as telemetry:
            while any(p.poll() is None for p in processes.values()):
                previous,metric=base.guard(previous);now=time.time();g=h.gpu_status();selected={}
                if now-last_quota>=60:headroom=base.quota_headroom();assert headroom>100e9;last_quota=now
                for card,p in processes.items():
                    if p.poll() not in (None,0):raise RuntimeError(f'GPU {card} resumed worker exited {p.returncode}')
                    if card in returned:continue
                    if p.poll()==0:base.resume_finished_card(card,state);returned.add(card);continue
                    expected={h.CARDS[card]}
                    for pid in g[card]['pids']-expected:
                        proc=h.proc(pid);assert proc and proc['ppid']==p.pid and Path(proc['cmd'][0])==backend/'cf-bioemu2',(card,pid);expected.add(pid)
                    assert g[card]['pids']<=expected and g[card]['memory_mib']<94000,(card,g[card]);selected[str(card)]={'memory_mib':g[card]['memory_mib'],'utilization':g[card]['utilization'],'pids':sorted(g[card]['pids'])}
                assert h.active(h.UNIT),'Folding service unexpectedly inactive'
                telemetry.write(json.dumps(dict(metric,time=now,quota_headroom_bytes=headroom,gpus=selected,segment='resumed'))+'\n');telemetry.flush()
                if now-last_progress>=30:
                    count=sum(1 for _ in (D/'endpoints').glob('*/s*-p*.json'));groups=sum(1 for _ in (D/'endpoints').glob('*/complete.json'));atomic(h.OUTPUT/'progress.json',{'completed':count,'total':22500,'groups_completed':groups,'time':now,'segment':'resumed'});h.log(f'{count}/22500 endpoints, {groups}/50 groups');last_progress=now
                time.sleep(2)
        assert all(p.returncode==0 for p in processes.values());assert sum(1 for _ in (D/'endpoints').glob('*/s*-p*.json'))==22500 and sum(1 for _ in (D/'endpoints').glob('*/complete.json'))==50
        state['status']='completed';state['benchmark_ended_at']=time.time()
    except BaseException as exc:
        state['status']='failed';state['failure']=f'{type(exc).__name__}: {exc}';state['benchmark_ended_at']=time.time();raise
    finally:
        for p in processes.values():
            if p.poll() is None:
                try:os.killpg(p.pid,signal.SIGTERM)
                except ProcessLookupError:pass
        for p in processes.values():h.stop_process(p)
        h.atomic(h.STATE,state);h.restore()

if __name__=='__main__':
    signal.signal(signal.SIGTERM,base.on_term);parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','worker','restore','fallback']);parser.add_argument('card',type=int,nargs='?');parser.add_argument('--backend',type=Path);a=parser.parse_args()
    if a.action=='run':main()
    elif a.action=='worker':worker(a.card,a.backend)
    elif a.action=='restore':h.restore()
    elif a.action=='fallback':h.fallback()
