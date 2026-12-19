"""Drain the three original native workers at their exact in-flight endpoint boundary."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import time
import hashlib
import numpy as np
import run33 as base
from prepare33 import D,atomic,sha,conditioning,read_idx
h=base.h


def harvest(card,group,index,serve,feature,scratch):
    pose=group['poses'][index];job_id=f'{group["cohort_index"]:02d}-{index:03d}';out=D/'endpoints'/group['input_id'];name=f's{pose["seed"]}-p{pose["sample"]:02d}';meta=out/f'{name}.json'
    if meta.exists():
        row=json.loads(meta.read_text());assert row['status']=='complete';assert sha(out/f'{name}.npy')==row['coordinates_sha256'];return None
    done=serve/f'{job_id}.done';deadline=time.monotonic()+250
    while not done.exists():
        if time.monotonic()>deadline:raise RuntimeError(f'GPU {card}: pending job {job_id} did not drain')
        time.sleep(.2)
    log=serve/f'{job_id}.log';content=log.read_text();assert done.read_text().strip()=='0',content[-2000:]
    sampler=re.search(r'sampler ([\d.]+) ms \((\d+) sample\(s\), (\d+) steps\)',content);assert sampler and sampler.groups()[1:]==('1','200');cache=re.search(r'trunk cache (hit|miss) \(hits=(\d+), misses=(\d+)\)',content);assert cache and (cache.group(1)=='hit')==(index>0)
    endpoint=scratch/'endpoint.pdb';atoms=json.loads((feature/'confidence.template.json').read_text())['atoms'];expected=[(a[1],a[2],a[4],a[3]) for a in atoms];arr=base.endpoint_pdb(endpoint,expected);idx=read_idx(feature);xyz=np.load(D/'inputs'/group['input_id']/'start_xyz_angstrom.npy',mmap_mode='r')[index];x0,cond=conditioning(xyz,group['padded_atoms']);proof={}
    with (feature/'model.bin').open('rb') as f:
        for key,value in [('x0',x0),('coords_cond',cond)]:
            off,n=map(int,idx[key][2:]);f.seek(off*4);b=f.read(n*4);assert b==value.tobytes();proof[key+'_sha256']=hashlib.sha256(b).hexdigest()
    times={key:float(m.group(1))/1000 for key in ('inputs','trunk','static context','sampler','trunk cache store','trunk cache restore') if (m:=re.search(r'^'+key+r' ([\d.]+) ms',content,re.M))};memory=re.search(r'memory\s+sampler\s+([\d.]+) GB in use',content);assert memory
    rec={'manifest_sha256':(D/'manifest.sha256').read_text().strip(),'input_id':group['input_id'],'card':card,'pose_index':index,'seed':pose['seed'],'sample':pose['sample'],'rng_seed':pose['rng_seed'],'source_archive':pose['archive'],'source_member':pose['member'],'source_sha256':pose['source_sha256'],'archive_sha256':pose['archive_sha256'],'conditioning':proof,'native_endpoint_pdb_sha256':sha(endpoint),'native_log':str(log.relative_to(D)),'native_log_sha256':sha(log),'native_wall_seconds':sum(times.values()),'wall_measurement':'sum of logged synchronized phases; drained at transition','phase_seconds':times,'native_sampler_memory_gb':float(memory.group(1)),'cache':cache.group(1),'lag_ns':70,'replicas':1,'steps':200,'transition_harvested':True}
    base.persist_pose(out/name,arr,rec);return {'card':card,'input_id':group['input_id'],'pose_index':index,'record':str(meta)}


def main():
    m,_=base.frozen();groups={e['cohort_index']:e for e in m['inputs']};assert h.active(h.PILOT)
    # Disable only the analysis and progress services while the original benchmark is deliberately stopped.
    sp.run(['systemctl','--user','stop','bioemu2-native33-postprocess.service','bioemu2-native33-report.service'],check=True)
    parent=int(h.command('systemctl','--user','show',h.PILOT,'-p','MainPID','--value'));paused=[];audit=[]
    try:
        for card in base.CARDS:
            directory=h.OUTPUT/f'gpu{card}';native=json.loads((directory/'native_pid.json').read_text())['pid'];proc=h.proc(native);assert proc and proc['cmd'][0]==str(base.NATIVE/'source/cf-bioemu2');worker=h.proc(proc['ppid']);assert worker and worker['ppid']==parent and 'worker' in worker['cmd'];os.kill(proc['ppid'],signal.SIGSTOP);paused.append((card,proc['ppid'],native));print(f'GPU {card} dispatch paused (worker {proc["ppid"]}, native {native})',flush=True)
        for card,worker,native in paused:
            assert h.proc(worker)['state']=='T';directory=h.OUTPUT/f'gpu{card}';serve=directory/'serve';feature=directory/'features';scratch=directory/'scratch'
            submitted={p.stem for suffix in ('*.log','*.done','*.job') for p in serve.glob(suffix) if re.fullmatch(r'\d{2}-\d{3}',p.stem)};pending=[]
            for job in sorted(submitted):
                index,i=map(int,job.split('-'));g=groups[index];pose=g['poses'][i];meta=D/'endpoints'/g['input_id']/f's{pose["seed"]}-p{pose["sample"]:02d}.json'
                if not meta.exists():pending.append((g,i))
            assert len(pending)<=1,(card,pending)
            for g,i in pending:
                recovered=harvest(card,g,i,serve,feature,scratch)
                if recovered:audit.append(recovered);print('Harvested',recovered,flush=True)
            # Native serve loop has no pending endpoints after the parent is frozen and the .done barrier read.
            (serve/'quit.job').write_text('quit\n')
        deadline=time.monotonic()+45
        while any(h.proc(n) and h.proc(n)['state']!='Z' for _,_,n in paused):
            assert time.monotonic()<deadline,'Native workers did not exit';time.sleep(.2)
        for card,worker,native in paused:assert h.gpu_status()[card]['pids']=={h.CARDS[card]},h.gpu_status()[card]
        a={'status':'native_workers_drained','approved_optimization':'cache exact per-layer token biases above 1024 when memory permits','drained_records':audit,'completed_before_switch':sum(1 for _ in (D/'endpoints').glob('*/s*-p*.json')),'time':time.time()};atomic(h.OUTPUT/'switch.json',a)
    except BaseException:
        # On an unexpected drain failure restore old dispatch rather than leaving a paused parent unowned.
        for _,worker,_ in paused:
            if h.proc(worker):os.kill(worker,signal.SIGCONT)
        raise
    # The native workers have exited with no partial GPU work; the original service's independent cleanup restores folding.
    sp.run(['systemctl','--user','stop',h.PILOT],check=False,timeout=250)
    state=h.readstate();assert state['restored'] and not h.active(h.PILOT),state
    h.STATE.replace(h.OUTPUT/'handoff.phase1.json');a=base.json.loads((h.OUTPUT/'switch.json').read_text());a['status']='folding_restored_before_optimized_validation';a['phase1_restoration']=state['restore_progress'];atomic(h.OUTPUT/'switch.json',a)
    sp.run(['systemctl','--user','stop','bioemu2-native33-fallback.timer'],check=False)
    print(json.dumps(a,indent=2),flush=True)

if __name__=='__main__':main()
