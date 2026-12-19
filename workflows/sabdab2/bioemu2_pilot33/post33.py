"""After GPU handoff restoration, run CPU checks, report and publish compact artifacts."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time
from collections import Counter

HOME=Path.home()
D=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/bioemu2-native-pilot33'
WORKTREE=HOME/'bioemu2-issue33-review'
CG=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')


def atomic(path,value):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');t.replace(path)


def run_cpu(executable,script):
    env=dict(os.environ);env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',MPLCONFIGDIR=str(D/'matplotlib-cache'))
    with (D/(script+'.log')).open('wb') as log:
        p=sp.Popen([str(executable),'-B','-u',str(D/script)],env=env,stdout=log,stderr=sp.STDOUT,start_new_session=True)
        previous=None
        try:
            while p.poll() is None:
                now=time.monotonic();ram=int((CG/'memory.current').read_text());cpu=int((CG/'cpu.stat').read_text().splitlines()[0].split()[1]);avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'));cores=(cpu-previous[1])/1e6/(now-previous[0]) if previous else 0;previous=(now,cpu)
                if not(ram<190e9 and avail>120e9 and cores<64):raise RuntimeError(f'CPU analysis resource guard: RAM {ram}, available {avail}, cores {cores}')
                time.sleep(5)
            assert p.returncode==0,f'{script} exited {p.returncode} (see log)'
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(15)
                except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(15)


def execution_summary():
    m=json.loads((D/'manifest.json').read_text());state=json.loads((D/'run/handoff.json').read_text());assert state['restored'];progress=json.loads((D/'run/progress.json').read_text()) if (D/'run/progress.json').exists() else {};groups=[];failures=[];counts=Counter();poses=0;peak_ram=0;peak_cpu=0.;peak_card={}
    for line in (D/'run/telemetry.jsonl').open() if (D/'run/telemetry.jsonl').exists() else []:
        v=json.loads(line);peak_ram=max(peak_ram,v['account_ram_bytes']);peak_cpu=max(peak_cpu,v['account_cores'])
        for k,g in v['gpus'].items():peak_card[k]=max(peak_card.get(k,0),g['memory_mib'])
    for g in m['inputs']:
        path=D/'endpoints'/g['input_id'];records=[json.loads(p.read_text()) for p in path.glob('s*-p*.json')] if path.exists() else [];assert len(records)==len({(p['seed'],p['sample']) for p in records});done=len(records);poses+=done;counts.update(p['cache'] for p in records)
        row={'input_id':g['input_id'],'tokens':g['tokens'],'stratum':g['stratum'],'completed':done,'not_completed':450-done,'hits':sum(p['cache']=='hit' for p in records),'misses':sum(p['cache']=='miss' for p in records),'native_sampler_memory_gb':max((p['native_sampler_memory_gb'] for p in records),default=None),'card':records[0]['card'] if records else None}
        if (path/'complete.json').exists():row['group_wall_seconds']=json.loads((path/'complete.json').read_text())['wall_seconds']
        groups.append(row)
    phase1_path=D/'run/handoff.phase1.json';phase1=json.loads(phase1_path.read_text()) if phase1_path.exists() else None
    for c in (3,4,7):
        p=D/'run'/(f'resumed-gpu{c}/failure.json' if phase1 else f'gpu{c}/failure.json')
        if p.exists():failures.append(json.loads(p.read_text()))
    elapsed=state.get('benchmark_ended_at',time.time())-state.get('benchmark_started_at',time.time()) if state.get('benchmark_started_at') else 0
    initial_elapsed=phase1.get('benchmark_ended_at',phase1.get('after',{}).get('time',0))-phase1.get('benchmark_started_at',0) if phase1 else 0
    full_elapsed=state.get('benchmark_ended_at',time.time())-phase1['benchmark_started_at'] if phase1 else elapsed
    validation_path=D/'run/optimization_validation/validation.json';validation=json.loads(validation_path.read_text()) if validation_path.exists() else None
    result={'status':state['status'],'failure':state.get('failure'),'worker_failures':failures,'completed':poses,'not_completed':22500-poses,'verified_manifest_sha256':(D/'manifest.sha256').read_text().strip(),'groups':groups,'cache_hits':counts['hit'],'cache_misses':counts['miss'],'worker_weight_loads':sum(p.read_text().count('weights up in ') for p in (D/'run').glob('*gpu*/worker.log')),'elapsed_seconds':full_elapsed,'initial_segment_seconds':initial_elapsed,'final_segment_seconds':elapsed,'optimization_validation':validation,'phase1_handoff':phase1,'aggregate_poses_per_hour':poses*3600/full_elapsed if full_elapsed>0 else 0,'peak_account_ram_bytes':peak_ram,'peak_account_cpu_cores':peak_cpu,'peak_card_memory_mib':peak_card,'disk_bytes':sum(p.stat().st_size for p in D.rglob('*') if p.is_file()),'endpoints_bytes':sum(p.stat().st_size for p in (D/'endpoints').rglob('*') if p.is_file()),'handoff':state}
    if state['status']=='completed':
        assert poses==22500 and counts['hit']+counts['miss']==22500 and 50<=counts['miss']<=53 and all(g['completed']==450 for g in groups) and result['worker_weight_loads']==(6 if phase1 else 3)
    atomic(D/'execution_summary.json',result);return result


def main():
    # This queue survives a disconnected chat. It cannot borrow a GPU; it waits for the independently managed handoff.
    while True:
        try:
            state=json.loads((D/'run/handoff.json').read_text())
            if state.get('restored') and state.get('status') in ('completed','failed'):break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(20)
    print('Folding restoration verified; starting CPU-only postprocessing',flush=True);result=execution_summary()
    if result['completed']:
        run_cpu(HOME/'bioemu2-issue24/env/bin/python','geometry33.py')
        run_cpu(HOME/'Protenix/.venv/bin/python','analyze33.py')
    print('CPU analysis finished; publishing compact results',flush=True)
    output=WORKTREE/'workflows/sabdab2/bioemu2_pilot33';shutil.copy2(D/'execution_summary.json',output/'execution_summary.json');shutil.copy2(D/'run/handoff.json',output/'handoff.json')
    for name in ('handoff.phase1.json','switch.json','optimization_validation/validation.json'):
        src=D/'run'/name
        if src.exists():shutil.copy2(src,output/src.name)
    if result['completed']:
        a=D/'analysis'
        for name in ('summary.json','geometry_summary.json','complex_metrics.csv','pose_metrics.csv.gz','heldout_paired.csv','cohort_summary.png','cohort_summary.pdf','all_complex_scatterplots.pdf'):
            shutil.copy2(a/name,output/name)
        shutil.copytree(a/'scatterplots',output/'scatterplots',dirs_exist_ok=True)
    sp.run(['git','-C',str(WORKTREE),'add','workflows/sabdab2/bioemu2_pilot33'],check=True)
    sp.run(['git','-C',str(WORKTREE),'commit','-m',f'Issue 33: {result["completed"]}/22500 native endpoints, held-out ranking analysis, folding restored'],check=True)
    sp.run(['git','-C',str(WORKTREE),'push'],check=True)
    commit=sp.check_output(['git','-C',str(WORKTREE),'rev-parse','HEAD'],text=True).strip();atomic(D/'published.json',{'commit':commit,'time':time.time(),'completed':result['completed'],'restored':True});print('Published',commit,flush=True)

if __name__=='__main__':main()
