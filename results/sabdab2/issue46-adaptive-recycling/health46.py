"""Read-only 30-minute server health report for the adaptive recycling run."""
import json
import csv
import statistics
import os
from pathlib import Path
import subprocess as sp
import time
from collections import Counter

D=Path(__file__).resolve().parent
H=D/'health';H.mkdir(exist_ok=True)
CARDS=(3,4,7)
HOLDERS={3:3257638,4:1353048,7:1353052}
def load(p,default=None):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return default
def command(*args):
    return sp.check_output(args,text=True,timeout=20).strip()
def active(name):
    return sp.run(['systemctl','--user','is-active','--quiet',name],timeout=10).returncode==0
def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def estimate(generation):
    # Match the benchmark sizes, then estimate the greedy three-card schedule
    # round by round. Largest-first early completions are not extrapolated directly.
    pilot=load(D/'pilot_verified.json',{}).get('pilots',[])
    if len(pilot)!=3:return {}
    pilot=sorted(pilot,key=lambda r:r['tokens'])
    def value(tokens,key,divisor=1):
        if tokens<=pilot[0]['tokens']:return pilot[0][key]/divisor
        for lo,hi in zip(pilot,pilot[1:]):
            if tokens<=hi['tokens']:
                w=(tokens-lo['tokens'])/(hi['tokens']-lo['tokens'])
                return ((1-w)*lo[key]+w*hi[key])/divisor
        return pilot[-1][key]/divisor*(tokens/pilot[-1]['tokens'])**2
    def prediction(tokens,depth):
        return 2+depth*(value(tokens,'trunk_s',10)+value(tokens,'diagnostic_s',10)) + min(depth//2,9)*(value(tokens,'probe_s',5)+value(tokens,'cpu_wait_s',5))+value(tokens,'final_diffusion_s')+value(tokens,'confidence_s')
    actual=[r['wall_s']/prediction(r['tokens'],r['depth']) for r in generation]
    correction=statistics.median(actual) if len(actual)>=10 else 1
    rows=load(D.parent/'issue44-short-diffusion/metadata_audit.json')['rows']
    rounds={r['input_id']:int(r['round']) for r in csv.DictReader((D/'round_schedule.csv').open())}
    completed={(r['input_id'],r['seed']) for r in generation}
    tasks={}
    for r in rows:
        if r['input_id'] in rounds and (r['input_id'],r['seed']) not in completed:
            tasks.setdefault(rounds[r['input_id']],[]).append(r['tokens'])
    if len(generation)>1000:
        center=statistics.mean(r['depth'] for r in generation)
    else:center=9
    def hours(depth,max_depth=False):
        total=0.
        for tokens in tasks.values():
            lanes=[0.,0.,0.]
            for n in sorted(tokens,reverse=True):
                i=min(range(3),key=lanes.__getitem__)
                lanes[i]+=prediction(n,depth)*correction
            total+=max(lanes)
        return total/3600
    return dict(estimated_remaining_hours=hours(center),estimated_remaining_hours_low=hours(max(2,center-2)),
                estimated_remaining_hours_high=hours(min(20,center+2)),estimated_assumed_depth=center,observed_timing_correction=correction)

def main():
    now=time.time();previous=load(H/'latest.json',{})
    generation=[load(p) for p in (D/'final').glob('*/complete.json')]
    scores=[load(p) for p in (D/'scores').glob('*/complete.json')]
    progress=load(D/'progress.json',{})
    handoff=load(D/'handoff/state.json',{})
    depths=Counter(str(r['depth']) for r in generation)
    reasons=Counter(r['stop_reason'] for r in generation)
    input_counts=Counter(r['input_id'] for r in generation)
    score_counts=Counter(r['input_id'] for r in scores)
    finished=sum(v==5 for v in input_counts.values())
    scored=sum(v==5 for v in score_counts.values())
    completed=len(generation)
    elapsed=max(now-previous.get('time',now),1)
    speed=(completed-previous.get('completed_seeds',completed))/elapsed*3600 if previous else None
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    ram=int((cg/'memory.current').read_text())
    cpu=int((cg/'cpu.stat').read_text().splitlines()[0].split()[1])
    host_mem=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    ticks=[int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]]
    cpu_cores=(cpu-previous['cpu_usage_usec'])/1e6/elapsed if 'cpu_usage_usec' in previous else progress.get('resources',{}).get('account_cpu_cores')
    if 'host_cpu_ticks' in previous:
        delta=[a-b for a,b in zip(ticks,previous['host_cpu_ticks'])]
        host_free=os.cpu_count()-(sum(delta)-delta[3]-delta[4])/os.sysconf('SC_CLK_TCK')/elapsed
    else:host_free=progress.get('resources',{}).get('host_free_cores')
    quota=next(line.split() for line in command('quota','-w').splitlines() if '/dev/' in line)
    disk=(int(quota[3])-int(quota[1].rstrip('*')))*1024
    gpus={}
    for card in CARDS:
        uuid,mem,util=[v.strip() for v in command('nvidia-smi','-i',str(card),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits').split(',')]
        pids=[]
        for row in command('nvidia-smi','-i',uuid,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits').splitlines():
            fields=row.split(',')
            if len(fields)==2 and fields[0].strip().isdigit():
                pid=int(fields[0]);pids.append(dict(pid=pid,memory_mib=int(fields[1]),holder=pid==HOLDERS[card]))
        gpus[str(card)]=dict(memory_mib=int(mem),utilization_percent=int(util),processes=pids)
    alarms=[];running=active('issue46-adaptive.service')
    if ram>=190e9:alarms.append('Account RAM above 190 GB')
    if host_mem<=200e9:alarms.append('Host available RAM below 200 GB')
    if disk<=100e9:alarms.append('Account quota headroom below 100 GB')
    if cpu_cores is not None and cpu_cores>64:alarms.append('Account CPU usage above 64 cores')
    if host_free is not None and host_free<50:alarms.append('Host free CPU cores below 50')
    if running and handoff.get('status')=='benchmark':
        if now-progress.get('time',now)>180:alarms.append('Progress heartbeat stale for over 3 minutes')
        if speed is not None and speed<=0 and elapsed>=1500:alarms.append('No committed seed during the last health interval')
        for card in CARDS:
            if not any(p['holder'] for p in gpus[str(card)]['processes']):alarms.append(f'GPU {card} holder missing')
    if not running and not (D/'generation_finished.json').exists():alarms.append('Adaptive service is inactive before generation completion')
    state=dict(time=now,running=running,scoring_service=active('issue46-report.service'),status=handoff.get('status'),
               current_round=progress.get('round'),completed_seeds=completed,target_seeds=12490,completed_inputs=finished,
               scored_seeds=len(scores),scored_inputs=scored,target_inputs=2498,depths=depths,stop_reasons=reasons,
               mean_stop_depth=sum(r['depth'] for r in generation)/completed if completed else None,interval_seeds_per_hour=speed,
               naive_remaining_hours=(12490-completed)/speed if speed and speed>0 else None,account_ram_gb=ram/1e9,
               host_available_ram_gb=host_mem/1e9,quota_free_gb=disk/1e9,account_cpu_cores=cpu_cores,host_free_cores=host_free,
               cpu_usage_usec=cpu,host_cpu_ticks=ticks,gpus=gpus,alarms=alarms,**estimate(generation))
    atomic(H/'latest.json',state)
    with (H/'history.jsonl').open('a') as log:log.write(json.dumps(state,allow_nan=False)+'\n')
    print(json.dumps(state,indent=2,allow_nan=False),flush=True)
    if (D/'finished.json').exists() and len(scores)==12490:sp.run(['systemctl','--user','stop','issue46-health.timer'],check=False,timeout=15)

if __name__=='__main__':main()
