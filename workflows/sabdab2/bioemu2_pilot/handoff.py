"""Suspend only the selected folding parents after their active GPU exports finish.

The original queue, subprocesses, locks and service are retained. A separate
systemd ExecStopPost and timer call the idempotent restorer.
"""
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess as sp
import sys
import time

ROOT = Path.home()/'bioemu2-issue24'
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT/'pilot-results'
STATE = OUTPUT/'handoff.json'
UNIT = 'sabdab2-pose30-waves.service'
PILOT = 'bioemu2-issue24-pilot.service'
FOLD = Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/train_pose15'
CARDS = {3:3257638,4:1353048,7:1353052}
BUDGET = 4*3600


def log(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%S%z'),message,flush=True)


def atomic(path,value):
    p=path.with_suffix('.tmp')
    p.write_text(json.dumps(value,indent=2)+'\n')
    p.replace(path)


def readstate():
    return json.loads(STATE.read_text())


def command(*args):
    return sp.check_output(args,text=True,timeout=15).strip()


def active(unit):
    return sp.run(['systemctl','--user','is-active','--quiet',unit],timeout=15).returncode==0


def proc(pid):
    try:
        p=Path(f'/proc/{pid}')
        fields=(p/'stat').read_text().rsplit(') ',1)[1].split()
        return {'state':fields[0],'ppid':int(fields[1]),'start':int(fields[19]),
                'exit_code':int(fields[49]),'cmd':(p/'cmdline').read_bytes().decode().rstrip('\0').split('\0')}
    except (FileNotFoundError,ProcessLookupError):
        return None


def identity(record):
    p=proc(record['worker_pid'])
    return p if p and p['start']==record['worker_start'] else None


def gpu_status():
    status={}
    for row in csv.reader(command('nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits').splitlines()):
        index,uuid,memory,utilization=(x.strip() for x in row)
        status[int(index)]={'uuid':uuid,'memory_mib':int(memory),'utilization':int(utilization),'pids':set()}
    lookup={d['uuid']:i for i,d in status.items()}
    rows=command('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits')
    for row in csv.reader(rows.splitlines()):
        if len(row)==3:
            uuid,pid,_=(x.strip() for x in row)
            if uuid in lookup and pid.isdigit():status[lookup[uuid]]['pids'].add(int(pid))
    return status


def snapshot():
    with sqlite3.connect(f'file:{FOLD}/progress.sqlite3?mode=ro',uri=True,timeout=10) as db:
        bundles=db.execute('SELECT count(*) FROM bundles').fetchone()[0]
    lines=(FOLD/'pose30-waves.log').read_text().splitlines()
    progress=next((s for s in reversed(lines) if 'Master CSV' in s),None)
    stage=next((s for s in reversed(lines) if 'Starting ' in s or 'Completed ' in s),None)
    return {'time':time.time(),'bundles':bundles,'latest_progress':progress,'latest_stage':stage,
            'service_main_pid':int(command('systemctl','--user','show',UNIT,'-p','MainPID','--value'))}


def fold_count(card):
    return sum(line.count(' folded ') for p in FOLD.glob(f'*gpu{card}.log') for line in p.open(errors='replace'))


def worker_for(card,main):
    children=(Path(f'/proc/{main}/task/{main}/children')).read_text().split()
    match=[]
    for pid in map(int,children):
        p=proc(pid)
        if p and str(FOLD/'extend_pose_dataset.py') in p['cmd'] and ['fold',str(card),str(CARDS[card])] == p['cmd'][3:6]:
            match.append((pid,p))
    if len(match)!=1:return None
    return match[0]


def pause_card(card,state):
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        if not active(UNIT):raise RuntimeError('Folding service ceased to be active')
        main=int(command('systemctl','--user','show',UNIT,'-p','MainPID','--value'))
        worker=worker_for(card,main)
        g=gpu_status()[card]
        if worker is None or len(g['pids']-{CARDS[card]})!=1 or CARDS[card] not in g['pids']:
            time.sleep(1);continue
        pid,p=worker
        child_id=next(iter(g['pids']-{CARDS[card]}))
        child=proc(child_id)
        if not child or child['ppid']!=pid or not child['cmd'][0].endswith('/cf-af3'):
            time.sleep(1);continue
        outarg=next((a for a in child['cmd'] if a.startswith('--out=')),None)
        if not outarg:raise RuntimeError('Cannot identify active export output directory')
        export=Path(outarg.split('=',1)[1]).parent
        record={'card':card,'worker_pid':pid,'worker_start':p['start'],'child_pid':child_id,
                'child_start':child['start'],'export_dir':str(export),'holder_pid':CARDS[card],
                'fold_count_before':fold_count(card),'pause_requested_at':time.time(),'status':'pause_requested'}
        state['cards'][str(card)]=record
        atomic(STATE,state)
        os.kill(pid,signal.SIGSTOP)
        for _ in range(100):
            if (cur:=identity(record)) and cur['state']=='T':break
            time.sleep(.02)
        else:raise RuntimeError('Could not suspend folding parent')
        curr=proc(child_id)
        if not curr or curr['start']!=child['start'] or curr['ppid']!=pid:
            # The exporter exited and was reaped before suspension. Resume and retry.
            os.kill(pid,signal.SIGCONT)
            record['status']='retry_resumed';atomic(STATE,state);time.sleep(.2);continue
        log(f'GPU {card}: parent {pid} suspended during active export {child_id}; waiting for export to finish naturally')
        while time.monotonic()<deadline:
            curr=proc(child_id)
            if curr and curr['state']=='Z' and curr['exit_code']==0 and gpu_status()[card]['pids']=={CARDS[card]}:
                files=[export/f'pose_sample{i}{suffix}' for i in range(30) for suffix in ('.cif','_summary_confidences.json')]
                if not all(f.is_file() and f.stat().st_size>0 for f in files):
                    raise RuntimeError('Exporter ended without all 30 coordinate/score files')
                record.update(status='paused_at_completed_export',gpu_ready_at=time.time(),uuid=g['uuid'],verified_export_files=len(files))
                atomic(STATE,state)
                log(f'GPU {card}: all 30 poses + scores present; holder is sole GPU process. Queue state preserved.')
                return record
            if not curr or (curr['state']=='Z' and curr['exit_code']!=0):
                raise RuntimeError('Export did not exit successfully at the resumable boundary')
            time.sleep(1)
        raise RuntimeError(f'GPU {card} could not drain before deadline')
    raise RuntimeError(f'No safe active-export boundary found on GPU {card}')


def budget_used(state):
    now=time.time()
    return sum(max(0,now-r['gpu_ready_at']) for r in state['cards'].values() if 'gpu_ready_at' in r)


def worker_env(record):
    env=dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=record['uuid'],NVIDIA_VISIBLE_DEVICES=record['uuid'],
               BIOEMU2_ISSUE24_APPROVED='21798cc767b0f2881b9fec556ae6b2ef6e1159cd',
               HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
               XDG_CACHE_HOME=str(ROOT/'cache'),TMPDIR=str(ROOT/'tmp'),HF_HOME=str(ROOT/'cache/hf'),
               TRITON_CACHE_DIR=str(ROOT/'cache/triton'),CUDA_CACHE_PATH=str(ROOT/'cache/cuda'),
               TORCH_HOME=str(ROOT/'cache/torch'),NUMBA_CACHE_DIR=str(ROOT/'cache/numba'),
               OPENMM_PLUGIN_DIR=str(ROOT/'empty-openmm-plugins'),MPLCONFIGDIR=str(ROOT/'cache/matplotlib'))
    for key in ('PYTHONPATH','BIOEMU2_EMBEDS_CACHE','HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES'):
        env.pop(key,None)
    return env


def start(mode,replica,record):
    path=OUTPUT/f'{mode}-r{replica}.log'
    stream=path.open('wb')
    p=sp.Popen([str(ROOT/'cuda-env/bin/python'),'-u',str(HERE/'run_pilot.py'),'--approve-issue24','--mode',mode,'--replica',str(replica)],
               env=worker_env(record),stdout=stream,stderr=sp.STDOUT,start_new_session=True)
    stream.close()
    return p


def stop_process(p):
    if p.poll() is None:
        os.killpg(p.pid,signal.SIGTERM)
        try:p.wait(15)
        except sp.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL);p.wait(15)


def supervise(processes,state,deadline):
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    previous_cpu=None
    with (OUTPUT/'telemetry.jsonl').open('a') as telemetry:
        try:
            while any(p.poll() is None for p in processes.values()):
                now=time.time();g=gpu_status()
                ram=int((cg/'memory.current').read_text())
                avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
                cpu=int((cg/'cpu.stat').read_text().splitlines()[0].split()[1])
                cores=(cpu-previous_cpu[1])/1e6/(now-previous_cpu[0]) if previous_cpu else 0
                previous_cpu=(now,cpu)
                disk=int(command('du','-sB1',str(ROOT)).split()[0]);out=int(command('du','-sB1',str(OUTPUT)).split()[0])
                selected={str(card):{'memory_mib':g[card]['memory_mib'],'utilization':g[card]['utilization'],'pids':sorted(g[card]['pids'])} for card in processes}
                used=budget_used(state)
                telemetry.write(json.dumps({'time':now,'gpu_seconds':used,'account_ram':ram,'available_ram':avail,'account_cpu_cores':cores,'workspace_bytes':disk,'output_bytes':out,'cards':selected})+'\n');telemetry.flush()
                if now>deadline or used>=BUDGET or ram>=190e9 or avail<120e9 or cores>64 or disk>=19e9 or out>=1e9:
                    raise RuntimeError('Pilot time, account CPU/RAM, disk or output resource guard triggered')
                for card,p in processes.items():
                    if g[card]['memory_mib']*1048576>=80e9:
                        raise RuntimeError(f'GPU {card} exceeded 80 GB limit')
                    if g[card]['pids']-{CARDS[card],p.pid}:
                        raise RuntimeError(f'Unexpected GPU process on {card}')
                    if p.poll() not in (None,0):raise RuntimeError(f'GPU {card} pilot exited {p.returncode}')
                if not active(UNIT):raise RuntimeError('Folding service unexpectedly inactive')
                time.sleep(2)
            if any(p.returncode for p in processes.values()):raise RuntimeError('Pilot process failure')
        finally:
            for p in processes.values():stop_process(p)


def restore():
    if not STATE.exists():return
    with (OUTPUT/'restore.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=readstate()
        if state.get('restored'):return
        for record in state['cards'].values():
            cur=identity(record)
            if cur and cur['state']=='T':
                deadline=time.monotonic()+60
                card=record['card']
                while gpu_status()[card]['pids']-{record['holder_pid']} and time.monotonic()<deadline:
                    # The frozen parent's own exporter might still be finishing after an early stop.
                    if gpu_status()[card]['pids']<={record['holder_pid'],record['child_pid']}:break
                    time.sleep(1)
                os.kill(record['worker_pid'],signal.SIGCONT)
                record['resumed_at']=time.time()
                log(f'Resumed folding worker {record["worker_pid"]} on GPU {card}')
        atomic(STATE,state)
        deadline=time.monotonic()+180
        while time.monotonic()<deadline:
            progress={str(r['card']):fold_count(r['card'])-r['fold_count_before'] for r in state['cards'].values()}
            if active(UNIT) and all(v>0 for v in progress.values()):break
            time.sleep(4)
        state['restore_progress']=progress
        state['after']=snapshot()
        state['restored']=active(UNIT) and all(v>0 for v in progress.values())
        atomic(STATE,state)
        if not state['restored']:raise RuntimeError(f'Folding resumed but progress verification incomplete: {progress}')
        log(f'Folding restored, verified new bundles: {progress}')


def run():
    if STATE.exists():raise RuntimeError('Existing handoff state; refusing an ambiguous repeat')
    assert active(UNIT)
    state={'before':snapshot(),'cards':{},'restored':False,'status':'starting'}
    atomic(STATE,state)
    try:
        card=3;record=pause_card(card,state)
        state['status']='smoke_running';atomic(STATE,state)
        smoke=start('smoke',0,record)
        supervise({card:smoke},state,time.time()+1800)
        report=json.loads((OUTPUT/'smoke-r0-complete.json').read_text())
        if not report['both_endpoints_passed']:
            raise RuntimeError('Smoke endpoint failed high-quality physicality; see smoke metrics')
        predicted=420*max(report['last_propagation_seconds']*1.5, report['maximum_propagation_seconds'] if report['maximum_propagation_seconds']<3*report['last_propagation_seconds'] else 0)+3*(report['model_load_seconds']+report['embedding_seconds']+120)
        state['projected_full_gpu_seconds']=predicted
        atomic(STATE,state)
        if predicted+budget_used(state)>BUDGET:
            raise RuntimeError('Measured smoke rate predicts full pilot would exceed aggregate 4 GPU-hour cap')
        for card in (4,7):pause_card(card,state)
        if predicted+budget_used(state)>BUDGET:raise RuntimeError('Insufficient remaining GPU budget after drain')
        state['status']='full_running';atomic(STATE,state)
        processes={}
        try:
            for replica,card in enumerate(CARDS):processes[card]=start('full',replica,state['cards'][str(card)])
            supervise(processes,state,time.time()+(BUDGET-budget_used(state))/3)
        finally:
            for p in processes.values():stop_process(p)
        state['status']='completed';atomic(STATE,state)
    except BaseException as exc:
        state['status']='failed';state['failure']=str(exc);atomic(STATE,state);raise
    finally:
        state['gpu_seconds_used_before_restore']=budget_used(state);atomic(STATE,state)
        restore()


def fallback():
    if not STATE.exists():return
    if active(PILOT):sp.run(['systemctl','--user','stop',PILOT],timeout=240,check=False)
    restore()


if __name__=='__main__':
    action=sys.argv[1]
    if action=='run':
        def stop(_signal,_frame):raise SystemExit('Pilot cancelled')
        signal.signal(signal.SIGTERM,stop)
        run()
    elif action=='restore':restore()
    elif action=='fallback':fallback()
    else:raise SystemExit('Expected run, restore or fallback')
