"""Bounded cohort supervisor with automatic safe folding restoration."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

import yaml

from run_worker import APPROVAL, HERE, ROOT, OUTPUT, path_for, error_record, atomic
from round_results import progress
sys.path.insert(0,str(HERE.parent/'bioemu2_pilot'))
import handoff as h

h.OUTPUT=OUTPUT;h.STATE=OUTPUT/'handoff.json';h.PILOT='bioemu2-cohort25.service'
CARDS=list(h.CARDS)
MAX_WALL=24*3600
MAX_RAM=185_000_000_000
MAX_DISK=19_000_000_000
MAX_GPU=80_000_000_000


def environment(card,record,manifest_hash):
    env=h.worker_env(record)
    env['BIOEMU2_COHORT25_APPROVED']=APPROVAL;env['BIOEMU2_COHORT_MANIFEST_SHA256']=manifest_hash
    env['BIOEMU2_ISSUE24_APPROVED']=''
    env['TRITON_CACHE_DIR']=str(ROOT/'cache/triton')
    return env


def start(round_id,group,labels,card,state,manifest_hash,attempt=1,tiled=False):
    log=OUTPUT/'logs'/f'r{round_id:02d}-{group}-gpu{card}-attempt{attempt}.log'
    args=[str(ROOT/'cuda-env/bin/python'),'-uB',str(HERE/'run_worker.py'),'--round-id',str(round_id),'--group',group,'--poses',*labels,'--attempt',str(attempt)]
    if tiled:args.append('--memory-saving')
    with log.open('ab') as f:
        p=sp.Popen(args,env=environment(card,state['cards'][str(card)],manifest_hash),stdout=f,stderr=sp.STDOUT,start_new_session=True)
    return p


def resource_check(previous_cpu,state,processes,started):
    now=time.time();cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    ram=int((cg/'memory.current').read_text())
    avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    cpu=int((cg/'cpu.stat').read_text().splitlines()[0].split()[1]);cores=(cpu-previous_cpu[1])/1e6/(now-previous_cpu[0]) if previous_cpu else 0
    disk=int(h.command('du','-sB1',str(ROOT)).split()[0]);out=int(h.command('du','-sB1',str(OUTPUT)).split()[0])
    g=h.gpu_status();cards={str(c):{'memory_mib':g[c]['memory_mib'],'utilization':g[c]['utilization'],'pids':sorted(g[c]['pids'])} for c in CARDS}
    data={'time':now,'account_ram_bytes':ram,'available_ram_bytes':avail,'account_cpu_cores':cores,'workspace_bytes':disk,'output_bytes':out,'cards':cards}
    with (OUTPUT/'telemetry.jsonl').open('a') as f:f.write(json.dumps(data)+'\n');f.flush()
    if now-started>=MAX_WALL or ram>=MAX_RAM or avail<150e9 or cores>64 or disk>=MAX_DISK or out>=2.33e9:
        raise RuntimeError(f'Safety guard: RAM {ram/1e9:.1f} GB, host available {avail/1e9:.1f} GB, CPU {cores:.1f}, workspace {disk/1e9:.2f} GB, elapsed {(now-started)/3600:.2f} h')
    if not h.active(h.UNIT):raise RuntimeError('Original folding service no longer active')
    if not all(h.identity(record) and h.identity(record)['state']=='T' for record in state['cards'].values()):raise RuntimeError('Folding suspension identity/state changed')
    for card in CARDS:
        known={h.CARDS[card]}
        if card in processes:known.add(processes[card]['proc'].pid)
        if g[card]['pids']-known:raise RuntimeError(f'Foreign GPU process on borrowed card {card}')
    return (now,cpu),g


def monitor(processes,state,started,round_):
    previous=None;failure={}
    try:
        while any(job['proc'].poll() is None for job in processes.values()):
            previous,g=resource_check(previous,state,processes,started)
            for card,job in processes.items():
                p=job['proc']
                if p.poll() is None and g[card]['memory_mib']*1048576>=MAX_GPU:
                    h.log(f'Round {round_["round_id"]}: memory guard for GPU {card}, stopping worker')
                    h.stop_process(p);failure[card]='GPU memory guard exceeded 80 GB'
            time.sleep(3)
        for card,job in processes.items():
            p=job['proc']
            if p.returncode and card not in failure:failure[card]=f'Worker process exited {p.returncode}'
    finally:
        for job in processes.values():h.stop_process(job['proc'])
    for card,job in processes.items():
        for label in job['labels']:
            p=path_for(round_['round_id'],job['group'],label)
            if not p.exists():atomic(p,error_record(round_['round_id'],job['group'],label,round_[job['group']],failure.get(card,'Worker exited without a terminal outcome'),job.get('attempt',1)))
    return failure


def tiled_checkpoint():
    # Official last-resort memory-saving trunk variants. Local symlink leaves the
    # original config/weights intact. Use the same variant for both paired poses.
    dest=OUTPUT/'memory-saving-checkpoint';dest.mkdir(exist_ok=True)
    original=ROOT/'checkpoints/bioemu2-preview';weights=dest/'checkpoint.ckpt'
    if not weights.exists():weights.symlink_to(original/'checkpoint.ckpt')
    cfg=yaml.safe_load((original/'config.yaml').read_text());trunk=cfg['score_model']['sequence_embedder']
    trunk.update(trimul_variant='cueq_tiled',opm_variant='triton_memory_saving');trunk['tiling_cfg']['trimul_tile_size']=256
    (dest/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))


def maybe_retry(round_,group,state,manifest_hash,started):
    rid=round_['round_id'];labels=('acceptable','incorrect')
    results=[json.loads(path_for(rid,group,l).read_text()) for l in labels]
    if not any(r['status']=='failed' and any(x in r.get('error','').lower() for x in ('outofmemory','out of memory','memory guard','cuda error: memory')) for r in results):return
    h.log(f'Round {rid} {group}: trying documented memory-saving trunk kernels for BOTH poses after default memory failure')
    tiled_checkpoint();attempt_dir=OUTPUT/'attempts';attempt_dir.mkdir(exist_ok=True)
    for label in labels:
        p=path_for(rid,group,label)
        for f in (p,p.with_suffix('.npz')):
            if f.exists():f.replace(attempt_dir/f'{f.stem}-attempt1{f.suffix}')
    card=CARDS[0];p=start(rid,group,list(labels),card,state,manifest_hash,attempt=2,tiled=True)
    monitor({card:{'proc':p,'group':group,'labels':labels,'attempt':2}},state,started,round_)


def run():
    if len(sys.argv)<3 or sys.argv[2]!=APPROVAL:raise RuntimeError('Explicit approved commit required')
    manifest_path=HERE/'cohort_manifest.json';manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if manifest_hash!='4ea17c69f3b5bcecb0e9045240d481f0c24fca70f4104bcbf82c0dcb8120d2fd':raise RuntimeError('Approved manifest hash differs')
    manifest=json.loads(manifest_path.read_text());profiles=json.loads((HERE/'resource_estimates.json').read_text())['round_profiles']
    OUTPUT.mkdir(exist_ok=True)
    for sub in ('poses','logs','tmp'): (OUTPUT/sub).mkdir(exist_ok=True)
    if h.STATE.exists():raise RuntimeError('Existing cohort handoff state; do not overlap runs')
    assert h.active(h.UNIT)
    state={'before':h.snapshot(),'cards':{},'restored':False,'status':'starting','manifest_sha256':manifest_hash,'started':time.time()}
    atomic(h.STATE,state)
    try:
        for card in CARDS:h.pause_card(card,state)
        started=time.time();state['sampling_started']=started;state['status']='running';atomic(h.STATE,state)
        for round_,profile in zip(manifest['rounds'],profiles,strict=True):
            rid=round_['round_id'];assert profile['round_id']==rid;split=profile['split_pair_across_two_gpus'];other='B' if split=='A' else 'A'
            state['active_round']=rid;atomic(h.STATE,state)
            # Keep risk guard active before each launch; every round has an atomic barrier.
            resource_check(None,state,{},started)
            jobs=[(CARDS[0],split,['acceptable']),(CARDS[1],split,['incorrect']),(CARDS[2],other,['acceptable','incorrect'])]
            running={}
            try:
                for card,group,labels in jobs:
                    p=start(rid,group,labels,card,state,manifest_hash)
                    running[card]={'proc':p,'group':group,'labels':labels}
                h.log(f'Round {rid}/50 launched, split pair {split}, tokens A={round_["A"]["tokens"]}, B={round_["B"]["tokens"]}')
                monitor(running,state,started,round_)
            finally:
                for job in running.values():h.stop_process(job['proc'])
            for group in ('A','B'):maybe_retry(round_,group,state,manifest_hash,started)
            result=progress(manifest,started);assert result['completed_rounds']==rid
            atomic(OUTPUT/'rounds'/f'round-{rid:02d}.json',result)
            h.log(f'Round {rid}/50 complete: A {result["A_rescue"]["success"]}/{rid}, B {result["B_retention"]["success"]}/{rid}, estimated remaining {result["eta_seconds"]/3600:.2f} h')
        state['status']='completed';atomic(h.STATE,state)
    except BaseException as exc:
        state['status']='failed';state['failure']=str(exc);atomic(h.STATE,state);raise
    finally:
        state['ended']=time.time();atomic(h.STATE,state);h.restore()


def stop(_sig,_frame):raise SystemExit('Cohort cancelled')


if __name__=='__main__':
    action=sys.argv[1]
    if action=='run':
        (OUTPUT/'rounds').mkdir(parents=True,exist_ok=True);signal.signal(signal.SIGTERM,stop);run()
    elif action=='restore':h.restore()
    elif action=='fallback':h.fallback()
    else:raise SystemExit('Expected run, restore or fallback')
