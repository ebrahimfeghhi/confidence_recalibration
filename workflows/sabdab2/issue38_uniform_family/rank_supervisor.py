"""Safely borrow and restore the three project GPUs for the authorized #38 50 epochs."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

from prepare import OUT as RUN,F,EPOCHS,DRAWS,sha,atomic_json,resource,quota_headroom
OUT=RUN/'rank_backfill'; OUT.mkdir(exist_ok=True)

HELPER=Path.home()/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
spec=importlib.util.spec_from_file_location('handoff',HELPER)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
h.OUTPUT=OUT/'handoff';h.OUTPUT.mkdir(exist_ok=True)
h.STATE=h.OUTPUT/'handoff.json'
h.PILOT='sabdab2-issue38-rank-eval.service'
WATCHDOG='sabdab2-issue38-rank-watchdog.timer'
CARDS=(3,4,7)
PY=Path.home()/'Protenix/.venv/bin/python'
FOLD=F/'train_pose15'
STOP_GUARD=FOLD/'stop_after_wave.json'


def restore_and_verify():
    if not h.STATE.exists():return
    # The reused helper waits for exporters/benchmark processes to exit before SIGCONT.
    try:
        h.restore()
    except Exception as err:
        h.log(f'First folding progress check: {err}')
    state=h.readstate()
    if state.get('verified_after_restore'):return
    if not state.get('cards'):
        state['verified_after_restore']=h.active(h.UNIT);h.atomic(h.STATE,state);return
    start=time.monotonic();progress={}
    resumed={}
    while time.monotonic()-start<600:
        gpu=h.gpu_status();active=h.active(h.UNIT)
        for k,rec in state['cards'].items():
            card=int(k)
            count=h.fold_count(card)-rec['fold_count_before']
            pid_set=gpu[card]['pids']-{rec['holder_pid'],rec['child_pid']}
            fresh=[]
            for pid in pid_set:
                p=h.proc(pid)
                if p and p['ppid']==rec['worker_pid'] and p['cmd'][0].endswith('/cf-af3'):
                    fresh.append(pid)
            prev=resumed.setdefault(k,set());prev.update(fresh)
            progress[k]=dict(fold_count_delta=count,new_exporter_pids=sorted(prev),
                             worker_state=h.identity(rec)['state'] if h.identity(rec) else None)
        # Two logged folds: first is the drained export and the second is newly completed.
        verified=active and all(v['fold_count_delta']>=2 for v in progress.values())
        if verified:break
        if not active and STOP_GUARD.exists():
            marker=FOLD/'both-wave3-complete.json'
            if marker.exists():
                state['natural_stop']=True
                verified=True;break
        time.sleep(3)
    state=h.readstate()
    state.update(verified_after_restore=bool(verified),new_folding_progress=progress,restore_verified_at=time.time(),
                 after=h.snapshot() if h.active(h.UNIT) else {'service_active':False},
                 stop_guard_sha256_after=sha(STOP_GUARD),stop_guard_service_active=h.active('sabdab2-stop-after20.service'))
    state['restored']=bool(verified)
    h.atomic(h.STATE,state)
    if not verified:raise RuntimeError(f'Folding progress verification incomplete: {progress}')
    h.log(f'Folding restored and new progress verified: {progress}')


def fallback():
    if not h.STATE.exists():return
    if h.active(h.PILOT):
        sp.run(['systemctl','--user','stop',h.PILOT],timeout=300,check=False)
    restore_and_verify()


def stop(_sig,_frame):
    raise SystemExit('Issue 38 rank evaluation interrupted')


def run():
    assert not h.STATE.exists(), 'Existing handoff record; refuse duplicate benchmark'
    assert not (OUT/'completion.json').exists()
    original=json.loads((RUN/'completion.json').read_text())
    handoff=json.loads((RUN/'handoff/handoff.json').read_text())
    assert original['epochs']==50 and original['global_steps']==113100
    assert handoff['verified_after_restore'] and not h.active('sabdab2-issue38-training.service')
    assert len(list((RUN/'checkpoints').glob('epoch*.pt')))==51
    assert h.active(h.UNIT) and h.active('sabdab2-stop-after20.service') and h.active(WATCHDOG)
    guard=json.loads(STOP_GUARD.read_text());assert guard['target_seeds_per_input']==20
    before=h.gpu_status()
    for card in CARDS:
        assert h.CARDS[card] in before[card]['pids'],(card,before[card])
        for pid in before[card]['pids']:
            assert Path(f'/proc/{pid}').stat().st_uid==os.getuid(),(card,pid)
            p=h.proc(pid);assert p
            if pid!=h.CARDS[card]:assert p['cmd'][0].endswith('/cf-af3'),(card,pid,p)
    state=dict(cards={},restored=False,status='starting',before=h.snapshot(),
               stop_guard_sha256_before=sha(STOP_GUARD),start_time=time.time())
    h.atomic(h.STATE,state)
    p=None
    try:
        # Original #32/#33 safe pause at successful exporter completion, parent and locks preserved.
        for card in CARDS:h.pause_card(card,state)
        for card in CARDS:assert h.gpu_status()[card]['pids']=={h.CARDS[card]}
        state['status']='training';state['benchmark_start']=time.time();h.atomic(h.STATE,state)
        visible=','.join(state['cards'][str(c)]['uuid'] for c in CARDS)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=visible,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                 MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONUNBUFFERED='1',
                 NCCL_ASYNC_ERROR_HANDLING='1',TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
        cmd=[str(PY),'-m','torch.distributed.run','--standalone','--nproc-per-node=3',str(RUN/'rank_backfill.py')]
        with (OUT/'train.log').open('w') as stream:
            p=sp.Popen(cmd,env=env,cwd=OUT,stdout=stream,stderr=sp.STDOUT,start_new_session=True)
        state['train_pid']=p.pid;h.atomic(h.STATE,state)
        previous=None
        with (OUT/'gpu_telemetry.jsonl').open('a') as f:
            while p.poll() is None:
                previous,ram,available,(cores,job,host_cores)=resource(previous)
                if ram>=190e9 or available<200e9 or cores>100 or os.cpu_count()-host_cores<50:
                    raise RuntimeError(f'Benchmark resource guard: RAM={ram} host={available} CPU={cores} free={os.cpu_count()-host_cores}')
                if quota_headroom()<100e9:raise RuntimeError('Quota headroom below existing 100 GB reserve')
                heartbeat=OUT/'progress.json'
                idle=time.time()-(heartbeat.stat().st_mtime if heartbeat.exists() else state['benchmark_start'])
                if idle>600:raise RuntimeError('No training/evaluation progress for ten minutes')
                g=h.gpu_status();sample={}
                for card in CARDS:
                    assert h.CARDS[card] in g[card]['pids']
                    for pid in g[card]['pids']-{h.CARDS[card]}:
                        cgroup=Path(f'/proc/{pid}/cgroup').read_text()
                        assert h.PILOT in cgroup and Path(f'/proc/{pid}').stat().st_uid==os.getuid(),(card,pid)
                    assert g[card]['memory_mib']<90000
                    sample[str(card)]={**g[card],'pids':sorted(g[card]['pids'])}
                assert h.active(h.UNIT) and sha(STOP_GUARD)==state['stop_guard_sha256_before']
                f.write(json.dumps(dict(time=time.time(),account_ram_gb=ram/1e9,account_cores=cores,
                                        host_free_cores=os.cpu_count()-host_cores,gpus=sample))+'\n');f.flush()
                time.sleep(5)
        assert p.returncode==0,p.returncode
        summary=json.loads((OUT/'completion.json').read_text())
        assert summary['checkpoints']==51 and summary['no_optimizer_steps'] and summary['all_winners_match']
        state['status']='completed'
    except BaseException as err:
        state['status']='failed';state['failure']=repr(err);raise
    finally:
        if p is not None:h.stop_process(p)
        state['benchmark_end']=time.time();h.atomic(h.STATE,state)
        # Restore before any analysis or publishing.
        restore_and_verify()


if __name__=='__main__':
    signal.signal(signal.SIGTERM,stop)
    action=sys.argv[1]
    if action=='run':run()
    elif action=='restore':restore_and_verify()
    elif action=='fallback':fallback()
    else:raise ValueError(action)
