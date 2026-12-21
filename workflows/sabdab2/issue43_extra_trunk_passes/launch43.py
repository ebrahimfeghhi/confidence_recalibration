"""Safe GPU handoff from issue #41, prefix-only pilot, 15-pass generation, and restoration."""
import fcntl,importlib.util,json,os,signal,subprocess as sp,sys,time
from pathlib import Path
from fold43 import D,F,PY,BIN,frozen,atomic,sha

B=F/'training_ready/issue41-bioemu2-cluster222';RUN=D/'run';STATE=RUN/'handoff.json';UNIT='issue43-trunk-extension.service';BIO='issue41-bioemu2.service';CARDS=(3,4,7)
HELPER=Path.home()/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
STOP_GUARD=F/'train_pose15/stop_after_wave.json'


def helper():
    spec=importlib.util.spec_from_file_location('handoff43',HELPER);h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);h.OUTPUT=RUN;h.STATE=STATE;h.PILOT=UNIT;return h


def system(*args, check=True, timeout=60):return sp.run(['systemctl','--user',*args],check=check,timeout=timeout)
def active(unit):return sp.run(['systemctl','--user','is-active','--quiet',unit],timeout=15).returncode==0

def wait_until(test,seconds,reason):
    stop=time.monotonic()+seconds
    while time.monotonic()<stop:
        if test():return
        time.sleep(3)
    raise RuntimeError(reason)


def start_unit(name,script,args=(),cpu='800%',mem='30G',post=None):
    system('reset-failed',name+'.service',check=False)
    opts=['systemd-run','--user',f'--unit={name}',f'--property=CPUQuota={cpu}',f'--property=MemoryMax={mem}','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=PYTHONUNBUFFERED=1','--setenv=CUDA_VISIBLE_DEVICES=']
    if post:opts.append(f'--property=ExecStopPost={post}')
    sp.run([*opts,str(PY),str(script),*map(str,args)],check=True,timeout=30)


def start_health41():
    if not active('issue41-health.timer'):
        sp.run(['systemd-run','--user','--unit=issue41-health','--on-active=30min','--on-unit-active=30min','--timer-property=AccuracySec=10s','--property=CPUQuota=150%','--property=MemoryMax=4G','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=OMP_NUM_THREADS=1',str(PY),str(B/'health41.py')],check=True,timeout=30)


def resume_bioemu():
    RUN.mkdir(exist_ok=True)
    with (RUN/'resume.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (RUN/'resume_verified.json').exists():return
        h=helper()
        if STATE.exists() and not json.loads(STATE.read_text()).get('restored'):
            h.restore()
        if not active(BIO):
            old=json.loads((B/'run/handoff.json').read_text());assert old.get('verified_after_restore'),old
            assert h.active(h.UNIT) and sha(STOP_GUARD)==old['stop_guard_sha256_before']
            system('reset-failed',BIO,check=False)
            sp.run(['systemd-run','--user','--unit=issue41-bioemu2','--property=CPUQuota=2800%','--property=MemoryMax=85G','--property=TimeoutStopSec=750',f'--property=ExecStopPost={PY} {B}/run41.py restore','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=PYTHONUNBUFFERED=1',str(PY),str(B/'run41.py'),'run','--approved','--cards','3','4','7'],check=True,timeout=30)
        if not active('issue41-geometry.service'):
            system('reset-failed','issue41-geometry.service',check=False)
            sp.run(['systemd-run','--user','--unit=issue41-geometry','--property=CPUQuota=800%','--property=MemoryMax=22G','--setenv=CUDA_VISIBLE_DEVICES=','--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1','--setenv=PYTHONUNBUFFERED=1',str(Path.home()/'bioemu2-issue24/cuda-env/bin/python'),str(B/'geometry41.py')],check=True,timeout=30)
        start_health41()
        def resumed():
            s=json.loads((B/'run/handoff.json').read_text());p=[json.loads(x.read_text()) for x in (B/'run').glob('gpu*/progress.json')]
            return active(BIO) and s.get('status')=='running' and len(p)==3 and all(x['began']>=s['gpu_start'] and x['predictions']>0 for x in p)
        wait_until(resumed,600,'BioEmu2 did not verify new progress after restart')
        atomic(RUN/'resume_verified.json',dict(time=time.time(),state='bioemu2_running',workers=[json.loads(p.read_text()) for p in (B/'run').glob('gpu*/progress.json')]))
        print('BioEmu2 restored with new predictions on all three cards',flush=True)


def supervise(mode,state):
    sys.path.insert(0,str(B));from prepare41 import resources
    h=helper();workers={};prev=None
    try:
        for i,c in enumerate(CARDS):
            assert h.gpu_status()[c]['pids']=={h.CARDS[c]}
            with (RUN/f'{mode}-gpu{c}.log').open('w') as log:
                workers[c]=sp.Popen([str(PY),str(D/'fold43.py'),mode,str(i),state['cards'][str(c)]['uuid']],stdout=log,stderr=sp.STDOUT,start_new_session=True)
        atomic(RUN/'worker_pids.json',{str(k):p.pid for k,p in workers.items()})
        with (RUN/'telemetry.jsonl').open('a') as f:
            while any(p.poll() is None for p in workers.values()):
                prev,stats=resources(prev);g=h.gpu_status();sample={}
                assert h.active(h.UNIT) and sha(STOP_GUARD)==state['stop_guard_sha256_before']
                for c,p in workers.items():
                    assert p.poll() in (None,0),(c,p.poll())
                    assert h.CARDS[c] in g[c]['pids'] and g[c]['memory_mib']<94000
                    for pid in g[c]['pids']-{h.CARDS[c]}:
                        q=h.proc(pid)
                        if q is not None:
                            # /proc/<pid>/cmdline is cleared as the native child exits, while NVML
                            # can still return its PID. An empty command is safe only for our own child.
                            assert q['ppid']==p.pid and (not q['cmd'][0] or Path(q['cmd'][0])==BIN),(c,pid,q)
                    sample[str(c)]=dict(utilization=g[c]['utilization'],memory_mib=g[c]['memory_mib'],pids=sorted(g[c]['pids']))
                f.write(json.dumps(dict(time=time.time(),mode=mode,gpus=sample,**stats))+'\n');f.flush();time.sleep(5)
        assert all(p.poll()==0 for p in workers.values())
    finally:
        for p in workers.values():h.stop_process(p)


def run():
    assert len(frozen())==188 and BIN.exists();RUN.mkdir(exist_ok=True);assert not STATE.exists() and not (RUN/'resume_verified.json').exists()
    h=helper();assert active(BIO) and active('issue41-health.timer')
    # Prevent the old publisher from treating the intentional pause as experiment completion.
    system('stop','issue41-health.timer');wait_until(lambda:not active('issue41-health.service'),120,'Health publication did not drain')
    system('stop','issue41-geometry.service',check=False)
    (B/'stop_requested').touch()
    try:
        wait_until(lambda:not active(BIO),600,'BioEmu2 did not finish current replica triplets')
        old=json.loads((B/'run/handoff.json').read_text());assert old.get('verified_after_restore') and old['status']=='paused',old
        state=dict(approved=True,start_time=time.time(),cards={},restored=False,status='starting',before=h.snapshot(),stop_guard_sha256_before=sha(STOP_GUARD));atomic(STATE,state)
        for c in CARDS:h.pause_card(c,state)
        state['status']='pilot';state['gpu_start']=time.time();atomic(STATE,state)
        supervise('pilot',state)
        pilots=list((D/'pilot').glob('*/prefix_verification.json'));assert len(pilots)==3 and all(json.loads(p.read_text())['pass10_verified'] for p in pilots)
        state['status']='generation';atomic(STATE,state)
        start_unit('issue43-score',D/'score43.py',cpu='1600%',mem='45G')
        supervise('full',state)
        assert len(list((D/'extended').glob('*/ready.json')))==188
        state['status']='complete';atomic(STATE,state)
    except BaseException as e:
        if STATE.exists():
            state=json.loads(STATE.read_text());state.update(status='failed',failure=repr(e));atomic(STATE,state)
        else:atomic(RUN/'handoff_failure.json',dict(error=repr(e),time=time.time()))
        raise
    finally:
        atomic(D/'generation_finished.json',dict(time=time.time(),completed=len(list((D/'extended').glob('*/ready.json')))))
        resume_bioemu()


def watchdog():
    if (RUN/'resume_verified.json').exists():return
    if not active(UNIT):
        if (D/'generation_finished.json').exists():resume_bioemu()
        return
    if not STATE.exists():return
    state=json.loads(STATE.read_text());latest=RUN/'telemetry.jsonl';t=max(latest.stat().st_mtime if latest.exists() else 0,state.get('gpu_start',state['start_time']))
    if time.time()-t>900:
        (D/'stop_requested').touch();system('stop',UNIT,check=False,timeout=900);resume_bioemu()


if __name__=='__main__':
    def interrupted(sig,frame):raise SystemExit(f'Signal {sig}')
    signal.signal(signal.SIGTERM,interrupted)
    if sys.argv[1]=='run':run()
    elif sys.argv[1]=='restore':resume_bioemu()
    else:watchdog()
