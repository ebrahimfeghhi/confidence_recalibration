"""Alderaan #46 -> #47 -> #46 controller. Default action is read-only.

Run as a separate user service. Never send signals to GPU processes.
Use the project's existing handoff wrapper for the #44/BioEmu/folding chain.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

ROOT = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
A = ROOT / 'training_ready/issue46-adaptive'
B = ROOT / 'training_ready/issue47-fixed15'
OLD = 'issue46-adaptive.service'
NEW = 'issue47-fixed15.service'
CARDS = (3, 4, 7)
PYTHON = Path.home() / 'Protenix/.venv/bin/python'
WRAPPER_SHA = 'b4ce9ecfc98b4a69b1543756b7cb6372428a26eea1e78887c4642b6b1d0bcee3'

def require(ok, message):
    if not ok:
        raise RuntimeError(message)

def output(*args):
    return sp.check_output(args, text=True, timeout=30).strip()

def unit(name):
    keys = 'ActiveState,SubState,MainPID,ControlGroup,Restart,ExecStart,InvocationID,LoadState'
    raw = output('systemctl', '--user', 'show', name, '--property=' + keys)
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)

def idle(name):
    u = unit(name)
    return u['ActiveState'] in ('inactive','failed') and u['MainPID'] == '0'

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def wrapper_digest(path):
    return hashlib.sha256(path.read_bytes().rstrip(b'\r\n')+b'\n').hexdigest()

def load(path):
    return json.loads(path.read_text())

def write(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def wait_for(check, seconds, reason):
    until = time.monotonic() + seconds
    while not check():
        require(time.monotonic() < until, reason)
        time.sleep(5)

def processes():
    result = {}
    for idx in CARDS:
        uuid = output('nvidia-smi','-i',str(idx),'--query-gpu=uuid','--format=csv,noheader')
        require(uuid.startswith('GPU-') and '\n' not in uuid, 'unrecognized card')
        pids = output('nvidia-smi','-i',uuid,'--query-compute-apps=pid','--format=csv,noheader,nounits')
        result[uuid] = sorted(set(map(int,pids.splitlines())))
    require(len(result) == 3, 'GPU identity mismatch')
    return result

def holder_map():
    # The live run46 worker and handoff helper must agree on these holders.
    import ast
    tree = ast.parse((A/'run46.py').read_text())
    values = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in ('CARDS','HOLDERS')}
    require(tuple(values['CARDS']) == CARDS and len(set(values['HOLDERS'])) == 3,
            'unexpected GPU holders')
    return values['HOLDERS']

def check_owners(cards, group, holders):
    require(group.startswith('/') and group != '/', 'missing service cgroup')
    for pids, holder in zip(cards.values(), holders, strict=True):
        require(holder in pids, f'expected reservation holder {holder} absent')
        for pid in pids:
            proc = Path('/proc') / str(pid)
            require(proc.stat().st_uid == os.getuid(), f'foreign PID {pid}')
            if pid != holder:
                paths = [s.split(':',2)[-1] for s in (proc/'cgroup').read_text().splitlines()]
                require(any(p == group or p.startswith(group+'/') for p in paths),
                        f'PID {pid} outside active job')

def check_restored(cards, groups, holders):
    groups = [g for g in groups if g.startswith('/') and g != '/']
    require(groups, 'no restored project service')
    for pids, holder in zip(cards.values(), holders, strict=True):
        require(holder in pids, 'unexpected reservation change')
        for pid in pids:
            proc = Path('/proc') / str(pid)
            require(proc.stat().st_uid == os.getuid(), f'foreign PID {pid}')
            if pid == holder:
                continue
            paths = [s.split(':',2)[-1] for s in (proc/'cgroup').read_text().splitlines()]
            require(any(p == g or p.startswith(g+'/') for p in paths for g in groups),
                    f'PID {pid} outside restored services')

def snapshot():
    u = unit(OLD)
    require(u['ActiveState']=='active' and int(u['MainPID'])>0 and
            str(A/'handoff46.py') in u['ExecStart'] and u['Restart']=='no'
            and u['InvocationID'], 'unexpected #46 service or automatic restart')
    require(idle(NEW), 'another #47 unit exists')
    require(not (A/'generation_finished.json').exists(), '#46 generation already complete')
    require((A/'handoff/state.json').exists() and not restored(A), 'no live #46 handoff')
    require(not (A/'stop_requested').exists(), '#46 already draining')
    cards = processes()
    check_owners(cards, u['ControlGroup'], holder_map())
    return dict(invocation=u['InvocationID'], cards=cards,
                committed=len(list((A/'final').glob('*/complete.json'))))

def verify_ready():
    # The operator creates this manifest only after reviewing the build and quota.
    ready = load(B/'ready47.json')
    for k in ('quota_checked','memory_checked','pilot_no_tensor_files','baseline_verified'):
        require(ready.get(k) is True, f'missing preflight: {k}')
    for name in ('backend/cf-af3','run47.py','score47.py','handoff47.py',
                 'fixed47.cuh','patch47.py','round_schedule.csv','pilot_hashes.json','pilot47.py','switch47.py'):
        require(digest(B/name) == ready['sha256'][name], 'changed or missing '+name)
    require(not any(B.glob('backend/af3/src/*adaptive46*')), 'adaptive backend contamination')
    require(digest(B/'round_schedule.csv')==digest(A/'round_schedule.csv'), 'wrong cohort')
    require(wrapper_digest(A/'handoff46.py')==WRAPPER_SHA, 'review deployed #46 wrapper drift')
    require((B/'backend/cf-af3.arch').is_file() and (B/'preflight.json').is_file(),
            'missing build or preflight')
    require(not (B/'finished.json').exists() and not (B/'score_finished.json').exists(), 'stale #47 receipt')
    require(not (B/'generation_finished.json').exists(), '#47 already generated')
    require(not (B/'handoff/state.json').exists(), 'inspect prior #47 handoff before reuse')
    for flag in ('--preflight','--feature-preflight'):
        sp.run([PYTHON,B/'run47.py',flag],check=True,timeout=1800,cwd=B)

def restored(root):
    return (root/'handoff/resume_verified.json').is_file()

def previous_chain(root):
    if not restored(root):
        return False
    prior = load(root/'handoff/prior.json')
    if prior['issue44_incomplete'] and not (ROOT/'training_ready/issue44-short-diffusion/confidence_finished.json').exists():
        return unit('issue44-short-diffusion.service')['ActiveState']=='active'
    return unit('issue41-bioemu2.service')['ActiveState']=='active'

def start_service(name, folder, wrapper):
    require(idle(name), 'job already running')
    if unit(name)['ActiveState']=='failed':
        sp.run(['systemctl','--user','reset-failed',name],check=True,timeout=30)
    # Recreate only transient services, never replace a persistent unit.
    wait_for(lambda:unit(name)['LoadState']=='not-found',30,'unit still loaded')
    sp.run(['systemd-run','--user','--collect','--unit='+name,
            '--property=CPUQuota=2400%','--property=MemoryMax=96G',
            '--property=TimeoutStopSec=1800','--property=Restart=no',
            '--property=KillMode=mixed',
            f'--property=ExecStopPost={PYTHON} {folder/wrapper} restore',
            '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
            '--setenv=MKL_NUM_THREADS=1',str(PYTHON),str(folder/wrapper),'run'],
           check=True,timeout=60)

def resume(old_id):
    require(idle(NEW) and idle(OLD), 'refusing concurrent restart')
    if (A/'generation_finished.json').exists():
        return
    if (B/'handoff/state.json').exists():
        wait_for(lambda:previous_chain(B),1800,'#47 restoration incomplete')
    else:
        wait_for(lambda:previous_chain(A),1800,'#46 restoration incomplete')
    require(restored(A), 'cannot archive unresolved #46 reservations')
    backup = A/('handoff-before-47-'+old_id)
    require(not backup.exists(), 'previous restart attempt requires inspection')
    count = len(list((A/'final').glob('*/complete.json')))
    (A/'handoff').rename(backup)
    try:
        start_service(OLD,A,'handoff46.py')
    except Exception:
        if idle(OLD) and not (A/'handoff').exists():
            backup.rename(A/'handoff')
        raise
    wait_for(lambda: len(list((A/'final').glob('*/complete.json'))) > count
             or (A/'generation_finished.json').exists(),1800,'no new #46 receipt after resume')

def switch():
    before = snapshot()
    verify_ready()
    now = snapshot()
    require(before['invocation']==now['invocation'] and
            list(before['cards'])==list(now['cards']), 'ownership changed during preflight')
    journal = B/'switch47.json'
    require(not journal.exists(), 'prior switch journal exists; inspect first')
    def mark(phase):
        write(journal,dict(phase=phase,started_from=now,timestamp=time.time()))
        print(phase,flush=True)
    mark('requesting cooperative #46 stop')
    # #46 may abort in-flight samples. Its atomic complete.json is the resume boundary.
    (A/'stop_requested').touch(exist_ok=False)
    wait_for(lambda:idle(OLD) and previous_chain(A),2400,'#46 not safely released; inspect services')
    mark('released #46')
    launch_attempted = False
    try:
        current = processes()
        require(list(current)==list(now['cards']), 'GPU identities changed')
        groups = [unit(n).get('ControlGroup','') for n in
                  ('issue44-short-diffusion.service','issue41-bioemu2.service')]
        check_restored(current,groups,holder_map())
        require(len(list((A/'final').glob('*/complete.json'))) >= now['committed'],
                'lost #46 receipts')
        require(idle(NEW), 'another controller launched #47')
        mark('starting #47')
        launch_attempted = True
        start_service(NEW,B,'handoff47.py')
        mark('monitoring #47')
        wait_for(lambda:idle(NEW),365*86400,'check managed job')
        require((B/'finished.json').exists() and load(B/'finished.json')['seeds']==12490,
                'incomplete #47; inspect handoff/run.log')
        mark('finished #47')
    finally:
        if idle(NEW) and idle(OLD) and launch_attempted:
            mark('restoring #46')
            resume(now['invocation'])
            mark('verified #46 resume')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps(snapshot(),indent=2))
    else:
        require(sys.flags.optimize==0 and sys.version_info >= (3,10),'use unoptimized Python 3.10+')
        with (B/'switch47.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            switch()
