"""Approved-only six-lag direct BioEmu2 benchmark; no sequential trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import time

import numpy as np

import run as common
from prepare_inputs import HOME,F,WEIGHTS,LABELS,sha,atomic,idx_read

D=common.D
RUN=D/'run-direct'
UNIT='autohmd-bioemu2-direct.service'
BACKEND=F/'bioemu2-native-pilot33/optimized/source/cf-bioemu2'
LAGS=(30,70,100,250,500,1000)
common.RUN=RUN;common.UNIT=UNIT


def seed(cid,label,lag,rep):return int.from_bytes(hashlib.sha256(f'autohmd-bioemu2-direct-v1|{cid}|{label}|{lag}|{rep}'.encode()).digest()[:6],'big')


def frozen():
    m=common.frozen();v=json.loads((F/'bioemu2-native-pilot33/run/optimization_validation/validation.json').read_text())
    assert v['accepted'] and v['anchor_rmsd_angstrom']==0 and sha(BACKEND)==v['optimized_binary_sha256']
    seeds=[seed(g['complex_id'],label,lag,r) for g in m['complexes'] for label in LABELS for lag in LAGS for r in range(3)]
    assert len(seeds)==len(set(seeds))==1080 and not set(seeds)&set(m['rng_seeds'])
    return m


def patch(feature,base,lag):
    lines=[]
    for line in base.splitlines():
        fields=line.split()
        if len(fields)>=3 and fields[1]=='meta/dt':line=f'm meta/dt {lag*1000}'
        if len(fields)>=3 and fields[1]=='meta/propagation_steps':line='m meta/propagation_steps 1'
        lines.append(line)
    path=feature/'model.idx';tmp=path.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(path)
    idx=idx_read(path);assert float(idx['meta/dt'][2])==lag*1000 and int(idx['meta/propagation_steps'][2])==1
    return idx


def worker(card):
    m=frozen();h=common.handoff();state=h.readstate();assert state['approved'] and str(card) in state['cards'] and state['status']=='running'
    directory=RUN/f'gpu{card}';directory.mkdir(exist_ok=True);serve=directory/f'serve-{time.time_ns()}';serve.mkdir();scratch=directory/'scratch';scratch.mkdir(exist_ok=True);feature=directory/'features';env=h.worker_env(state['cards'][str(card)])
    env.update(TMPDIR=str(directory/'tmp'),CUDA_CACHE_PATH=str(directory/'cuda-cache'));Path(env['TMPDIR']).mkdir(exist_ok=True);Path(env['CUDA_CACHE_PATH']).mkdir(exist_ok=True)
    cmd=[str(BACKEND),str(serve),f'--weights={WEIGHTS}',f'--serve={serve}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem']
    proc=None;count=0;serial=0;last_key=None
    def progress(task=None):atomic(directory/'progress.json',dict(card=card,task=task,predictions=count,time=time.time(),native_pid=proc.pid if proc else None))
    try:
        with (directory/'native.log').open('w') as log:proc=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT,env=env,cwd=BACKEND.parent)
        common.wait(lambda:'bioemu2: serving ' in (directory/'native.log').read_text(),proc,150);progress()
        while not (D/'stop_direct_requested').exists():
            comp=common.claim(card,m['complexes'])
            if comp is None:break
            cid=comp['complex_id'];source=D/'inputs'/cid
            if feature.exists():shutil.rmtree(feature)
            shutil.copytree(source/'base_features',feature)
            assert all(sha(feature/k)==v for k,v in comp['base_feature_sha256'].items()) and sha(source/'starts.npy')==comp['starts_sha256']
            starts=np.load(source/'starts.npy',allow_pickle=False);atoms=json.loads((feature/'confidence.template.json').read_text())['atoms'];expected=[(a[1],int(a[2]),a[4],a[3]) for a in atoms];base=(feature/'model.idx').read_text()
            for lag in LAGS:
                idx=patch(feature,base,lag)
                for replica in range(3):
                    if (D/'stop_direct_requested').exists():return
                    for j,label in enumerate(LABELS):
                        dest=D/'results_direct'/cid/f'lag{lag:04d}'/label/f'r{replica:02d}';dest.parent.mkdir(parents=True,exist_ok=True)
                        if dest.with_suffix('.json').exists():
                            old=json.loads(dest.with_suffix('.json').read_text());assert old['status']=='complete' and sha(dest.with_suffix('.npy'))==old['coords_sha256'];continue
                        serial+=1;job_id=f'{cid}-{lag}-{label}-{replica}-{serial}';progress(job_id);start=time.monotonic();rec=dict(complex_id=cid,label=label,lag_ns=lag,replica=replica,seed=seed(cid,label,lag,replica),steps=1,denoising_steps=200,actual_dt_ps=lag*1000,source_sha256=comp['poses'][label]['source']['sha256'],native_binary_sha256=sha(BACKEND))
                        assert not list(scratch.iterdir())
                        try:
                            common.write_xyz(feature,idx,starts[j],comp['padded_atoms'])
                            endpoint=scratch/'endpoint.pdb';job=serve/f'{job_id}.job';tmp=job.with_suffix('.tmp');tmp.write_text(str(feature)+'\n'+f'--out={endpoint}\n--samples=1\n--sampler=edm\n--steps=200\n--passes=4\n--step-scale=1.0\n--seed={rec["seed"]}\n');tmp.replace(job)
                            marker=serve/f'{job_id}.done';common.wait(marker.exists,proc,240);log=(serve/f'{job_id}.log').read_text();assert marker.read_text().strip()=='0',log[-1000:]
                            cache=re.search(r'trunk cache (hit|miss)',log);key=(cid,lag);assert cache and (cache[1]=='hit')==(key==last_key),log[-1000:];last_key=key
                            assert 'propagating 1 step(s)' in log and re.search(r'sampler [\d.]+ ms \(1 sample\(s\), 200 steps\)',log),log[-1000:]
                            y=common.read_endpoint(endpoint,expected);scores=common.frame_scores(starts[j],y,comp['mask_indices'][label]);arr=dest.with_suffix('.npy');part=arr.with_suffix('.tmp')
                            with part.open('wb') as f:np.save(f,y,allow_pickle=False);f.flush()
                            part.replace(arr);rec.update(status='complete',irmsd=scores,coords_sha256=sha(arr),cache=cache[1],seconds=time.monotonic()-start);atomic(dest.with_suffix('.json'),rec);count+=1;progress(job_id)
                        finally:
                            for p in scratch.iterdir():
                                if p.is_file():p.unlink()
            atomic(RUN/'done'/f'{cid}.json',dict(complex_id=cid,card=card,time=time.time()))
        progress()
    finally:
        if proc is not None and proc.poll() is None:
            (serve/'quit.job').write_text('quit\n')
            try:proc.wait(15)
            except sp.TimeoutExpired:proc.terminate();proc.wait(15)


def run(cards,approved):
    assert approved; m=frozen();h=common.handoff();assert h.active(h.UNIT) and set(cards)<=set(h.CARDS)
    RUN.mkdir(exist_ok=True);(RUN/'done').mkdir(exist_ok=True)
    if h.STATE.exists():
        old=h.readstate();assert old.get('restored'),old;h.STATE.rename(RUN/f'handoff-{time.time_ns()}.json')
    (D/'stop_direct_requested').unlink(missing_ok=True);atomic(RUN/'claims.json',{})
    state=dict(approved=True,cards={},restored=False,status='starting',before=h.snapshot(),start_time=time.time(),lags_ns=LAGS,predictions=1080);atomic(h.STATE,state);workers={}
    try:
        for card in cards:h.pause_card(card,state)
        assert all(h.gpu_status()[c]['pids']=={h.CARDS[c]} for c in cards);state.update(status='running',gpu_start=time.time());atomic(h.STATE,state)
        for card in cards:
            with (RUN/f'gpu{card}.log').open('w') as log:workers[card]=sp.Popen([str(common.PY),str(D/'direct.py'),'worker',str(card)],stdout=log,stderr=sp.STDOUT,start_new_session=True)
        prev=None
        with (RUN/'telemetry.jsonl').open('a') as log:
            while any(proc.poll() is None for proc in workers.values()):
                prev,stats=common.resources(prev);gs=h.gpu_status();assert h.active(h.UNIT)
                for card,proc in workers.items():
                    assert proc.poll() in (None,0),f'GPU {card} worker failed';g=gs[card];assert h.CARDS[card] in g['pids'] and g['memory_mib']<94000
                    for pid in g['pids']-{h.CARDS[card]}:
                        if not Path(f'/proc/{pid}').exists():continue
                        child=h.proc(pid)
                        if child is not None:assert child['ppid']==proc.pid and Path(child['cmd'][0])==BACKEND
                log.write(json.dumps(dict(time=time.time(),**stats))+'\n');log.flush();time.sleep(5)
            assert all(p.poll()==0 for p in workers.values()) and len(list((RUN/'done').glob('*.json')))==len(m['complexes'])
        state['status']='complete'
    except BaseException as e:
        state.update(status='failed',failure=repr(e));raise
    finally:
        for p in workers.values():h.stop_process(p)
        state['gpu_end']=time.time();atomic(h.STATE,state);common.restore()
    sp.run([str(common.PY),str(D/'analyze_direct.py'),str(D),str(D/'direct_analysis')],check=True)


if __name__=='__main__':
    def stop(sig,frame):raise SystemExit(f'Signal {sig}')
    signal.signal(signal.SIGTERM,stop)
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True);launch=sub.add_parser('run');launch.add_argument('--approved',action='store_true');launch.add_argument('--cards',nargs='+',type=int,default=[3,4,7]);w=sub.add_parser('worker');w.add_argument('card',type=int);sub.add_parser('restore');args=parser.parse_args()
    if args.action=='run':run(args.cards,args.approved)
    elif args.action=='worker':worker(args.card)
    else:common.restore()
