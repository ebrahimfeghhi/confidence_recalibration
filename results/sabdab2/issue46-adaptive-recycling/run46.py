"""Adaptive recycling on the frozen cohort, with persistent native workers and resumable seed outputs."""
import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess as sp
import sys
import tempfile
import time
import uuid

import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue46-adaptive'
SHORT=F/'training_ready/issue44-short-diffusion'
sys.path[:0]=[str(F),str(SHORT),str(F/'training_ready/issue46-reference-free'),str(F/'training_ready/cuda-recycle-diffusion-timing'),str(Path.home()/'Protenix')]
from reference_free_agreement import model_groups, score_poses, unit_tests
from run import query,gpu_processes,gpu_idle,reserve_gpu,safety
from prepare import digest,atomic
from baseline46 import MASTER,SHA
from worker44 import decode, atoms, load_agreement, original_templates
from cuda_training_cache import prepare, pose_atoms

CARDS=(3,4,7)
HOLDERS=(3257638,1353048,1353052)
SEEDS=tuple(range(500000,500005))
PY=Path.home()/'Protenix/.venv/bin/python'
STOP=D/'stop_requested'

def score_policy(history,agreement):
    assert math.isfinite(agreement) and 0<=agreement<=1.000001
    agreement=min(agreement,1.)
    if not history:
        best,misses=agreement,0
    else:
        last=history[-1];best,misses=last['qualifying_best'],last['misses']
        # Roundoff at the exact mathematical boundary must not turn a qualifying gain into a miss.
        if agreement>=best+.05 or math.isclose(agreement,best+.05,rel_tol=0,abs_tol=2e-16):
            best,misses=agreement,0
        else:misses+=1
    reason='agreement' if agreement>.8 else 'patience' if misses>=2 else ''
    return dict(agreement=agreement,qualifying_best=best,misses=misses,stop_reason=reason)

def policy_tests():
    unit_tests()
    history=[]
    for a in [.51,.54,.58,.59,.61]:history.append(score_policy(history,a))
    assert [x['misses'] for x in history]==[0,1,0,1,2]
    assert history[-1]['stop_reason']=='patience'
    assert not score_policy([],.8)['stop_reason'] and score_policy([],.80000001)['stop_reason']=='agreement'
    assert score_policy([score_policy([],.55)],.60)['misses']==0
    assert score_policy([score_policy([],.55)],.599999)['misses']==1

def cohort():
    report=json.loads((D/'cached_baseline_report.json').read_text())
    assert digest(MASTER)==SHA and digest(D/'round_schedule.csv')==report['schedule_sha256']
    jobs={g['input_id']:g for g in model_groups()}
    schedule=list(csv.DictReader((D/'round_schedule.csv').open()))
    assert len(schedule)==2498 and len(jobs)==2499
    for entry in schedule:
        g=jobs[entry['input_id']]
        assert g['split']==entry['split'] and [r['seed'] for r in g['rows']]==list(SEEDS)
        g.update(round=int(entry['round']),cluster=entry['merged_group'])
    return [jobs[r['input_id']] for r in schedule]

def token_roles(g,path):
    mapping={}
    for role,groups in enumerate((g['ab_groups'],g['ag_groups'])):
        for group in groups:
            for chain in group:
                value=0
                for char in chain:
                    assert 'A'<=char<='Z'
                    value=26*value+ord(char)-64
                assert value not in mapping
                mapping[value]=role
    assert set(mapping)==set(range(1,len(mapping)+1))
    path.write_text(''.join(f'{a} {b}\n' for a,b in sorted(mapping.items())))

def prepare_features(row,folder):
    os.environ['PROTENIX_ROOT_DIR']=str(Path.home())
    prepare(Path(row['job']),folder,Path(row['featuriser']),Path.home()/'common/components.cif',row['seed'])
    r=json.loads((folder/'input_report.json').read_text())
    assert r['seed']==row['seed'] and r['tokens']==row['tokens'] and r['atoms']==row['atoms']
    return folder/'features'

def verify_pilot(g,row,temp,raw):
    ref=temp/'cached';ref.mkdir()
    decode(row,ref,keep_original=True)
    n=row['tokens'];a=np.memmap(ref/'pair.bf16',dtype='<u2',mode='r',shape=(n,n,256))
    b=np.memmap(raw/'pair10.bf16',dtype='<u2',mode='r',shape=a.shape)
    pair_exact=np.array_equal(a,b)
    norms=[];errors=[]
    for i in range(0,n,8):
        aa=(a[i:i+8].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
        bb=(b[i:i+8].astype(np.uint32)<<16).view(np.float32).astype(np.float64)
        norms.append(np.sum(aa*aa));errors.append(np.sum((aa-bb)**2))
    pair_rel=float(np.sqrt(sum(errors)/max(sum(norms),1e-30)))
    ss=np.fromfile(ref/'single.f32',dtype=np.float32);tt=np.fromfile(raw/'single10.f32',dtype=np.float32)
    single_exact=np.array_equal(ss,tt);single_rel=float(np.linalg.norm((ss-tt).astype('d'))/max(np.linalg.norm(ss.astype('d')),1e-30))
    _,members=load_agreement(row);old=original_templates(row,members,True)
    coords=np.load(ref/'original.npy',allow_pickle=False)
    with np.load(temp/'feature/native_head_features.npz',allow_pickle=False) as f:
        ids=[tuple(x) for x in f['atom_ids'].astype(str)]
    lookup={key:i for i,key in enumerate(ids)}
    original_scores={}
    import tarfile
    archive=Path(row['source_cache'])/'poses.tar.zst'
    wanted={f'pose_sample{i}_summary_confidences.json' for i in range(5)}
    with sp.Popen(['zstd','-qdc',str(archive)],stdout=sp.PIPE) as p:
        with tarfile.open(fileobj=p.stdout,mode='r|') as tar:
            for member in tar:
                if member.name in wanted:original_scores[member.name]=json.load(tar.extractfile(member))['iptm']
        p.stdout.close();assert p.wait()==0
    assert set(original_scores)==wanted
    max_diffs=[];rmsd=[];score_ok=[];scores=[]
    for i in range(5):
        names,xyz=pose_atoms(raw/f'pose_sample{i}.cif')
        old_names,old_xyz=atoms(old[i])
        assert names==old_names and set(names)==set(lookup)
        expected=coords[i,[lookup[x] for x in names]]
        assert np.max(np.abs(expected-old_xyz))<=.001
        diff=xyz-expected
        max_diffs.append(float(np.abs(diff).max()));rmsd.append(float(np.sqrt(np.mean(np.sum(diff*diff,axis=1)))))
        q=json.loads((raw/f'pose_sample{i}_summary_confidences.json').read_text())
        v=original_scores[f'pose_sample{i}_summary_confidences.json'];score_ok.append(float(f'{q["iptm_raw"]:.2f}')==v)
        scores.append([v,q['iptm'],q['iptm_raw']])
    return dict(input_id=g['input_id'],seed=row['seed'],tokens=n,pair_exact=pair_exact,single_exact=single_exact,
                pair_relative_l2=pair_rel,single_relative_l2=single_rel,coordinate_max_abs_difference=max_diffs,
                coordinate_rmsd=rmsd,original_precision_matches=score_ok,global_iptm=scores,
                passed=pair_rel<=.002 and single_rel<=.002 and max(rmsd)<=.02 and all(score_ok))

class Server:
    def __init__(self,card,holder,preparation_pool):
        self.preparation_pool=preparation_pool
        self.card=card;self.holder=holder;self.uuid=query(card,'uuid')[0].strip();self.folder=D/'workers'/str(card)/uuid.uuid4().hex
        self.folder.mkdir(parents=True);self.reservation=reserve_gpu(D,F,self.uuid,holder);self.verify=self.reservation.__enter__()
        gpu_idle(self.uuid,holder)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=self.uuid,CUDA_CACHE_PATH=str(D/'cuda-cache'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        (D/'cuda-cache').mkdir(exist_ok=True)
        with (self.folder/'server.log').open('w') as log:
            self.process=sp.Popen([str(D/'backend/cf-af3'),'-',f'--serve={self.folder}',f'--bundle={F}/cuda_weights/af3am-protenix2',
                                   '--family=protenix2','--fast','--memory=90','--poses-and-scores-only'],env=env,stdout=log,stderr=sp.STDOUT)
    def check(self):
        self.verify()
        assert self.process.poll() is None,f'CUDA worker {self.card} exited: {self.folder}'
        assert set(gpu_processes(self.uuid))<={self.process.pid,self.holder}
    def close(self):
        try:
            if self.process.poll() is None:
                (self.folder/'quit.job').write_text('quit\n')
                try:self.process.wait(10)
                except sp.TimeoutExpired:
                    self.process.terminate()
                    try:self.process.wait(10)
                    except sp.TimeoutExpired:self.process.kill();self.process.wait()
        finally:self.reservation.__exit__(None,None,None)
    def run(self,g,row,pilot=False):
        key=f'{g["input_id"]}-s{row["seed"]}'
        dest=D/('pilot' if pilot else 'final')/key
        if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
        if dest.exists():raise RuntimeError(f'Uncommitted result {dest}')
        start=time.monotonic()
        scratch=D/'scratch';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=key+'-',dir=scratch) as td:
            folder=Path(td);raw=folder/'ready';raw.mkdir()
            token_roles(g,raw/'roles.txt')
            feature=self.preparation_pool.submit(prepare_features,row,folder/'feature').result()
            feature_seconds=time.monotonic()-start
            name=key+('-pilot' if pilot else '')+'-'+uuid.uuid4().hex[:8]
            job=self.folder/(name+'.job');log=self.folder/(name+'.log');done=self.folder/(name+'.done')
            job_tmp=job.with_suffix('.tmp')
            job_tmp.write_text(f'{feature}\n--out={raw/"pose.cif"}\n--adaptive-dir={raw}\n--steps=200\n--samples=5\n--seed={row["seed"]}\n--recycles={9 if pilot else 19}\n'+('--adaptive-pilot\n' if pilot else ''))
            job_tmp.rename(job)
            history=[];gpu_started=time.monotonic();checked=0.
            while not done.exists():
                if STOP.exists():raise RuntimeError('Stop requested')
                if time.monotonic()-gpu_started>1800:raise TimeoutError(f'Native job timed out: {name}')
                if time.monotonic()-checked>5:self.check();checked=time.monotonic()
                pass_no=2+2*len(history)
                ready=raw/f'probe{pass_no}.ready'
                if ready.exists() and ready.stat().st_size:
                    probestart=time.monotonic()
                    paths=[raw/f'probe{pass_no}-{i}.cif' for i in range(5)]
                    agreement=score_poses(paths,g['ab_groups'],g['ag_groups'])
                    policy=score_policy(history,agreement['mean'])
                    history.append(dict(pass_no=pass_no,**policy,details=agreement,probe_seconds=float(ready.read_text()),cpu_seconds=time.monotonic()-probestart,
                                        noise_seeds=[row['seed']+(1<<63)+(i<<32) for i in range(5)]))
                    atomic(raw/'probes.json',history)
                    decision=raw/f'probe{pass_no}.decision';tmp=decision.with_suffix('.tmp');tmp.write_text('1\n' if policy['stop_reason'] else '0\n');tmp.rename(decision)
                    for path in paths:path.unlink()
                else:time.sleep(.04)
            assert done.read_text().strip()=='0',log.read_text()[-4000:]
            diagnostics=list(csv.DictReader((raw/'diagnostics.csv').open(),fieldnames=['pass_no','trunk_s','diagnostic_s','entropy','distogram_change','interface_pairs']))
            depth=len(diagnostics)
            assert [int(x['pass_no']) for x in diagnostics]==list(range(1,depth+1))
            assert all(math.isfinite(float(x['entropy'])) and float(x['interface_pairs'])>0 for x in diagnostics)
            assert not diagnostics[0]['distogram_change'] and all(math.isfinite(float(x['distogram_change'])) for x in diagnostics[1:])
            assert depth==10 if pilot else (depth==20 or depth==history[-1]['pass_no'] and bool(history[-1]['stop_reason']))
            assert [h['pass_no'] for h in history]==list(range(2,min(depth,18)+1,2))
            for h in history:h['cpu_wait_seconds']=float((raw/f'probe{h["pass_no"]}.wait').read_text())
            atomic(raw/'probes.json',history)
            verification=verify_pilot(g,row,folder,raw) if pilot else None
            # Keep only unique samples. No pair representations are retained.
            for name2 in ('pose.cif','pose_summary_confidences.json','pose_ranking_scores.csv','pair10.bf16','single10.f32'):
                (raw/name2).unlink(missing_ok=True)
            samples=[]
            for i in range(5):
                path=raw/f'pose_sample{i}.cif';summary=raw/f'pose_sample{i}_summary_confidences.json'
                q=json.loads(summary.read_text())
                assert math.isfinite(q['iptm_raw']) and 0<=q['iptm_raw']<=1 and q['iptm']==float(f'{q["iptm_raw"]:.4f}')
                samples.append(dict(sample_id=i,diffusion_seed=row['seed']+(i<<32),pose_cif=str(dest/path.name),summary_confidences=str(dest/summary.name),
                                    global_iptm=q['iptm'],global_iptm_raw=q['iptm_raw'],coordinate_sha256=digest(path)))
            atomic(raw/'pose-index.json',dict(seed=row['seed'],poses=samples))
            shutil.copy2(log,raw/'fold.log')
            match=re.search(r'fold 1: trunk ([\d.]+) ms \((\d+) passes\), diffusion ([\d.]+) ms \(200 steps x 5\), confidence ([\d.]+) ms, total ([\d.]+) ms',log.read_text())
            assert match and int(match[2])==depth
            report=dict(input_id=g['input_id'],split=g['split'],round=g['round'],cluster=g['cluster'],seed=row['seed'],tokens=row['tokens'],depth=depth,
                        stop_reason='fixed_pilot' if pilot else 'cap' if depth==20 else history[-1]['stop_reason'],
                        feature_s=feature_seconds,job_s=time.monotonic()-gpu_started,wall_s=time.monotonic()-start,
                        final_diffusion_s=float(match[3])/1000,confidence_s=float(match[4])/1000,
                        trunk_s=sum(float(x['trunk_s']) for x in diagnostics),diagnostic_s=sum(float(x['diagnostic_s']) for x in diagnostics),
                        probe_s=sum(x['probe_seconds'] for x in history),cpu_agreement_s=sum(x['cpu_seconds'] for x in history),
                        cpu_wait_s=sum(x['cpu_wait_seconds'] for x in history),verification=verification)
            atomic(raw/'complete.json',report)
            dest.parent.mkdir(exist_ok=True);raw.rename(dest)
            print('SEED_DONE',json.dumps(report),flush=True)
            if pilot:assert verification['passed'],verification
            return report

def run(gpus,holders,pilot_only=False):
    # torch's CPU pool is shared across host threads; each score_poses call is local.
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    policy_tests();jobs=cohort()
    solar=[];prev=None
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as preparation_pool, ThreadPoolExecutor(max_workers=3) as pool:
        try:
            for card,holder in zip(gpus,holders):solar.append(Server(card,holder,preparation_pool))
            chosen=[]
            for size in (250,750,1500):
                g=min((g for g in jobs if g not in chosen),key=lambda g:abs(g['tokens']-size));chosen.append(g)
            futures=[pool.submit(server.run,g,g['rows'][0],True) for server,g in zip(solar,chosen)]
            for future in futures:future.result()
            atomic(D/'pilot_verified.json',dict(time=time.time(),pilots=[x.result() for x in futures],backend_sha256=digest(D/'backend/cf-af3')))
            if pilot_only:return
            rounds=defaultdict(list)
            for g in jobs:
                for row in g['rows']:rounds[g['round']].append((g,row))
            for round_no,tasks in sorted(rounds.items()):
                # Dispatch larger seeds first within each frozen round to avoid a long tail.
                tasks.sort(key=lambda v:(-v[1]['tokens'],v[0]['input_id'],v[1]['seed']))
                tasks=iter(tasks);active={}
                def assign(server):
                    for g,row in tasks:
                        if (D/'final'/f'{g["input_id"]}-s{row["seed"]}'/'complete.json').is_file():continue
                        active[pool.submit(server.run,g,row)]=server;break
                for server in solar:assign(server)
                start=time.monotonic()
                while active:
                    completed,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                    for future in completed:
                        server=active.pop(future);future.result();assign(server)
                    if STOP.exists():raise RuntimeError('Stop requested')
                    now=time.monotonic()
                    if prev is None or now-prev[0]>=10:
                        prev,resources=safety(prev)
                        atomic(D/'progress.json',dict(time=time.time(),round=round_no,completed_seeds=len(list((D/'final').glob('*/complete.json'))),target_seeds=12490,resources=resources))
                print('ROUND_GENERATED',round_no,'seconds',time.monotonic()-start,flush=True)
                atomic(D/'round_generated.json',dict(round=round_no,time=time.time()))
            atomic(D/'generation_finished.json',dict(time=time.time(),seeds=len(list((D/'final').glob('*/complete.json')))))
        finally:
            STOP.touch()
            for server in solar:server.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--feature-preflight',action='store_true');p.add_argument('--pilot-only',action='store_true');a=p.parse_args()
    if a.feature_preflight:
        policy_tests();jobs=cohort()
        chosen=[min(jobs,key=lambda g:abs(g['tokens']-size)) for size in (250,750,1500)]
        with tempfile.TemporaryDirectory(dir=D/'scratch') as t, ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context("spawn")) as pool:
            futures=[pool.submit(prepare_features,g['rows'][0],Path(t)/str(i)) for i,g in enumerate(chosen)]
            for future in futures:assert future.result().is_dir()
        print('PASS: independently prepared all three pilot inputs',flush=True)
    elif a.preflight:
        policy_tests();jobs=cohort();print('PASS:',len(jobs),'inputs,',sum(len(x['rows']) for x in jobs),'seeds; round1',sum(x['round']==1 for x in jobs))
    else:
        if STOP.exists():STOP.unlink()
        def stopped(sig,frame):STOP.touch();raise SystemExit(f'Signal {sig}')
        signal.signal(signal.SIGTERM,stopped)
        run(CARDS,HOLDERS,a.pilot_only)
