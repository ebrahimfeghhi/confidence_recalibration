"""Run the prepared benchmark on one explicitly approved, otherwise idle CUDA GPU."""
import argparse
import csv
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
from tempfile import TemporaryDirectory
import time

import numpy as np
from prepare import atomic, digest

FOLD_LINE = re.compile(r'fold\s+\d+:\s+trunk\s+([\d.]+)\s+ms\s+\((\d+) passes\), diffusion\s+([\d.]+)\s+ms\s+\((\d+) steps x (\d+)\), confidence\s+([\d.]+)\s+ms, total\s+([\d.]+)\s+ms')
PASS_LINE = re.compile(r'BENCHMARK_PASS\s+(\d+)\s+wall_ms\s+([\d.]+)')


def query(card, fields):
    return sp.check_output(['nvidia-smi','-i',str(card),f'--query-gpu={fields}','--format=csv,noheader,nounits'],text=True,timeout=15).strip().split(',')


def gpu_processes(uuid):
    text=sp.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15)
    rows={}
    for line in text.splitlines():
        pieces=[v.strip() for v in line.split(',')]
        if len(pieces)==2 and pieces[0].isdigit() and pieces[1].isdigit():rows[int(pieces[0])]=int(pieces[1])
        elif line.strip() and 'No running processes found' not in line:raise RuntimeError(f'Unable to verify GPU process listing: {line}')
    return rows


def gpu_idle(uuid,holder):
    allowed={holder} if holder is not None else set()
    idle_samples=0;deadline=time.monotonic()+20
    while idle_samples<3:
        proc=gpu_processes(uuid)
        assert set(proc)<=allowed and all(v<=2048 for v in proc.values()),f'GPU occupied: {proc}'
        if holder is not None:assert holder in proc,'The chosen GPU holder is absent.'
        idle_samples=idle_samples+1 if float(query(uuid,'utilization.gpu')[0])<=5 else 0
        if time.monotonic()>deadline:raise RuntimeError('Selected GPU did not reach sustained idle utilization.')
        time.sleep(2)


def check_paused_worker(state_path, uuid, holder, lock_path, check_lock=False):
    state=json.loads(state_path.read_text())
    assert state['status']=='benchmark' and not state['restored']
    records=[r for r in state['cards'].values() if r.get('uuid')==uuid and r['holder_pid']==holder]
    assert len(records)==1 and records[0]['status']=='paused_at_completed_export'
    record=records[0]
    pid=record['worker_pid']
    proc=Path(f'/proc/{pid}')
    fields=(proc/'stat').read_text().rsplit(') ',1)[1].split()
    assert fields[0]=='T' and int(fields[19])==record['worker_start'], 'The reserved folding worker is no longer suspended.'
    if check_lock:
        rows=json.loads(sp.check_output(['lslocks','--json','--notruncate','-o','PID,PATH'],text=True,timeout=15))['locks']
        owners={int(r['pid']) for r in rows if r.get('path')==str(lock_path)}
        assert owners=={pid}, f'Unexpected lock owners: {owners}'


@contextmanager
def reserve_gpu(out, fold, uuid, holder):
    lockdir=fold/'train_generation/locks'
    lockdir.mkdir(exist_ok=True)
    lock_path=lockdir/f'{uuid}.lock'
    state_path=out/'handoff/state.json'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            # The managed handoff intentionally retains the suspended folding parent's lock.
            check_paused_worker(state_path,uuid,holder,lock_path,check_lock=True)
            yield lambda: check_paused_worker(state_path,uuid,holder,lock_path)
        else:
            yield lambda: None


def parse_log(text,steps,samples=30,passes=2):
    found=FOLD_LINE.findall(text);assert len(found)==1, f'Expected exactly one fold record, got {len(found)}'
    total_trunk,npasse,diff,nstep,nsample,conf,total=found[0]
    assert (int(npasse),int(nstep),int(nsample))==(passes,steps,samples)
    timed=[(int(a),float(b)) for a,b in PASS_LINE.findall(text)]
    assert [a for a,_ in timed]==list(range(1,passes+1))
    return dict(initial_trunk_ms=timed[0][1],recycle_update_ms=timed[1][1],diffusion_ms=float(diff),confidence_ms=float(conf),diffusion_plus_confidence_ms=float(diff)+float(conf),native_total_with_capture_ms=float(total),native_trunk_with_capture_ms=float(total_trunk))


def pair_files(path):
    pair=[p for p in (path/'pair.bf16',path/'pair.f32') if p.is_file()]
    assert len(pair)==1 and (path/'single.f32').is_file()
    return pair[0],path/'single.f32'


def f32(x):
    return (x.astype(np.uint32)<<16).view(np.float32) if x.dtype==np.uint16 else x


def compare_tensor(a,b):
    ha,hb=digest(a),digest(b)
    if ha==hb and a.suffix==b.suffix:return dict(exact=True,relative_l2=0.,first_sha256=ha,second_sha256=hb)
    x=np.memmap(a,mode='r',dtype='<u2' if a.suffix=='.bf16' else '<f4');y=np.memmap(b,mode='r',dtype='<u2' if b.suffix=='.bf16' else '<f4');assert len(x)==len(y)
    ss=0.;den=0.
    for i in range(0,len(x),2**20):
        u=f32(x[i:i+2**20]).astype(float);v=f32(y[i:i+2**20]).astype(float);assert np.isfinite(u).all() and np.isfinite(v).all()
        ss+=float(np.sum((v-u)**2));den+=float(np.sum(u*u))
    return dict(exact=False,relative_l2=float(np.sqrt(ss/max(den,1e-30))),first_sha256=ha,second_sha256=hb)


def safety(previous):
    cg=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
    now=time.monotonic();ram=int((cg/'memory.current').read_text())
    host=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    cpu=int((cg/'cpu.stat').read_text().splitlines()[0].split()[1]);ticks=np.array([int(v) for v in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    cores=0.;host_free=float(os.cpu_count())
    if previous is not None:
        dt=now-previous[0];delta=ticks-previous[2];cores=(cpu-previous[1])/1e6/dt;host_free-=(delta.sum()-delta[3]-delta[4])/os.sysconf('SC_CLK_TCK')/dt
    row=next(line.split() for line in sp.check_output(['quota','-w'],text=True).splitlines() if '/dev/' in line)
    free=(int(row[3])-int(row[1].rstrip('*')))*1024
    assert ram<190e9 and host>200e9 and free>100e9 and cores<64 and host_free>50,(ram,host,free,cores,host_free)
    return (now,cpu,ticks),dict(account_ram_bytes=ram,host_available_bytes=host,quota_headroom_bytes=free,account_cpu_cores=cores,host_free_cores=host_free)


def run_condition(out,fold,item,steps,uuid,holder,temp,log,verify_reservation):
    image=temp/f'steps{steps}';image.mkdir();cap=image/'capture';cap.mkdir()
    feat=out/'inputs'/item['input_id']/'features'
    cmd=[str(out/'backend/cf-af3'),str(feat),f'--bundle={fold}/cuda_weights/af3am-protenix2','--family=protenix2','--fast','--memory=90',f'--seed={item["seed"]}','--recycles=1',f'--steps={steps}','--samples=30','--poses-and-scores-only',f'--out={image}/pose.cif']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=uuid,CUDA_CACHE_PATH=str(out/'cuda-cache'),PROTENIX_BENCHMARK_DIR=str(cap),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR=str(image));(out/'cuda-cache').mkdir(exist_ok=True)
    verify_reservation();gpu_idle(uuid,holder);memory_before=int(query(uuid,'memory.used')[0]);peak_memory=memory_before;peak_process=0;measurements=0;start=time.monotonic();prior=0;previous=None;resource_samples=[]
    with log.open('w') as f:
        process=sp.Popen(cmd,env=env,stdout=f,stderr=sp.STDOUT)
        try:
            while process.poll() is None:
                verify_reservation()
                procs=gpu_processes(uuid);allowed={process.pid} | ({holder} if holder is not None else set())
                assert set(procs)<=allowed,f'Unexpected GPU process during benchmark: {procs}'
                peak_memory=max(peak_memory,int(query(uuid,'memory.used')[0]));peak_process=max(peak_process,procs.get(process.pid,0));measurements+=1
                now=time.monotonic()
                if now-prior>=5:
                    previous,resource=safety(previous);resource_samples.append(resource);prior=now
                if now-start>1800:raise TimeoutError('Native timing run exceeded 30 minutes.')
                time.sleep(.35)
            if process.returncode:raise RuntimeError(f'CUDA benchmark failed, inspect {log}')
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(10)
                except sp.TimeoutExpired:process.kill();process.wait()
    wall=time.monotonic()-start
    for i in range(30):
        for name in (f'pose_sample{i}.cif',f'pose_sample{i}_summary_confidences.json'):
            assert (image/name).stat().st_size>0
    metrics=parse_log(log.read_text(),steps)
    metrics.update(steps=steps,poses=30,wall_seconds_including_io=wall,peak_card_memory_mib_sampled=peak_memory,baseline_card_memory_mib=memory_before,peak_process_memory_mib_sampled=peak_process,gpu_memory_samples=measurements,peak_account_ram_bytes=max(x['account_ram_bytes'] for x in resource_samples),peak_account_cpu_cores=max(x['account_cpu_cores'] for x in resource_samples),min_host_free_cores=min(x['host_free_cores'] for x in resource_samples))
    pair_files(cap);return metrics,cap


def report(out):
    records=[];checks=[]
    for p in sorted((out/'results').glob('*/complete.json')):
        z=json.loads(p.read_text());assert z['trunk_matched'];checks.append([z['input_id'],z['target_tokens'],z['actual_tokens'],z['trunk_pair']['relative_l2'],z['trunk_single']['relative_l2'],z['trunk_pair']['exact'],z['trunk_single']['exact']])
        for m in z['timings']:records.append(dict(input_id=z['input_id'],target_tokens=z['target_tokens'],actual_tokens=z['actual_tokens'],replicate=z['replicate'],**m))
    if not records:return
    with (out/'timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (out/'trunk_consistency.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['input_id','target_tokens','actual_tokens','pair_relative_l2','single_relative_l2','pair_exact','single_exact']);w.writerows(checks)
    grouped=[]
    for target in sorted({r['target_tokens'] for r in records}):
        for steps in [20,200]:
            rows=[r for r in records if r['target_tokens']==target and r['steps']==steps]
            for metric in ['initial_trunk_ms','recycle_update_ms','diffusion_ms','confidence_ms','diffusion_plus_confidence_ms','peak_process_memory_mib_sampled']:
                a=np.asarray([r[metric] for r in rows],float)
                grouped.append([target,steps,len(a),min(r['actual_tokens'] for r in rows),max(r['actual_tokens'] for r in rows),metric,a.mean(),a.std(ddof=1) if len(a)>1 else '',np.median(a),a.min(),a.max()])
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['target_tokens','denoising_steps','independent_inputs','min_actual_tokens','max_actual_tokens','metric','mean','sample_sd','median','min','max']);w.writerows(grouped)
    # The two recycle timings per input are technical repeats; aggregate the input means separately.
    with (out/'recycling_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['target_tokens','independent_inputs','initial_trunk_mean_ms','initial_trunk_sd_ms','recycle_mean_ms','recycle_sd_ms'])
        for target in sorted({r['target_tokens'] for r in records}):
            ids=sorted({r['input_id'] for r in records if r['target_tokens']==target});v=np.array([[np.mean([r[m] for r in records if r['input_id']==i]) for m in ('initial_trunk_ms','recycle_update_ms')] for i in ids]);sd=v.std(axis=0,ddof=1) if len(ids)>1 else ['', ''];w.writerow([target,len(ids),v[:,0].mean(),sd[0],v[:,1].mean(),sd[1]])


def run(out,fold,gpu,holder,replicate=None):
    path=out/'manifest.json';assert digest(path)==(out/'manifest.sha256').read_text().strip();m=json.loads(path.read_text());assert len(m['selected'])==18
    assert digest(out/'backend/cf-af3')==m['binary_sha256'] and digest(fold/'cuda_weights/af3am-protenix2/protenix2.int8.bin.zst')==m['weights_sha256']
    uuid,name,cap,memory=[r.strip() for r in query(gpu,'uuid,name,compute_cap,memory.total')];assert cap=='12.0' and int(memory)>90000
    print('GPU',uuid,name,'compute capability',cap,'total memory MiB',memory,flush=True)
    # Acquire the project lock, or verify ownership by the exact suspended folding parent.
    with reserve_gpu(out,fold,uuid,holder) as verify_reservation:
        gpu_idle(uuid,holder);(out/'results').mkdir(exist_ok=True);(out/'scratch').mkdir(exist_ok=True)
        envfile=out/('gpu_environment.json' if replicate is None else f'gpu_environment_rep{replicate}.json')
        atomic(envfile,dict(uuid=uuid,name=name,compute_capability=cap,memory_total_mib=int(memory),holder=holder,nvidia_smi=sp.check_output(['nvidia-smi'],text=True),run_started=time.time(),manifest_sha256=digest(path)))
        selected=[r for r in m['selected'] if replicate is None or r['replicate']==replicate]
        for j,item in enumerate(selected):
            dest=out/'results'/item['input_id'];dest.mkdir(exist_ok=True)
            if (dest/'complete.json').exists():
                assert json.loads((dest/'complete.json').read_text())['manifest_sha256']==digest(path);continue
            for n,h in item['features_sha256'].items():assert digest(out/'inputs'/item['input_id']/'features'/n)==h
            # Alternate condition order across independent inputs, controlling order effects.
            order=(20,200) if (j+(replicate or 0))%2==0 else (200,20);times=[];caps=[]
            with TemporaryDirectory(prefix=item['input_id']+'-',dir=out/'scratch') as td:
                for steps in order:
                    timing,capture=run_condition(out,fold,item,steps,uuid,holder,Path(td),dest/f'fold_{steps}.log',verify_reservation);timing.update(gpu_uuid=uuid,gpu_name=name);times.append(timing);caps.append(capture)
                a,b=map(pair_files,caps);pair=compare_tensor(a[0],b[0]);single=compare_tensor(a[1],b[1]);matched=pair['relative_l2']<=.002 and single['relative_l2']<=.002
                rec=dict(input_id=item['input_id'],target_tokens=item['target_tokens'],actual_tokens=item['actual_tokens'],replicate=item['replicate'],timings=sorted(times,key=lambda v:v['steps']),trunk_pair=pair,trunk_single=single,trunk_matched=matched,manifest_sha256=digest(path))
                if not matched:
                    atomic(dest/'trunk_mismatch.json',rec);raise RuntimeError('The two trunk states differ materially; fixed-trunk timings are not comparable.')
                atomic(dest/'complete.json',rec)
            print(item['target_tokens'],item['actual_tokens'],[(x['steps'],x['diffusion_ms']) for x in times],flush=True)
            if replicate is None:report(out)
    assert all((out/'results'/r['input_id']/'complete.json').is_file() for r in selected)
    if replicate is None:report(out)


if __name__=='__main__':
    def interrupted(sig,frame):raise SystemExit(f'Benchmark interrupted by signal {sig}')
    signal.signal(signal.SIGTERM,interrupted)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('fold_root',type=Path);p.add_argument('--gpu');p.add_argument('--holder-pid',type=int);p.add_argument('--replicate',type=int,choices=[1,2,3]);p.add_argument('--summarize-only',action='store_true');p.add_argument('--approved',action='store_true');a=p.parse_args()
    if a.summarize_only:report(a.output.resolve())
    else:
        assert a.approved and a.gpu is not None,'Benchmark launch requires explicit approval and a GPU'
        run(a.output.resolve(),a.fold_root.resolve(),a.gpu,a.holder_pid,a.replicate)
