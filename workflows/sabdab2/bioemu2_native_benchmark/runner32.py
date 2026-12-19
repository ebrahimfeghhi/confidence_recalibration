"""Measure exactly 90 native direct endpoints with one persistent GPU worker."""
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess as sp
import sys
import threading
import time
from stage32 import D, PREVIOUS, F, sha, verify, static_identity

helper=Path.home()/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot/handoff.py'
spec=importlib.util.spec_from_file_location('handoff',helper)
h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
h.OUTPUT=D/'run';h.OUTPUT.mkdir(exist_ok=True);h.STATE=h.OUTPUT/'handoff.json';h.PILOT='bioemu2-native32-benchmark.service'
CG=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')


def percentile(values,q):
    values=sorted(values); i=(len(values)-1)*q; lo=int(i);return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(i-lo)


def preflight():
    pre=json.loads((D/'preflight.json').read_text());prior=json.loads((PREVIOUS/'run/results.json').read_text())
    assert len(pre['groups'])==3 and [g['size'] for g in pre['groups']]==['small','medium','large']
    verify(PREVIOUS/'weights/af3am-bioemu2/bioemu2.int8.bin.zst',pre['weight_sha256'])
    assert sp.check_output(['git','-C',str(D/'source'),'rev-parse','HEAD'],text=True).strip()==pre['source_revision']
    assert (D/'source/cf-bioemu2').stat().st_mtime>(D/'source/bioemu2/src/bioemu2.cu').stat().st_mtime
    for group in pre['groups']:
        name=group['size'];poses=group['poses'];assert poses[0]['sample']==group['sample'] and sorted(p['sample'] for p in poses)==list(range(30));assert len(set(p['rng_seed'] for p in poses))==30
        for p in poses:
            dst=D/'inputs'/name/f'{p["sample"]:02d}';verify(dst/'original.cif',p['source_sha256']);verify(dst/'features/model.bin',p['feature_bin_sha256']);verify(dst/'features/model.idx',p['feature_idx_sha256'])
        anchor=next(p for p in prior['endpoints'] if p['size']==name);verify(Path(anchor['endpoint']),anchor['endpoint_sha256'])
    return pre,prior


def pdb_coords(path):
    coords=[];keys=[]
    for line in path.read_text().splitlines():
        if line.startswith(('ATOM  ','HETATM')):
            key=(line[21],int(line[22:26]),line[12:16].strip());xyz=tuple(float(line[i:i+8]) for i in (30,38,46));assert all(map(math.isfinite,xyz));keys.append(key);coords.append(xyz)
    assert len(keys)==len(set(keys)) and coords
    return keys,coords


def endpoint_checks(path,feature,source_row,anchor_path=None):
    assert sorted(p.name for p in path.parent.glob('*.pdb'))==[path.name]
    expected=[(a[1],a[2],a[4]) for a in json.loads((feature/'confidence.template.json').read_text())['atoms']]
    keys,coords=pdb_coords(path);assert keys==expected
    output={'endpoint_sha256':sha(path),'endpoint_atoms':len(keys),'endpoint':str(path)}
    if anchor_path:
        prev_keys,prev_coords=pdb_coords(anchor_path);assert keys==prev_keys
        d=[sum((a-b)**2 for a,b in zip(x,y)) for x,y in zip(coords,prev_coords)]
        output['anchor_rmsd_angstrom']=math.sqrt(sum(d)/len(d));output['anchor_max_atom_deviation_angstrom']=math.sqrt(max(d));output['anchor_max_coordinate_deviation_angstrom']=max(abs(a-b) for x,y in zip(coords,prev_coords) for a,b in zip(x,y))
    return output


class Monitor:
    def __init__(self,record,worker):
        self.record=record;self.worker=worker;self.stop=threading.Event();self.failure=None;self.points=[];self.thread=threading.Thread(target=self.run,daemon=True)
    def run(self):
        previous=None
        try:
            with (h.OUTPUT/'telemetry.jsonl').open('w') as out:
                while not self.stop.is_set() and self.worker.poll() is None:
                    now=time.monotonic();ram=int((CG/'memory.current').read_text());cpu=int((CG/'cpu.stat').read_text().splitlines()[0].split()[1]);avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'));cores=(cpu-previous[1])/1e6/(now-previous[0]) if previous else 0;previous=(now,cpu)
                    g=h.gpu_status()[self.record['card']];assert g['pids']<={self.record['holder_pid'],self.worker.pid},g
                    raw=h.command('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits');mem=max([int(m.strip()) for u,p,m in csv.reader(raw.splitlines()) if u.strip()==self.record['uuid'] and p.strip()==str(self.worker.pid) and m.strip().isdigit()] or [0])
                    point={'time':now,'account_ram_bytes':ram,'available_ram_bytes':avail,'account_cores':cores,'process_vram_mib':mem,'card_vram_mib':g['memory_mib'],'utilization':g['utilization']};self.points.append(point);out.write(json.dumps(point)+'\n');out.flush()
                    assert ram<190e9 and avail>120e9 and cores<64 and g['memory_mib']<90000,point
                    if not h.active(h.UNIT):raise RuntimeError('Folding service ceased to be active')
                    self.stop.wait(.30)
        except BaseException as exc:self.failure=exc
    def check(self):
        if self.failure is not None:raise RuntimeError(f'Resource/folding check failed: {self.failure}')
        if self.worker.poll() is not None:raise RuntimeError(f'Native worker terminated: {self.worker.returncode}')
    def coverage(self,started,ended):
        return max((p['process_vram_mib'] for p in self.points if started<=p['time']<=ended),default=0)


def wait_for(condition,monitor,seconds):
    deadline=time.monotonic()+seconds
    while not condition():
        monitor.check()
        if time.monotonic()>deadline:raise RuntimeError('Native worker timed out')
        time.sleep(.02)
    monitor.check()


def native_job(group,pose,worker_dir,monitor,anchor_path):
    name=group['size'];sample=pose['sample'];job_id=f'{name}-{sample:02d}';dst=D/'inputs'/name/f'{sample:02d}';feature=dst/'features';out_dir=h.OUTPUT/'endpoints'/name/f'{sample:02d}';out_dir.mkdir(parents=True);path=out_dir/'endpoint.pdb'
    args=[f'--out={path}','--samples=1','--sampler=edm','--steps=200','--passes=4','--step-scale=1.0',f'--seed={pose["rng_seed"]}']
    job=worker_dir/f'{job_id}.job';temp=job.with_suffix('.tmp');temp.write_text(str(feature)+'\n'+'\n'.join(args)+'\n');started=time.monotonic();temp.replace(job)
    done=worker_dir/f'{job_id}.done';wait_for(done.exists,monitor,120);ended=time.monotonic();log=worker_dir/f'{job_id}.log';content=log.read_text();assert done.read_text().strip()=='0',content[-2000:]
    sampler=re.search(r'sampler ([\d.]+) ms \((\d+) sample\(s\), (\d+) steps\)',content);assert sampler and sampler.groups()[1:]==('1','200'),content[-2000:]
    expected_hit=sample!=group['sample'];cache=re.search(r'trunk cache (hit|miss) \(hits=(\d+), misses=(\d+)\)',content);assert cache and (cache.group(1)=='hit')==expected_hit
    times={key:float(m.group(1))/1000 for key in ['inputs','trunk','static context','sampler','trunk cache store','trunk cache restore'] if (m:=re.search(r'^'+key+r' ([\d.]+) ms',content,re.M))}
    assert ('trunk' in times)==(not expected_hit)
    for label in ['trunk','sampler']:
        if (m:=re.search(r'memory\s+'+label+r'\s+([\d.]+) GB in use',content)):times[label+'_native_memory_gb']=float(m.group(1))
    return dict(pose,size=name,wall_seconds=ended-started,started=started,ended=ended,cache=cache.group(1),cumulative_hits=int(cache.group(2)),cumulative_misses=int(cache.group(3)),phase_seconds=times,peak_process_vram_mib=monitor.coverage(started,ended),**endpoint_checks(path,feature,pose,anchor_path if not expected_hit else None))


def write_results(report):
    h.atomic(h.OUTPUT/'results.json',report)


def run():
    if h.STATE.exists():raise RuntimeError('Existing handoff state; refusing another benchmark')
    pre,prior=preflight()
    # Keep the separate restoration timer armed before suspending the worker.
    assert h.active(h.UNIT) and h.active('bioemu2-native32-fallback.timer')
    state={'before':h.snapshot(),'cards':{},'restored':False,'status':'starting'};h.atomic(h.STATE,state)
    report={'source_revision':pre['source_revision'],'patch_sha256':sha(D/'trunk-cache.patch'),'binary_sha256':sha(D/'source/cf-bioemu2'),'weight_sha256':pre['weight_sha256'],'gpu_card':3,'gpu_name':h.command('nvidia-smi','-i','3','--query-gpu=name','--format=csv,noheader'),'groups':[],'endpoints':[],'cache_storage':'host raw trunk outputs, exact static input comparison','precision':'#31 native int8 weights, default fast f16/bf16, FP8 disabled'}
    worker=None;monitor=None
    try:
        record=h.pause_card(3,state);state['status']='running';h.atomic(h.STATE,state);report['gpu_uuid']=record['uuid'];worker_dir=h.OUTPUT/'worker';worker_dir.mkdir()
        env=h.worker_env(record);env.update(TMPDIR=str(D/'tmp'),CUDA_CACHE_PATH=str(D/'cuda-cache'));Path(env['TMPDIR']).mkdir(exist_ok=True);Path(env['CUDA_CACHE_PATH']).mkdir(exist_ok=True)
        command=[str(D/'source/cf-bioemu2'),str(worker_dir),f'--weights={PREVIOUS}/weights/af3am-bioemu2',f'--serve={worker_dir}','--cache-trunk','--samples=1','--steps=200','--passes=4','--sampler=edm','--step-scale=1.0','--no-fp8','--mem'];report['worker_command']=command
        startup_log=h.OUTPUT/'worker.log';start=time.monotonic()
        with startup_log.open('wb') as stream:worker=sp.Popen(command,stdout=stream,stderr=sp.STDOUT,env=env,cwd=D/'source',start_new_session=True)
        monitor=Monitor(record,worker);monitor.thread.start()
        wait_for(lambda:'bioemu2: serving ' in startup_log.read_text(),monitor,120);ready=time.monotonic();report['worker_startup_seconds']=ready-start
        weights=re.findall(r'weights up in ([\d.]+) s',startup_log.read_text());assert len(weights)==1;report['weight_load_seconds']=float(weights[0]);h.log(f'Worker ready after {ready-start:.2f}s');write_results(report)
        for group in pre['groups']:
            name=group['size'];old=next(v for v in prior['endpoints'] if v['size']==name);group_start=time.monotonic();rows=[]
            for pose in group['poses']:
                row=native_job(group,pose,worker_dir,monitor,Path(old['endpoint']));rows.append(row);report['endpoints'].append(row);write_results(report)
                if pose['sample']==group['sample']:
                    # Cold #31 anchor controls overall parity. Stop before any more poses in this group on unexpected deviation.
                    h.log(f'{name}: anchor RMSD {row["anchor_rmsd_angstrom"]:.6f} A, max atom displacement {row["anchor_max_atom_deviation_angstrom"]:.6f} A')
                    assert row['anchor_rmsd_angstrom']<=.02 and row['anchor_max_atom_deviation_angstrom']<=.10, 'Anchor parity exceeded 0.02 A RMSD or 0.10 A max displacement'
                if len(rows)%5==0:h.log(f'{name}: {len(rows)}/30 endpoints, last {row["wall_seconds"]:.2f}s')
            elapsed=time.monotonic()-group_start;warm=[r['wall_seconds'] for r in rows[1:]];sampler=[r['phase_seconds']['sampler'] for r in rows]
            summary={'size':name,'tokens':group['tokens'],'completed':len(rows),'cache_misses':sum(r['cache']=='miss' for r in rows),'cache_hits':sum(r['cache']=='hit' for r in rows),'first_pose_seconds':rows[0]['wall_seconds'],'warm_median_seconds':statistics.median(warm),'warm_p95_seconds':percentile(warm,.95),'wall_seconds':elapsed,'seconds_per_pose':elapsed/30,'poses_per_hour':30*3600/elapsed,'trunk_seconds':rows[0]['phase_seconds']['trunk'],'sampler_median_seconds':statistics.median(sampler),'sampler_total_seconds':sum(sampler),'max_native_sampler_memory_gb':max(r['phase_seconds']['sampler_native_memory_gb'] for r in rows),'peak_process_vram_mib':max(r['peak_process_vram_mib'] for r in rows),'anchor_rmsd_angstrom':rows[0]['anchor_rmsd_angstrom'],'anchor_max_atom_deviation_angstrom':rows[0]['anchor_max_atom_deviation_angstrom'],'anchor_max_coordinate_deviation_angstrom':rows[0]['anchor_max_coordinate_deviation_angstrom'],'issue31_wall_seconds':old['wall_seconds'],'distinct_endpoint_coordinate_hashes':len({r['endpoint_sha256'] for r in rows})}
            assert summary['cache_hits']==29 and summary['cache_misses']==1 and summary['distinct_endpoint_coordinate_hashes']==30
            report['groups'].append(summary);write_results(report);h.log(f'{name} complete: {elapsed:.2f}s, warm median {summary["warm_median_seconds"]:.2f}s')
        report['all_endpoint_elapsed_seconds']=time.monotonic()-ready;report['worker_start_to_last_endpoint_seconds']=time.monotonic()-start;assert len(report['endpoints'])==90;assert report['endpoints'][-1]['cumulative_hits']==87 and report['endpoints'][-1]['cumulative_misses']==3
        # Native serve loop exits normally, releasing its resident weights and the last host trunk cache.
        (worker_dir/'quit.job').write_text('quit\n');worker.wait(30);assert worker.returncode==0
        report['one_time_weight_load_count']=len(re.findall(r'weights up in ',startup_log.read_text()));assert report['one_time_weight_load_count']==1;state['status']='completed'
    except BaseException as exc:
        state['status']='failed';state['failure']=str(exc);report['failure']=str(exc);raise
    finally:
        if monitor:monitor.stop.set();monitor.thread.join(20)
        if worker:h.stop_process(worker)
        if monitor and monitor.points:
            report['max_account_ram_bytes']=max(p['account_ram_bytes'] for p in monitor.points);report['max_account_cpu_cores']=max(p['account_cores'] for p in monitor.points);report['peak_process_vram_mib']=max(p['process_vram_mib'] for p in monitor.points)
        write_results(report);h.atomic(h.STATE,state);h.restore()

if __name__=='__main__':
    action=sys.argv[1]
    if action=='check':
        pre,prior=preflight();print(f'Validated {sum(len(g["poses"]) for g in pre["groups"])} staged inputs and pinned weights.')
    elif action=='run':
        def cancel(*_):raise SystemExit('Benchmark cancelled')
        signal.signal(signal.SIGTERM,cancel);run()
    elif action=='restore':h.restore()
    elif action=='fallback':h.fallback()
    else:raise SystemExit('Expected check, run, restore or fallback')
