"""Publish stage progress and final CPU analysis without holding the folding GPUs."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import shutil
import subprocess as sp
import sys
import time

from prepare40 import D
ROOT=Path.home()/'issue40-adaptive-bioemu2-review'
REL=Path('workflows/sabdab2/issue40_adaptive_bioemu2')
DEST=ROOT/REL
BRANCH='experiment/issue40-adaptive-bioemu2'
UNIT='issue40-adaptive-bioemu2.service'
LINK='https://github.com/ebrahimfeghhi/confidence_recalibration/tree/'+BRANCH+'/'+str(REL)
def read(p,default=None):return json.loads(p.read_text()) if p.exists() else default
def east(t):return datetime.fromtimestamp(t,ZoneInfo('America/New_York')).strftime('%Y-%m-%d %I:%M:%S %p EST')
def service_state(unit):
    return sp.run(['systemctl','--user','show',unit,'-p','ActiveState','--value'],capture_output=True,text=True).stdout.strip()
def status():
    s=read(D/'run/handoff.json',{});deadline=read(D/'deadline.json');choice=read(D/'adaptive_decision.json',{})
    priority=read(D/'priority_override.json',{});extension=read(D/'direct30_override.json',{});step_size=read(D/'step_size_override.json',{});prior3=read(D/'run/handoff.phase3.json',{});now=time.time();lines=['# Issue 40 progress','',f'Updated {east(now)}. Start {east(deadline["start_time"])}. '+(f'Original experimental cap withdrawn; operational recovery watchdog {east(deadline["deadline"])}.' if deadline.get('original_deadline') else f'Hard deadline {east(deadline["deadline"])}.'),
         'Frozen study: 96 pairs, 49 rescue (including pilot), 47 retention; 5 excluded for zero-contact incorrect poses.',
         f'**Status:** {s.get("status","preparing")}; stage {s.get("stage","handoff")}.']
    done={}
    for mode,target in [('direct',11520),('seq',34560+(priority.get('priority_steps',0)))]:
        counts=[read(p,{}) for p in (D/'run').glob(f'{mode}-gpu*/progress.json')]
        records=[read(p,{}) for p in (D/'results'/mode).glob('*/*/*.json')]
        if mode=='direct' and extension:
            records=[v for v in records if v.get('lag_ns') in (10,70,250,500,1000,5000) and v.get('replica',-1)<10]
        count=sum(v.get('steps',0) for v in records if v.get('status')=='complete');fails=sum(v.get('status')=='failed' for v in records)
        tasks=len(list((D/'run/task_done'/mode).glob('*.json')))
        if mode=='seq' and step_size:tasks=sum(not p.name.startswith(('steps1000-','steps500-')) for p in (D/'run/task_done/seq').glob('*.json'))
        elapsed=(s.get(f'{mode}_end',now)-s[f'{mode}_start']) if f'{mode}_start' in s else 0
        if mode=='seq' and 'seq_start' in prior3:elapsed+=prior3['seq_end']-prior3['seq_start']
        rate=count*3600/max(elapsed,1)
        line=f'{mode}: {count:,}/{target:,} propagation steps, {tasks}/{96 if mode=="direct" else 288+(960 if priority else 0)} complete pair tasks, {fails} failed jobs'
        if mode=='seq' and step_size:line=f'Older sequential work: {count:,} saved propagation steps, {tasks} complete pair tasks; deferred by user.'
        elif count and elapsed>0:line+=f'; measured {rate:,.0f} steps/hour; remaining compute estimate {(target-count)/rate:.2f} h'
        lines.append(line+'.');done[mode]=count
    if extension:
        records=[read(p,{}) for p in (D/'results/direct').glob('*/*/*.json')]
        new=[v for v in records if v.get('lag_ns') in (7500,10000) or (v.get('lag_ns')==5000 and v.get('replica',-1)>=10)]
        count=sum(v.get('status')=='complete' for v in new);fail=sum(v.get('status')=='failed' for v in new)
        done['direct30']=count;tasks=len(list((D/'run/task_done/direct30').glob('*.json')))
        lines+=['',f'**Current priority:** 30 direct endpoints per pose at 5, 7.5 and 10 μs. {count:,}/15,360 additional predictions, {tasks}/96 complete pair tasks, {fail} failed jobs. The existing 1,920 direct 5 μs predictions are reused. The prior sequential queue and all completed results are preserved.']
        elapsed=(s.get('direct30_end',now)-s['direct30_start']) if 'direct30_start' in s else 0
        if elapsed>=300 and count>0:
            rate=count*3600/elapsed;lines.append(f'Direct extension rate {rate:,.0f} predictions/hour; ETA {east(now+max(0,15360-count)/rate*3600)} if this rate holds.')
        else:lines.append('Estimated direct GPU time ~2–2.5 hours using the earlier direct throughput. Live ETA will update after enough new work is measured.')
        lines.append('The new 15 μs step-size experiments follow the completed direct extension.' if step_size else 'Sequential dispatch resumes after all direct predictions are verified, for the remaining original time budget.')
        for lag in (5000,7500,10000):
            entries=[v for v in records if v.get('lag_ns')==lag and v.get('status')=='complete']
            lines.append(f'- {lag/1000:g} μs: {len(entries):,}/5,760 direct predictions.')
        dest=D/'direct30_report';result=read(dest/'summary.json')
        if result is not None:
            shutil.copytree(dest,DEST/'direct30_report',dirs_exist_ok=True)
            lines+=['',f'**[Long-lag direct results]({LINK}/direct30_report):** {result["matched_pairs"]}/96 matched pairs.', '| Duration | Rescue | Retention | Balanced accuracy |','|---:|---:|---:|---:|']
            for row in result['metrics']:
                if row['replicas']!=30:continue
                pct=lambda v:f'{v:.2%}' if v is not None else 'NA'
                lines.append(f'| {row["lag_ns"]/1000:g} μs | {pct(row["rescue_rate"])} | {pct(row["retention_rate"])} | {pct(row["balanced_accuracy"])} |')
    if step_size:
        lines+=['','**Current sequential priority: three trajectories per pose through 15 μs, 1 μs steps first, then 0.5 μs steps.** The original ten-hour experimental cap is withdrawn. Folding resumes after both new arms; earlier sequential tasks are preserved for later.']
        total_done=0
        for step,target in [(1000,8640),(500,17280)]:
            records=[read(p,{}) for p in (D/f'results/seq{step}').glob('*/*/*.json')]
            count=sum(v.get('steps',0) for v in records if v.get('status')=='complete');fail=sum(v.get('status')=='failed' for v in records)
            tasks=sum(p.name.startswith(f'steps{step}-') for p in (D/'run/task_done/seq').glob('*.json'))
            lines.append(f'- {step/1000:g} μs steps: {count:,}/{target:,} propagation steps, {tasks}/96 pair tasks, {fail} failed trajectories.')
            total_done+=count
        done['step_size']=total_done
        if 'seq_start' in s and total_done:
            elapsed=s.get('seq_end',now)-s['seq_start'];rate=total_done*3600/max(elapsed,1)
            if elapsed>=600:lines.append(f'Measured sequential rate {rate:,.0f} steps/hour; estimated completion {east(now+max(0,25920-total_done)/rate*3600)}.')
        for folder in sorted((D/'step_size_report').glob('*')):
            result=read(folder/'summary.json')
            if result is None:continue
            shutil.copytree(folder,DEST/'step_size_report'/folder.name,dirs_exist_ok=True)
            lines+=['',f'**[15 μs step-size {folder.name}]({LINK}/step_size_report/{folder.name})**: {result["available_pairs"]}, {result["matched_pairs"]}/96 matched pairs.','| Method | Time | Score | Balanced accuracy |','|---|---:|---|---:|']
            scope='matched' if result['matched_pairs'] else 'available'
            for row in result['metrics']:
                if row['scope']!=scope or row['mode'] not in ('seq1000','seq500'):continue
                bal=row['balanced_accuracy'];acc=f'{bal:.2%}' if bal is not None else 'NA'
                lines.append(f'| {row["mode"]} | {row["time_us"]} μs | {row["metric"]} | {acc} |')
    if priority:
        records=[read(p,{}) for p in (D/'results/seq').glob('*/lag5000/*.json')]
        finished=sum(v.get('steps',0) for v in records if v.get('status')=='complete')
        task_count=sum(p.name.startswith('priority5000-') for p in (D/'run/task_done/seq').glob('*.json'))
        elapsed=(prior3['seq_end']-priority['updated_at']) if prior3 else now-priority['updated_at']
        if prior3 and 'seq_start' in s:elapsed+=s.get('seq_end',now)-s['seq_start']
        rate=finished*3600/max(elapsed,1)
        lines+=['',f'**Exploratory priority override: 5 μs, ten independent 20-step trajectories per pose, 250 ns per step.** {finished:,}/38,400 propagation steps, {task_count}/960 complete pair tasks. Sequential work is deferred behind the new 15 μs experiments and folding restoration.']
        if elapsed>=600 and rate>0 and s.get('stage')=='seq' and not step_size:lines.append(f'Measured priority rate {rate:,.0f} steps/hour, remaining estimate {(38400-finished)/rate:.2f} h; dispatch time remaining {max(0,(priority["dispatch_deadline"]-now)/3600):.2f} h.')
        lines+=['','Direct iRMSD averaged over ten replicas before comparing poses:', '| Duration (ns) | Rescue | Retention | Balanced accuracy |','|---:|---:|---:|---:|']
        for row in priority['direct_averaged_irmsd']:
            a=row['counts']['rescue'];b=row['counts']['retention']
            lines.append(f'| {row["lag_ns"]} | {a["wins"]}/{a["n"]} | {b["wins"]}/{b["n"]} | {row["balanced_accuracy"]:.2%} |')
        for folder in sorted((D/'priority_report').glob('*')):
            result=read(folder/'summary.json')
            if result is None:continue
            shutil.copytree(folder,DEST/'priority_report'/folder.name,dirs_exist_ok=True)
            lines+=['',f'**[5 μs {folder.name}](priority_report/{folder.name}/README.md)**: {result["matched_pairs"]}/96 matched pairs.', '| Method | Rescue | Retention | Balanced accuracy |','|---|---:|---:|---:|']
            for row in result['metrics']:
                ba=row['balanced_accuracy'];score=f'{ba:.2%}' if ba is not None else 'NA'
                lines.append(f'| {row["method"]} | {row["rescue_wins"]}/{row["rescue_n"]} | {row["retention_wins"]}/{row["retention_n"]} | {score} |')
    if choice:
        lines+=['',f'**Adaptive durations: {choice["selected"]} ns.** Selected on {choice["common_counts"]} common complete pairs, mean balanced accuracy across ten independent replica indices.',
                '| Lag (ns) | Rescue | Retention | Balanced accuracy |','|---:|---:|---:|---:|']
        for row in choice['scores']['irmsd']:
            lines.append(f'| {row["lag_ns"]} | {row["rescue_rate"]:.4f} | {row["retention_rate"]:.4f} | {row["balanced_accuracy"]:.4f} |')
    hist=read(D/'historical25.json')
    if hist:lines+=['',f'Independent historical trajectory recomputation: {hist["counts"]}.']
    if (D/'run/telemetry.jsonl').exists():
        vals=[]
        for line in (D/'run/telemetry.jsonl').read_text().splitlines():
            try:vals.append(json.loads(line))
            except ValueError:pass
        if vals:
            r=vals[-1];lines+=['',f'Latest account CPU {r["account_cores"]:.1f} cores, RAM {r["account_ram_bytes"]/1e9:.1f} GB; peak sampled RAM {max(v["account_ram_bytes"] for v in vals)/1e9:.1f} GB.']
    prior=read(D/'run/handoff.phase1.json',{}); prior2=read(D/'run/handoff.phase2.json',{})
    if prior:lines+=['',f'Initial native #32 path replaced by the validated #33 large-token optimization. First handoff ran from {east(prior["gpu_start"])} to {east(prior["gpu_end"])}. Complete small-input results retained; large-input partial results separately archived and recomputed.']
    if prior3:lines+=['','The prior sequential run drained all 45 claimed tasks at a safe boundary. All native workers exited, folding restored and verified, then the three cards were borrowed again for the direct extension.']
    if prior2:
        lines+=['','Sequential startup originally rejected native cached trajectories longer than one step. All direct results preserved; resumed with isolated cache guard patch and cold-versus-cached trajectory validation.']
    v=read(D/'sequential_validation.json')
    if v:
        lines+=['',f'Sequential cache validated at 20 steps and 3.5 ns per step: {v["frames"]}.']
    if s.get('gpu_end'):
        lines+=['',f'GPU work ended {east(s["gpu_end"])}; {(s["gpu_end"]-s.get("gpu_start",s["start_time"]))*3/3600 + ((prior.get("gpu_end",0)-prior.get("gpu_start",0))*3/3600)+((prior2.get("gpu_end",0)-prior2.get("gpu_start",0))*3/3600)+((prior3.get("gpu_end",0)-prior3.get("gpu_start",0))*3/3600):.2f} aggregate GPU-hours.']
        if s.get('failure'):lines.append(f'Failure: {s["failure"]}.')
        lines.append(f'Folding verified restored: {s.get("verified_after_restore",False)}; {s.get("new_folding_progress",{})}.')
        lines.append(f'Elapsed from setup to restoration: {(s.get("restore_verified_at",now)-deadline["start_time"])/3600:.2f} hours.')
    if (DEST/'RESULTS.md').exists():lines+=['','[Final results](RESULTS.md)']
    (DEST/'PROGRESS.md').write_text('\n'.join(lines)+'\n')
    for name in ('adaptive_decision.json','historical25.json','geometry_complete.json','backend_switch.json','sequential_validation.json','sequential_cache_recovery.json','priority_override.json','priority_handoff.json','direct30_override.json','direct30_complete.json','direct30_coverage.json','step_size_override.json','deadline.json','deadline.original.json'):
        p=D/name
        if p.exists():(DEST/name).write_bytes(p.read_bytes())
    if not service_state(UNIT) in ('active','activating','deactivating'):
        (DEST/'handoff.json').write_text(json.dumps(s,indent=2)+'\n')
    return s,choice,done,lines
def publish(s,choice,done,lines,comment):
    sp.run(['git','-C',str(ROOT),'add',str(REL)],check=True)
    if sp.run(['git','-C',str(ROOT),'diff','--cached','--quiet']).returncode:
        sp.run(['git','-C',str(ROOT),'commit','-m',f'Issue 40: original direct {done["direct"]}, long-lag direct {done.get("direct30",0)}, older sequential {done["seq"]}, new step-size {done.get("step_size",0)} propagation steps'],check=True)
    sp.run(['git','-C',str(ROOT),'push','origin',BRANCH],check=True,timeout=180)
    if comment:
        p=D/'issue_progress.md';p.write_text('\n'.join(lines)+f'\n\n[Live report, scripts and results]({LINK})\n')
        sp.run(['gh','issue','comment','40','--repo','ebrahimfeghhi/confidence_recalibration','--body-file',str(p)],check=True,timeout=90)
def main():
    last_time=0;last_stage=None;last_milestones=set();final=False
    while True:
        active=service_state(UNIT) in ('active','activating','deactivating')
        s=read(D/'run/handoff.json',{});stage=s.get('stage','handoff')
        if ((D/'direct30_complete.json').exists() or not active) and (D/'direct30_override.json').exists() and not (D/'direct30_report/summary.json').exists():
            try:sp.run([sys.executable,str(D/'direct30_report40.py'),str(D/'direct30_report')],check=True,timeout=900)
            except Exception as e:print(f'Direct30 report retry: {e!r}',flush=True);time.sleep(30);continue
        if (D/'step_size_override.json').exists():
            markers=list((D/'run/task_done/seq').glob('*.json'))
            coarse=sum(p.name.startswith('steps1000-') for p in markers);fine=sum(p.name.startswith('steps500-') for p in markers)
            targets=[]
            if coarse==96:targets.append(('coarse_complete',96,0))
            if not active:targets.append(('final',coarse,fine))
            elif coarse>=24 and fine<96:targets.append(('progress',coarse//24*24,fine//24*24))
            for folder,c,f in targets:
                dest=D/'step_size_report'/folder;summary=read(dest/'summary.json',{})
                if folder=='progress':
                    current=read(dest/'dispatch_counts.json',{})
                    required=current.get('coarse',0)<c or current.get('fine',0)<f
                else:required=not summary
                if required:
                    try:
                        sp.run([sys.executable,str(D/'step_size_report40.py'),str(dest)],check=True,timeout=900)
                        (dest/'dispatch_counts.json').write_text(json.dumps(dict(coarse=c,fine=f))+'\n')
                    except Exception as e:print(f'Step-size report retry: {e!r}',flush=True)
            if not active and not (D/'step_size_report/final/summary.json').exists():
                time.sleep(30);continue
        if not active and not final:
            # GPU restoration takes precedence. CPU report proceeds after the service is done.
            g=service_state('issue40-cpu-geometry-v7.service')
            controller=service_state('issue40-priority-controller-v3.service')
            if controller in ('active','activating','deactivating'):
                time.sleep(10);continue
            if g in ('active','activating','deactivating') and not (D/'geometry_complete.json').exists():
                time.sleep(30);continue
            sp.run([sys.executable,str(D/'report40.py'),str(DEST)],check=True,timeout=1800)
            final=True
        milestones={str(p) for p in (D/'priority_report').glob('*/summary.json')}|{str(p) for p in (D/'direct30_report').glob('summary.json')}|{str(p)+str(p.stat().st_mtime_ns) for p in (D/'step_size_report').glob('*/summary.json')}
        if last_time==0 or time.time()-last_time>=3500 or stage!=last_stage or milestones!=last_milestones or final:
            try:
                x=status();publish(*x,comment=True);last_time=time.time();last_stage=stage;last_milestones=milestones
                if final:
                    if s.get('verified_after_restore'):
                        watchdog=read(D/'deadline.json',{}).get('watchdog_unit')
                        if watchdog:sp.run(['systemctl','--user','stop',watchdog],check=False)
                    break
            except Exception as e:print(f'Publish retry: {e!r}',flush=True);time.sleep(30);continue
        time.sleep(30)
if __name__=='__main__':main()
