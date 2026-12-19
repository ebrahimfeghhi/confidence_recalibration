"""After any exit, restore folding first and publish the completed/partial cohort report."""
import json
import fcntl
import os
from pathlib import Path
import re
import subprocess as sp
import time

from launch_cohort import h, HERE, ROOT, OUTPUT, MAX_RAM
from round_results import collect, csv_for, clean_pose
from correct_live import refresh,barrier_count

REPO_NAME='ebrahimfeghhi/confidence_recalibration'


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,str):
        value=value.replace(str(ROOT),'<workspace>').replace(str(Path.home()),'<account>')
        return re.sub(r'\b[ACDEFGHIKLMNPQRSTVWY]{25,}\b','<sequence>',value)
    return value


def publish(restoration_error):
    if (OUTPUT/'published.json').exists():return
    if not h.STATE.exists():return
    refresh(final=True)
    state=json.loads(h.STATE.read_text());manifest=json.loads((HERE/'cohort_manifest.json').read_text());manifest['rounds']=manifest['rounds'][:barrier_count()];result=collect(manifest);result['total_rounds']=50
    final=collect(manifest,'final');result['final_frame']={k:v for k,v in final.items() if k!='poses'};result['final_frame']['total_rounds']=50
    beyond=[clean_pose(json.loads(p.read_text())) for p in sorted((OUTPUT/'poses').glob('r*-*.json')) if int(p.name[1:3])>result['completed_rounds']]
    result['partial_pose_records']=beyond
    telemetry=OUTPUT/'telemetry.jsonl';samples=[]
    if telemetry.exists():
        for line in telemetry.read_text().splitlines():
            try:samples.append(json.loads(line))
            except json.JSONDecodeError:continue
    peaks={}
    if samples:
        peaks={k:max(r[k] for r in samples) for k in ('account_ram_bytes','account_cpu_cores','workspace_bytes','output_bytes')}
        peaks['min_host_available_ram_bytes']=min(r['available_ram_bytes'] for r in samples)
        peaks['max_gpu_used_mib']={str(c):max(r['cards'][str(c)]['memory_mib'] for r in samples) for c in h.CARDS}
    run_status=state.get('status','unknown');restored=bool(state.get('restored'))
    rescue=result['A_rescue']
    result['execution']={'status':run_status,'failure':state.get('failure'),'sampled_peaks':peaks,'folding_restored':restored,
                         'restoration_error':restoration_error,'new_completed_folds_after_resume':state.get('restore_progress',{}),
                         'sampling_wall_seconds':(state.get('ended',time.time())-state.get('sampling_started',state['started']))}
    directory=HERE/'results';directory.mkdir(exist_ok=True)
    (directory/'results.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n')
    csv_for(directory/'comparisons.csv',clean(result['round_comparisons']))
    rows=[]
    for entry in result['cumulative']:
        for group,label in [('A','A_rescue'),('A_including_first','A_rescue_including_first'),('B','B_retention')]:rows.append({'round':entry['completed_rounds'],'group':group,**entry[label]})
    csv_for(directory/'cumulative.csv',rows)
    a,b=result['A_rescue_including_first'],result['B_retention'];done=result['completed_rounds']
    def rate(v):return f'{v["success"]}/{v["evaluable"]} ({100*v["success_rate_evaluable"]:.1f}%)' if v['evaluable'] else 'n/a'
    def interval(v):return f'{100*v["wilson95_evaluable"][0]:.1f}–{100*v["wilson95_evaluable"][1]:.1f}%' if v['wilson95_evaluable'] else 'n/a'
    report=f'''# BioEmu2 balanced cohort execution\n\nStatus: {run_status}. Completed matched rounds: {done}/50. Folding restored: **{restored}**.\n\n| Outcome | Group A rescue including first comparison | Group B retention |\n|---|---:|---:|\n| Success / evaluable | {rate(a)} | {rate(b)} |\n| Eligible attempted | {a['attempted']} | {b['attempted']} |\n| Zero-contact excluded | {a['excluded_no_contact']} | {b['excluded_no_contact']} |\n| Planned completed | {a['planned']} | {b['planned']} |\n| 95% Wilson interval | {interval(a)} | {interval(b)} |\n| Reversal | {a['reversal']} | {b['reversal']} |\n| Tie | {a['tie']} | {b['tie']} |\n| Invalid | {a['invalid']} | {b['invalid']} |\n| Geometry flagged | {a['geometry_flagged']} | {b['geometry_flagged']} |\n\nMean iRMSD uses each pose's own initial 8 Å interface Cα mask, held fixed and fitted to that pose’s own starting coordinates; averages exclude frame zero. Lower is favorable. Comparisons whose incorrect pose lacks any initial contacts are excluded; future such pairs are skipped before GPU initialization. One sequential 70-step trajectory per original pose. See `results.json` for replica-level and per-frame values, physicality, and strict sensitivities. `cumulative.csv` reports every completed matched round. Partial records after the last completed barrier are retained separately. The original comparison uses the first replica and is included only when evaluable. Matched-cohort rescue alone is {rescue['success']}/{rescue['evaluable']} evaluable ({rescue['attempted']} eligible attempted). Both confidence interval definitions are in results.json. Earlier scoring and figures are superseded. The balanced cohort measures conditional rescue and retention rates.\n\nSampling wall time: {result['execution']['sampling_wall_seconds']/3600:.2f} h. Observed resource peaks (bytes unless explicitly labeled): `{json.dumps(peaks)}`. Folding progress after restoration: `{json.dumps(state.get('restore_progress',{}))}`.\n'''
    fa,fb=final['A_rescue_including_first'],final['B_retention']
    report+=f'\nFinal 70 ns frame only (secondary): rescue {rate(fa)}, retention {rate(fb)}. The same exclusion and pilot replica policies apply.\n'
    if state.get('failure'):report+='\nRun stopped: '+clean(state['failure'])+'\n'
    if restoration_error:report+='\nRestoration verification issue: '+clean(restoration_error)+'\n'
    if done:
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(ROOT/'cache/matplotlib')}
        plotted=sp.run([str(Path.home()/'Protenix/.venv/bin/python'),'-B',str(HERE/'progress_report.py'),'--rounds',str(done),'--preview-dir',str(directory)],env=env,check=False,timeout=90)
        if plotted.returncode==0:report+='\n[Pose stability plot](bioemu2_scores.png) · [Cumulative rates](bioemu2_rates.png) · [Final-frame score plot](bioemu2_final_scores.png) · [Final-frame rates](bioemu2_final_rates.png)\n'
    (directory/'README.md').write_text(report)
    review=HERE.parents[2]
    sp.run(['git','-C',str(review),'add',str(directory)],check=True,timeout=60)
    changed=sp.run(['git','-C',str(review),'diff','--cached','--quiet'],timeout=60).returncode
    if changed==1:sp.run(['git','-C',str(review),'commit','-m',f'BioEmu2 issue 25: {done}/50 completed matched rounds, folding restoration {restored}'],check=True,timeout=90)
    sp.run(['git','-C',str(review),'push'],check=True,timeout=180)
    sha=sp.check_output(['git','-C',str(review),'rev-parse','HEAD'],text=True).strip()
    text=report+f'\n[Results commit](https://github.com/{REPO_NAME}/commit/{sha}) · [Full report](https://github.com/{REPO_NAME}/blob/{sha}/workflows/sabdab2/bioemu2_cohort/results/README.md)\n'
    body=OUTPUT/'issue-final.md';body.write_text(text)
    sp.run(['gh','issue','comment','25','--repo',REPO_NAME,'--body-file',str(body)],check=True,timeout=90)
    (OUTPUT/'published.json').write_text(json.dumps({'commit':sha,'time':time.time(),'rounds':done,'folding_restored':restored},indent=2)+'\n')


if __name__=='__main__':
    restore_error=None
    try:h.restore()
    except Exception as exc:restore_error=str(exc)
    with (OUTPUT/'progress-publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        publish(restore_error)
    if h.STATE.exists() and json.loads(h.STATE.read_text()).get('restored'):
        sp.run(['systemctl','--user','stop','bioemu2-cohort25-fallback.timer','bioemu2-cohort25-watchdog.timer'],timeout=15,check=False)
