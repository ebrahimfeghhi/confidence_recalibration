"""Publish compact sweep results, paired comparisons, and live progress; keep weights on Alderaan."""
from pathlib import Path
import json
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import subprocess as sp

import numpy as np
import pandas as pd

from prepare39 import OUT
REPO=Path.home()/'issue39-overnight-review'
REL=Path('workflows/sabdab2/issue39_overnight')
DEST=REPO/REL
BRANCH='experiment/issue39-overnight'
UNIT='sabdab2-issue39-training.service'
METRICS=['top1_dockq','success_0.23','success_0.49','success_0.80','spearman','first_acceptable_rank','raw_mse','percentile_mse','changed_winner','correction_sd','correction_abs']
def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default

def eastern(t):
    return datetime.fromtimestamp(t,ZoneInfo('America/New_York')).strftime('%Y-%m-%d %I:%M:%S %p EST')

def snapshot():
    manifest=read(OUT/'manifest.json')
    baseline=read(OUT/'baseline.json',{})
    failures=read(OUT/'failures.json',{})
    triangle=read(OUT/'triangle_status.json',{})
    deadlines=read(OUT/'deadline.json')
    handoff=read(OUT/'handoff/handoff.json',{})
    active=read(OUT/'progress.json',{})
    promotion=read(OUT/'promotion.json',{})
    epochs=[];diagnostics=[];leaders=[];paired=[]
    for cfg in manifest['configurations']:
        i=cfg['run'];path=OUT/'runs'/f'{i:03d}'
        diag=read(path/'fit_check.json')
        if diag:
            for stage in ('before','after'):
                for w,values in diag[stage]['fit_check'].items():
                    diagnostics.append(dict(**cfg,stage=stage,weighting=w,relative_loss_reduction=diag['relative_loss_reduction'],
                                            clipping_rate=diag['clipping_rate'],seconds=diag['seconds'],**values))
        completed=[]
        for f in sorted(path.glob('epoch*.json')):
            row=read(f);e=row['epoch'];completed.append(e)
            for split,weights in row['metrics'].items():
                for w,values in weights.items():
                    epochs.append(dict(**cfg,epoch=e,split=split,weighting=w,seconds=row.get('seconds',0),
                                       online_loss=row.get('train',{}).get('loss'),clipping_rate=row.get('train',{}).get('clipping_rate'),**values))
        row=dict(**cfg,latest_epoch=max(completed,default=-1),
                 status='failed' if str(i) in failures else 'skipped' if cfg['triangle'] and triangle.get('status')=='skipped' else 'complete' if 8 in completed else 'partial' if completed or diag else 'pending',
                 fit_check_completed=bool(diag))
        if all(e in completed for e in (6,7,8)):
            for split in ('Train','Val'):
                for weighting in ('equal_family','equal_input'):
                    selected=[read(path/f'epoch{e:03d}.json')['metrics'][split][weighting] for e in (6,7,8)]
                    for metric in METRICS:
                        val=float(np.mean([r[metric] for r in selected]))
                        row[f'{split}_{weighting}_{metric}']=val
                        row[f'{split}_{weighting}_{metric}_delta']=val-baseline[split][weighting][metric]
                # Paired family bootstrap on average epoch 6–8 scores and shipped.
                bg=pd.read_csv(OUT/'baseline_groups.csv')
                bg=bg[bg.population==split].set_index('merged_group').sort_index()
                gs=[]
                for e in (6,7,8):
                    g=pd.read_csv(path/f'groups{e:03d}.csv.gz');g=g[g.population==split].set_index('merged_group').sort_index()
                    assert g.index.equals(bg.index);gs.append(g)
                rng=np.random.default_rng(20261220)
                for metric in METRICS[:6]:
                    delta=(sum(g[metric] for g in gs)/3-bg[metric]).dropna().to_numpy()
                    picks=rng.integers(len(delta),size=(2000,len(delta)))
                    ci=np.quantile(delta[picks].mean(axis=1),[.025,.975])
                    paired.append(dict(run=i,split=split,metric=metric,groups=len(delta),mean_delta=delta.mean(),ci_low=ci[0],ci_high=ci[1]))
        leaders.append(row)
    leader=pd.DataFrame(leaders)
    if 'Val_equal_family_top1_dockq' in leader:leader=leader.sort_values(['Val_equal_family_top1_dockq','Val_equal_family_success_0.23','run'],ascending=[False,False,True],na_position='last')
    leader.to_csv(DEST/'leaderboard.csv',index=False)
    pd.DataFrame(epochs).to_csv(DEST/'epoch_metrics.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(DEST/'fit_checks.csv',index=False)
    pd.DataFrame(paired).to_csv(DEST/'paired_family_bootstrap.csv',index=False)
    done=leader[leader.status=='complete'];screen=leader[leader.latest_epoch>=8]
    if len(screen):
        factors=[]
        for axis in ('pooling','width','trainable_projections','target','lr'):
            for value,g in screen.groupby(axis):
                factors.append(dict(axis=axis,value=value,completed_runs=len(g),val_mean_dockq=g.Val_equal_family_top1_dockq.mean(),
                                    val_acceptable=g['Val_equal_family_success_0.23'].mean(),train_spearman=g.Train_equal_family_spearman.mean()))
        pd.DataFrame(factors).to_csv(DEST/'factor_summary.csv',index=False)
    for name in ('baseline.json','triangle_status.json','promotion.json','screen_summary.json','extension_summary.json','failures.json'):
        source=OUT/name
        if source.exists():(DEST/name).write_bytes(source.read_bytes())
    fit_seconds=sum(r['seconds'] for r in diagnostics if r['stage']=='after' and r['weighting']=='equal_family')
    ep_seconds=sum(r['seconds'] for r in epochs if r['split']=='Train' and r['weighting']=='equal_family' and r['epoch']>0 and r['epoch']<=8)
    ne=sum(1 for r in epochs if r['split']=='Train' and r['weighting']=='equal_family' and 0<r['epoch']<=8)
    nd=sum(1 for r in diagnostics if r['stage']=='after' and r['weighting']=='equal_family')
    remaining=(96-nd)*(fit_seconds/max(nd,1))+(96*8-ne)*(ep_seconds/max(ne,1))
    lines=['# Issue 39 overnight sweep','',f'Updated {eastern(time.time())}. Started {eastern(deadlines["start_time"])}. Hard deadline {eastern(deadlines["deadline"])}.',
           '',f'**Screen:** {len(screen)}/96 fully evaluated; {nd}/96 fit checks; {len(failures)} recorded failures. Triangle variants: {triangle.get("status","probe pending")}.',
           f'**Current:** {active}.',f'**Folding:** {handoff.get("status","handoff pending")}; verified restored: {handoff.get("verified_after_restore",False)}.',
           '', 'Train: 2,135 inputs / 6,784 interfaces / 222 groups. Val: 364 inputs (363 scoreable) / 1,029 interfaces / 82 groups. Test untouched.',
           'Raw target: centered MSE. Percentile target: ordinary MSE per revised user instruction. Both are reported on their respective scales.',
           '']
    if nd and ne:lines.append(f'Observed grid timing estimates {fit_seconds/nd:.1f}s per fit check, {ep_seconds/ne:.1f}s per epoch, {remaining/3600:.1f}h remaining fixed screen at current rate (extension time excluded).')
    if baseline:
        lines+=['','Shipped equal-group benchmarks', '', '| Split | Top-1 DockQ | ≥0.23 | Spearman |','|---|---:|---:|---:|']
        for split in ('Train','Val'):
            x=baseline[split]['equal_family'];lines.append(f'| {split} | {x["top1_dockq"]:.4f} | {x["success_0.23"]:.4f} | {x["spearman"]:.4f} |')
    if len(screen):
        lines+=['','## Completed screen leaders (mean epochs 6–8)','','| Run | Pool | Width | Projections trainable | Target | LR | Val DockQ | Δ shipped | Val ≥0.23 | Train Spearman |','|---|---|---:|---|---|---:|---:|---:|---:|---:|']
        for r in screen.head(10).to_dict('records'):
            lines.append(f'| {r["run"]:03d} | {r["pooling"]} | {r["width"]} | {r["trainable_projections"]} | {r["target"]} | {r["lr"]:.4g} | {r["Val_equal_family_top1_dockq"]:.5f} | {r["Val_equal_family_top1_dockq_delta"]:+.5f} | {r["Val_equal_family_success_0.23"]:.4f} | {r["Train_equal_family_spearman"]:.4f} |')
    if promotion:lines+=['',f'Promoted configurations: {[r["run"] for r in promotion["selected"]]}.']
    if triangle:lines+=['',f'Triangle probe: {triangle.get("triangle_terms_per_cross_pair",0):.2f} connected terms per cross pair; projected explicit Train indices {triangle.get("estimated_explicit_train_index_bytes",0)/1e9:.1f} GB; spendable quota {triangle.get("spendable_above_100gb_reserve",0)/1e9:.1f} GB. {triangle.get("reason","")}']
    if handoff.get('benchmark_end'):lines+=['',f'GPU work ended {eastern(handoff["benchmark_end"])}. Elapsed from setup {((handoff.get("restore_verified_at") or handoff["benchmark_end"])-deadlines["start_time"])/3600:.2f}h. Folding progress {handoff.get("new_folding_progress",{})}.']
    telemetry=OUT/'gpu_telemetry.jsonl'
    if telemetry.exists():
        samples=[json.loads(l) for l in telemetry.read_text().splitlines() if l.endswith('}')]
        if samples:
            lines+=['',f'Peak sampled account RAM {max(x["account_ram_gb"] for x in samples):.2f} GB; peak account CPU {max(x["account_cores"] for x in samples):.2f} cores; minimum host free cores {min(x["host_free_cores"] for x in samples):.1f}.']
    lines+=['','[Live leaderboard](leaderboard.csv) · [Per-epoch metrics](epoch_metrics.csv) · [Fit checks](fit_checks.csv) · [Paired family bootstrap](paired_family_bootstrap.csv) · [Factors](factor_summary.csv)']
    (DEST/'PROGRESS.md').write_text('\n'.join(lines)+'\n')
    sp.run(['git','-C',str(REPO),'add',str(REL)],check=True)
    if sp.run(['git','-C',str(REPO),'diff','--cached','--quiet']).returncode!=0:
        sp.run(['git','-C',str(REPO),'commit','-m',f'Issue 39: {len(screen)} completed fixed screens, {nd} fit checks'],check=True)
    sp.run(['git','-C',str(REPO),'push','origin',BRANCH],check=True,timeout=180)
    print(f'Published {len(screen)} screens and {nd} fit checks.',flush=True)
    return len(screen)

def main():
    last=-1;last_time=0
    while True:
        service=sp.run(['systemctl','--user','show',UNIT,'-p','ActiveState','--value'],text=True,capture_output=True).stdout.strip()
        active=service in ('active','activating','deactivating','reloading')
        count=sum(1 for _ in (OUT/'runs').glob('*/epoch008.json'))
        if last<0 or count>=last+5 or time.time()-last_time>=3500 or not active:
            try:last=snapshot();last_time=time.time()
            except Exception as e:print(f'Publishing retry: {e!r}',flush=True);time.sleep(20);continue
        if not active:
            handoff=read(OUT/'handoff/handoff.json',{})
            if not handoff.get('verified_after_restore') and time.time()<read(OUT/'deadline.json')['deadline']:
                print('Waiting for independent folding restoration verification.',flush=True);time.sleep(30);continue
            lines=(DEST/'PROGRESS.md').read_text()
            message=OUT/'final_issue_comment.md'
            message.write_text(lines+"\n\n[Complete reproducible report and results](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue39-overnight/workflows/sabdab2/issue39_overnight).\n")
            marker=OUT/'final_issue_comment_posted'
            if not marker.exists():
                try:
                    result=sp.run(['gh','issue','comment','39','--repo','ebrahimfeghhi/confidence_recalibration','--body-file',str(message)],check=True,text=True,capture_output=True,timeout=90)
                    marker.write_text(result.stdout);print(result.stdout,flush=True)
                except Exception as e:print(f'Final comment retry: {e!r}',flush=True);time.sleep(30);continue
            break
        time.sleep(30)

if __name__=='__main__':main()
