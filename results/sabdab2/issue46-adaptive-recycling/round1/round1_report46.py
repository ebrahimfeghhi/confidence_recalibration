"""Score final 200-step sibling agreement and publish the frozen 304-cluster first round."""
import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

import numpy as np
import pandas as pd

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue46-adaptive'
REF_FREE=F/'training_ready/issue46-reference-free'
OUT=D/'round1';AG=OUT/'agreement'
REPO='ebrahimfeghhi/confidence_recalibration'
PUBLIC=Path.home()/'issue46-baseline-publication'
DEST=Path('results/sabdab2/issue46-adaptive-recycling/round1')
sys.path.insert(0,str(REF_FREE))
from reference_free_agreement import model_groups, score_poses, unit_tests

SEEDS=tuple(range(500000,500005))
POSE_PAIRS=set(itertools.combinations(range(5),2))
METRICS=('mean_top1_dockq','frac_ge_023','frac_ge_049','frac_ge_080')
GROUPS=None

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def atomic(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def read(p):
    return json.loads(p.read_text())

def cohort():
    schedule=D/'round_schedule.csv'
    assert sha(schedule)==read(D/'cached_baseline_report.json')['schedule_sha256']
    r=pd.read_csv(schedule,keep_default_na=False)
    r=r[r['round']==1].copy()
    assert len(r)==304 and r.input_id.nunique()==304
    assert r.groupby('split').size().to_dict()=={'train':222,'val':82}
    assert not r.duplicated(['split','merged_group']).any()
    return r

def init():
    global GROUPS
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    GROUPS={g['input_id']:g for g in model_groups()}

def validate_pairs(details):
    assert len(details['pairs'])==10
    assert {(p['pose1'],p['pose2']) for p in details['pairs']}==POSE_PAIRS
    assert all(0<=p['score']<=1.000001 and math.isfinite(p['score']) for p in details['pairs'])
    assert np.isclose(details['mean'],np.mean([p['score'] for p in details['pairs']]),atol=1e-12,rtol=0)

def score_one(ident,seed):
    key=f'{ident}-s{seed}';target=AG/f'{key}.json'
    if target.exists():return key
    t=time.monotonic();src=D/'final'/key
    complete=read(src/'complete.json');index=read(src/'pose-index.json')
    assert (complete['input_id'],complete['seed'],complete['round'])==(ident,seed,1)
    assert index['seed']==seed and [p['sample_id'] for p in index['poses']]==list(range(5))
    paths=[]
    for p in index['poses']:
        assert p['diffusion_seed']==seed+(p['sample_id']<<32)
        path=Path(p['pose_cif']);assert path.parent==src and sha(path)==p['coordinate_sha256'];paths.append(path)
    group=GROUPS[ident];assert group['split']==complete['split']
    previous=read(REF_FREE/'scores'/f'{ident}.json')
    assert previous['input_id']==ident and previous['split']==complete['split']
    original,=[x for x in previous['seeds'] if x['seed']==seed]
    fixed=original['old_details'];assert fixed['mean']==original['old_free'];validate_pairs(fixed)
    adaptive=score_poses(paths,group['ab_groups'],group['ag_groups']);validate_pairs(adaptive)
    atomic(target,dict(input_id=ident,split=complete['split'],cluster=complete['cluster'],seed=seed,
                       baseline=fixed,adaptive=adaptive,adaptive_pose_index_sha256=sha(src/'pose-index.json'),
                       baseline_agreement_receipt_sha256=sha(REF_FREE/'scores'/f'{ident}.json'),seconds=time.monotonic()-t))
    return key

def bootstrap(values,seed=46):
    values=np.asarray(values,dtype=float);assert len(values)>0 and np.isfinite(values).all()
    # Round one contains exactly one distinct input per merged cluster.
    rng=np.random.default_rng(seed);draws=rng.integers(0,len(values),(10000,len(values)))
    return np.quantile(values[draws].mean(axis=1),[.025,.975]).tolist()

def collect_performance(schedule):
    base=pd.read_csv(D/'cached_baseline_per_input.csv',keep_default_na=False)
    old=base[base.input_id.isin(schedule.input_id)]
    assert len(old)==304 and not old.duplicated('input_id').any()
    result=[]
    depths=[]
    for entry in schedule.to_dict('records'):
        ident=entry['input_id'];source=D/'report/inputs'/f'{ident}.json'
        if not source.exists():return None,None
        d=read(source)
        assert d['round']==1 and d['merged_group']==entry['merged_group'] and d['split']==entry['split']
        previous,=old[old.input_id==ident].to_dict('records')
        assert all(np.isclose(d['fixed10_input'][m],previous[m],rtol=0,atol=1e-12) for m in METRICS)
        row=dict(input_id=ident,split=d['split'],cluster=d['merged_group'],interfaces=d['interfaces'],
                 adaptive_selected_seed=d['selected_seed'],adaptive_selected_sample=d['selected_sample'])
        for m in METRICS:
            row[f'fixed10_{m}']=d['fixed10_input'][m];row[f'adaptive_{m}']=d['adaptive_input'][m]
        result.append(row)
        assert {r['seed'] for r in d['depths']}==set(SEEDS)
        for timing in d['timings']:
            folder=D/'final'/f'{ident}-s{timing["seed"]}'
            diag=pd.read_csv(folder/'diagnostics.csv',header=None,names=['pass','trunk_s','diagnostic_s','entropy','change','pairs'])
            assert len(diag)==timing['depth'] and diag['pass'].tolist()==list(range(1,timing['depth']+1))
            estimate=float(diag.trunk_s.iloc[0]+9*diag.trunk_s.iloc[1:].mean()+timing['final_diffusion_s']+timing['confidence_s'])
            depths.append(dict(input_id=ident,split=d['split'],cluster=d['merged_group'],seed=timing['seed'],
                               passes=timing['depth'],extra_recycles=timing['depth']-1,stop_reason=timing['stop_reason'],
                               actual_trunk_s=timing['trunk_s'],diagnostic_s=timing['diagnostic_s'],probe_s=timing['probe_s'],
                               cpu_agreement_s=timing['cpu_agreement_s'],cpu_wait_s=timing['cpu_wait_s'],
                               final_diffusion_s=timing['final_diffusion_s'],confidence_s=timing['confidence_s'],
                               job_s=timing['job_s'],wall_s=timing['wall_s'],
                               estimated_fixed10_inference_s=estimate))
    assert len(result)==304 and len(depths)==1520
    return pd.DataFrame(result),pd.DataFrame(depths)

def collect_agreement(schedule):
    rows=[];pairs=[]
    for entry in schedule.to_dict('records'):
        ident=entry['input_id']
        for seed in SEEDS:
            file=AG/f'{ident}-s{seed}.json'
            if not file.exists():return None,None
            d=read(file)
            assert (d['input_id'],d['split'],d['cluster'],d['seed'])==(ident,entry['split'],entry['merged_group'],seed)
            rows.append(dict(input_id=ident,split=d['split'],cluster=d['cluster'],seed=seed,
                            fixed10_agreement=d['baseline']['mean'],adaptive_agreement=d['adaptive']['mean'],
                            change=d['adaptive']['mean']-d['baseline']['mean']))
            for arm in ('baseline','adaptive'):
                validate_pairs(d[arm])
                for pair in d[arm]['pairs']:
                    pairs.append(dict(input_id=ident,split=d['split'],seed=seed,arm=arm,
                                      **{**pair,'mapping':json.dumps(pair['mapping'],sort_keys=True)}))
    assert len(rows)==1520 and len(pairs)==30400
    return pd.DataFrame(rows),pd.DataFrame(pairs)

def summarize(perf,depths,agreements):
    rows=[]
    for split in ('train','val','pooled'):
        p=perf if split=='pooled' else perf[perf.split==split]
        d=depths if split=='pooled' else depths[depths.split==split]
        row=dict(split=split,inputs=len(p),clusters=len(p),seeds=len(d),candidates=len(p)*25,
                 baseline_iptm_decimals=2,adaptive_iptm_decimals=4)
        for metric in METRICS:
            b=p[f'fixed10_{metric}'];a=p[f'adaptive_{metric}'];change=a-b;lo,hi=bootstrap(change)
            row.update({f'fixed10_{metric}':b.mean(),f'adaptive_{metric}':a.mean(),f'paired_{metric}_change':change.mean(),
                        f'paired_{metric}_ci_low':lo,f'paired_{metric}_ci_high':hi})
        row.update(mean_passes=d.passes.mean(),median_passes=d.passes.median(),mean_extra_recycles=d.extra_recycles.mean(),
                   frac_below_10=(d.passes<10).mean(),frac_at_10=(d.passes==10).mean(),frac_above_10=(d.passes>10).mean(),
                   stop_agreement=(d.stop_reason=='agreement').sum(),stop_patience=(d.stop_reason=='patience').sum(),stop_cap=(d.stop_reason=='cap').sum(),
                   pass_savings_fraction=1-d.passes.mean()/10,
                   observed_adaptive_job_s=d.job_s.mean(),observed_adaptive_wall_s=d.wall_s.mean(),
                   estimated_fixed10_inference_s=d.estimated_fixed10_inference_s.mean(),
                   mean_probe_s=d.probe_s.mean(),mean_cpu_wait_s=d.cpu_wait_s.mean(),mean_diagnostic_s=d.diagnostic_s.mean(),
                   observed_vs_estimated_time_savings=1-d.job_s.mean()/d.estimated_fixed10_inference_s.mean())
        if agreements is not None:
            a=agreements if split=='pooled' else agreements[agreements.split==split]
            assert len(a)==len(p)*5
            a=a.assign(improved=a.change>0)
            x=a.groupby('input_id')[['fixed10_agreement','adaptive_agreement','change','improved']].mean()
            lo,hi=bootstrap(x.change)
            row.update(fixed10_agreement=x.fixed10_agreement.mean(),adaptive_agreement=x.adaptive_agreement.mean(),
                       paired_agreement_change=x.change.mean(),paired_agreement_ci_low=lo,paired_agreement_ci_high=hi,
                       fraction_seeds_improving=x.improved.mean(),fraction_inputs_improving=(x.change>0).mean())
        rows.append(row)
    return pd.DataFrame(rows)

def render(summary,depths,agreements,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3 if agreements is not None else 2,figsize=(13 if agreements is not None else 9,4.1),layout='constrained')
    a,b=axes[:2];fixed='#757D86';adapt='#276D9B'
    s=summary.set_index('split').loc[['train','val','pooled']]
    x=np.arange(3);a.bar(x-.19,s.fixed10_mean_top1_dockq,.38,color=fixed,label='Fixed 10');a.bar(x+.19,s.adaptive_mean_top1_dockq,.38,color=adapt,label='Adaptive')
    for i,(old,new) in enumerate(zip(s.fixed10_mean_top1_dockq,s.adaptive_mean_top1_dockq)):
        a.text(i-.19,old+.013,f'{old:.3f}',ha='center',fontsize=9);a.text(i+.19,new+.013,f'{new:.3f}',ha='center',fontsize=9)
    a.set(xticks=x,xticklabels=['Train\n222','Val\n82','Pooled\n304'],ylim=(0,1),ylabel='Mean selected DockQ',title='a  Top-1 performance')
    a.legend(frameon=False,fontsize=9,loc='upper right')
    p=s.loc['pooled'];a.text(.02,.92,f'Paired Δ {p.paired_mean_top1_dockq_change:+.3f}\n95% CI [{p.paired_mean_top1_dockq_ci_low:+.3f}, {p.paired_mean_top1_dockq_ci_high:+.3f}]',transform=a.transAxes,va='top',fontsize=9)
    counts=depths.passes.value_counts().reindex(range(2,21,2),fill_value=0)
    b.bar(counts.index,counts.values,width=1.55,color=adapt)
    b.axvline(10,color=fixed,ls='--',lw=1.5,label='Fixed 10')
    b.axvline(p.mean_passes,color='#CF7C36',lw=1.5,label=f'Mean {p.mean_passes:.1f}')
    b.set(xticks=list(range(2,21,2)),xlabel='Total trunk passes',ylabel='Seeds',title='b  Stopping depths')
    b.legend(frameon=False,fontsize=9);b.text(.98,.76,f'Median {p.median_passes:.0f}\n{p.pass_savings_fraction:+.0%} pass savings',transform=b.transAxes,ha='right',va='top',fontsize=9)
    if agreements is not None:
        c=axes[2]
        for split,color in [('train',adapt),('val','#D38B4C')]:
            z=agreements[agreements.split==split];c.scatter(z.fixed10_agreement,z.adaptive_agreement,s=14,alpha=.44,c=color,edgecolors='none',label=split.title(),rasterized=True)
        c.plot([0,1],[0,1],ls='--',color=fixed,lw=1)
        c.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='Fixed-10 final pose agreement',ylabel='Adaptive final pose agreement',title='c  Final 200-step agreement')
        c.legend(frameon=False,fontsize=9,loc='lower right')
        c.text(.02,.98,f'Paired Δ {p.paired_agreement_change:+.3f}\n{p.fraction_seeds_improving:.1%} of seeds improved',transform=c.transAxes,va='top',fontsize=9)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',color='#eaeaea',lw=.65);ax.set_axisbelow(True)
    fig.suptitle('Adaptive recycling · round 1 · 304 distinct clusters',fontweight='bold',fontsize=15)
    fig.savefig(path,dpi=200,bbox_inches='tight');plt.close(fig)

def publication(report,summary,final):
    names=['round1_summary.csv','round1_per_input.csv','round1_depths.csv','round1.png','round1_coverage.json']
    if final:names+=['round1_agreement_per_seed.csv','round1_agreement_pairs.csv.gz']
    def git(*args,check=True):
        return sp.run(['git','-C',str(PUBLIC),*args],check=check,text=True,capture_output=True,timeout=180)
    assert not git('status','--porcelain').stdout.strip(),'Publication worktree is occupied'
    git('fetch','origin','main');git('checkout','--detach','origin/main')
    path=PUBLIC/DEST;path.mkdir(parents=True,exist_ok=True)
    for name in names:shutil.copy2(report/name,path/name)
    shutil.copy2(Path(__file__),path/'round1_report46.py')
    readme=path/'README.md';readme.write_text(
        '# Frozen first round\n\nExactly 222 Train and 82 Val inputs, one per merged cluster, five seeds and five final 200-step poses per seed. Both arms select once by global iPTM across 25 poses; baseline uses its original two-decimal precision, adaptive uses four decimals. Native DockQ is averaged over interfaces within references, then references within inputs. Paired bootstrap samples the 304 independent merged clusters (10,000 draws). Agreement applies the verified symmetric reference-free #46 policy to all ten pair comparisons per seed, using cached original final samples and new final samples. Actual adaptive job time includes probes and diagnostic/CPU wait; fixed-10 time is explicitly estimated from measured first and subsequent trunk passes plus final diffusion and confidence.\n')
    git('add',str(DEST));git('diff','--cached','--check')
    if git('diff','--cached','--quiet',check=False).returncode:
        git('commit','-m','Publish '+('complete' if final else 'interim')+' frozen issue 46 round-one results')
    pushed=git('push','origin','HEAD:main',check=False)
    if pushed.returncode:
        git('fetch','origin','main');git('rebase','origin/main');git('push','origin','HEAD:main')
    commit=git('rev-parse','HEAD').stdout.strip()
    p=summary[summary.split=='pooled'].iloc[0]
    latest=read(D/'progress.json');health=read(D/'health/latest.json') if (D/'health/latest.json').exists() else {}
    message=[f"**Round 1 {'complete' if final else 'native performance and compute complete; final agreement pending'} — 304/304 clusters, 1,520/1,520 scored seeds, Train 222 / Val 82.**",
             f"- **Top-1 DockQ:** fixed-10 {p.fixed10_mean_top1_dockq:.4f}, adaptive {p.adaptive_mean_top1_dockq:.4f}; paired change {p.paired_mean_top1_dockq_change:+.4f} (95% cluster-bootstrap CI {p.paired_mean_top1_dockq_ci_low:+.4f} to {p.paired_mean_top1_dockq_ci_high:+.4f}).",
             f"- **Compute:** mean {p.mean_passes:.3f} total passes, median {p.median_passes:.0f}, mean {p.mean_extra_recycles:.3f} extra recycles. Below/at/above 10: {p.frac_below_10:.1%}/{p.frac_at_10:.1%}/{p.frac_above_10:.1%}. Pass savings {p.pass_savings_fraction:+.1%}. Measured adaptive job time {p.observed_adaptive_job_s:.3f} s/seed; estimated fixed-10 core inference {p.estimated_fixed10_inference_s:.3f} s/seed. CPU probe wait {p.mean_cpu_wait_s:.3f} s/seed."]
    if final:message.append(f"- **Final 200-step agreement:** fixed-10 {p.fixed10_agreement:.4f}, adaptive {p.adaptive_agreement:.4f}; paired change {p.paired_agreement_change:+.4f}; {p.fraction_seeds_improving:.1%} of seeds and {p.fraction_inputs_improving:.1%} of input-mean agreements improved.")
    message.extend(["","Input-balanced success rates (fixed → adaptive):"]+[f"- DockQ ≥ {t}: {p[f'fixed10_{m}']:.2%} → {p[f'adaptive_{m}']:.2%}" for t,m in zip((.23,.49,.80),METRICS[1:])])
    message.extend(["","Original baseline iPTM is rounded to two decimals; adaptive uses four. This comparison is provisional pending the confidence-only precision replay.",
                    f"Production continues automatically: {latest['completed_seeds']:,}/12,490 committed seeds at round {latest['round']}. Latest server ETA: {health.get('estimated_remaining_hours','pending')} h.",
                    f"Figure, CSV and reproducible code: https://github.com/{REPO}/tree/{commit}/{DEST}"])
    body=report/('final_comment.md' if final else 'interim_comment.md');body.write_text('\n'.join(message)+'\n')
    reply=sp.check_output(['gh','issue','comment','46','--repo',REPO,'--body-file',str(body)],text=True,timeout=120).strip()
    atomic(report/('published_final.json' if final else 'published_interim.json'),dict(commit=commit,comment=reply,time=time.time()))
    print('PUBLISHED',reply,flush=True)

def build_report(schedule,final):
    perf,depths=collect_performance(schedule)
    if perf is None:return False
    agreements,pairs=collect_agreement(schedule) if final else (None,None)
    if final and agreements is None:return False
    target=OUT/('complete' if final else 'interim');target.mkdir(exist_ok=True)
    summary=summarize(perf,depths,agreements)
    for frame,name in [(summary,'round1_summary.csv'),(perf,'round1_per_input.csv'),(depths,'round1_depths.csv')]:
        frame.to_csv(target/name,index=False,lineterminator='\n')
    if final:
        agreements.to_csv(target/'round1_agreement_per_seed.csv',index=False,lineterminator='\n')
        pairs.to_csv(target/'round1_agreement_pairs.csv.gz',index=False,lineterminator='\n',compression={'method':'gzip','mtime':0})
        assert len(pairs)==30400
    atomic(target/'round1_coverage.json',dict(inputs=304,train=222,val=82,seeds=1520,final_poses_per_arm=7600,
                                             agreement_seeds=1520 if final else len(list(AG.glob('*.json'))),
                                             baseline_sha256=read(D/'cached_baseline_report.json')['master_sha256'],
                                             schedule_sha256=sha(D/'round_schedule.csv'),native_failures=0,agreement_failures=0))
    render(summary,depths,agreements,target/'round1.png')
    if not (target/('published_final.json' if final else 'published_interim.json')).exists():publication(target,summary,final)
    return True

def main(workers):
    unit_tests();schedule=cohort();OUT.mkdir(exist_ok=True);AG.mkdir(exist_ok=True)
    tasks=[(r.input_id,s) for r in schedule.itertuples() for s in SEEDS]
    assert len(tasks)==1520
    import multiprocessing as mp
    finished={p.stem for p in AG.glob('*.json')};active={};failures={}
    with ProcessPoolExecutor(max_workers=workers,initializer=init,mp_context=mp.get_context('spawn')) as pool:
        while True:
            for ident,seed in tasks:
                key=f'{ident}-s{seed}'
                if key in finished or key in failures or key in active.values():continue
                if len(active)>=workers:break
                if (D/'final'/key/'complete.json').exists():active[pool.submit(score_one,ident,seed)]=key
            if active:
                done,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
                for f in done:
                    key=active.pop(f)
                    try:f.result();finished.add(key)
                    except Exception as e:failures[key]=repr(e);print('FAILED',key,repr(e),flush=True)
            else:time.sleep(5)
            atomic(OUT/'agreement_progress.json',dict(time=time.time(),completed=len(finished),target=1520,failures=failures))
            if failures:raise RuntimeError(failures)
            if len(finished)==1520:
                if build_report(schedule,True):return
            elif not (OUT/'interim/published_interim.json').exists() and len(list((D/'report/inputs').glob('*.json')))>=304:
                build_report(schedule,False)
            if sp.run(['systemctl','--user','is-active','--quiet','issue46-adaptive.service']).returncode and not (D/'generation_finished.json').exists():
                raise RuntimeError('Adaptive generation stopped before round 1 finished')
            if not active:time.sleep(5)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:
        unit_tests();s=cohort();print('Round 1 verified:',s.groupby('split').size().to_dict())
    else:main(a.workers)
