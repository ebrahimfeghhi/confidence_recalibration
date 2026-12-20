"""15 us sequential step-size analysis on the frozen issue-40 pose pairs."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from direct30_report40 import replica_subsets
from report40 import load, summarize, bootstrap, across_subsets

MODES = {'seq1000': 1, 'seq500': 2}
POSES = ('acceptable', 'incorrect')


def complete_trajectories(groups, data, mode, frames_per_us):
    eligible, coverage = {}, []
    for pair in groups:
        trajectories = {}
        for replica in range(3):
            for pose in POSES:
                rec = data.get((mode, pair, 15000, replica, pose))
                if rec is None:
                    continue
                frames, _ = rec
                values = [frame.get('irmsd') for frame in frames]
                assert len(values) == 15*frames_per_us
                if all(v is not None and np.isfinite(v) for v in values):
                    trajectories[replica, pose] = np.array(values, dtype=float)
        coverage.append(dict(mode=mode, pair_id=pair, group=groups[pair]['group'],
                             completed_trajectories=len(trajectories), expected_trajectories=6))
        if len(trajectories)==6:
            eligible[pair] = np.array([[trajectories[r,p] for r in range(3)] for p in POSES])
    return eligible, coverage


def scores(trajectories, frames_per_us, t, metric):
    prefix = trajectories[:, :, :t*frames_per_us]
    if metric == 'endpoint':
        values = prefix[:, :, -1]
    elif metric == 'whole_us_mean':
        values = prefix[:, :, frames_per_us-1::frames_per_us].mean(axis=2)
    elif metric == 'all_frame_mean':
        values = prefix.mean(axis=2)
    else:
        raise ValueError(metric)
    acceptable, incorrect = map(float, values.mean(axis=1))
    delta = incorrect-acceptable
    return dict(success=float(delta>1e-6), ties=float(abs(delta)<=1e-6), acceptable=acceptable, incorrect=incorrect)


def absolute_metrics(outcomes, groups):
    result = summarize(outcomes, groups)
    null = {p: {'success': .5} for p in outcomes}
    ci = bootstrap(outcomes, null, groups)
    for key in ('rescue','retention','balanced'):
        for bound in ('low','high'):
            name = f'{key}_{bound}'
            result[name] = ci[name]+.5 if name in ci else None
    return result


def report(dest):
    groups,data,_ = load()
    dest.mkdir(parents=True, exist_ok=True)
    model_data, coverage = {}, []
    for mode, frame_rate in MODES.items():
        model_data[mode], rows = complete_trajectories(groups,data,mode,frame_rate)
        coverage.extend(rows)
    common = set.intersection(*(set(x) for x in model_data.values()))
    metrics_rows, points, differences = [], [], []
    models = {}
    for mode, frame_rate in MODES.items():
        available = model_data[mode]
        for scope, pairs in [('available',set(available)),('matched',common)]:
            if not pairs:
                continue
            for t in range(1,16):
                for metric in ('endpoint','whole_us_mean','all_frame_mean'):
                    if mode=='seq1000' and metric=='all_frame_mean':
                        continue
                    outcomes = {p:scores(available[p],frame_rate,t,metric) for p in sorted(pairs)}
                    models[scope,mode,t,metric] = outcomes
                    metrics_rows.append(dict(scope=scope,mode=mode,time_us=t,metric=metric,**absolute_metrics(outcomes,groups)))
                    points.extend(dict(scope=scope,mode=mode,time_us=t,metric=metric,pair_id=p,group=groups[p]['group'],**v)
                                  for p,v in outcomes.items())
            for name, subset in [('direct_first3',[tuple(range(3))]),('direct_subset3',replica_subsets(3))]:
                direct,_ = across_subsets(data,groups,'direct',10000,subset,'irmsd','final',required=pairs)
                assert set(direct)==pairs
                metrics_rows.append(dict(scope=scope,mode=name,time_us=10,metric='endpoint',reference_sequential_mode=mode,**absolute_metrics(direct,groups)))
                test = models[scope,mode,10,'endpoint']
                differences.append(dict(scope=scope,mode=mode,reference=name,time_us=10,metric='endpoint',**bootstrap(test,direct,groups)))
    for t in range(1,16):
        for metric in ('endpoint','whole_us_mean'):
            fine = models.get(('matched','seq500',t,metric));coarse = models.get(('matched','seq1000',t,metric))
            if fine and coarse:
                differences.append(dict(scope='matched',mode='seq500',reference='seq1000',time_us=t,metric=metric,**bootstrap(fine,coarse,groups)))
        for scope in ('available','matched'):
            fine = models.get((scope,'seq500',t,'all_frame_mean'));whole = models.get((scope,'seq500',t,'whole_us_mean'))
            if fine and whole:
                differences.append(dict(scope=scope,mode='seq500_all_frames',reference='seq500_whole_us',time_us=t,metric='trajectory_mean',**bootstrap(fine,whole,groups)))
    pd.DataFrame(coverage).to_csv(dest/'coverage.csv',index=False)
    pd.DataFrame(metrics_rows).to_csv(dest/'metrics.csv',index=False)
    pd.DataFrame(points).to_csv(dest/'per_pair.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(differences).to_csv(dest/'paired_bootstrap.csv',index=False)
    df = pd.DataFrame(metrics_rows)
    if len(df):
        scope='matched' if common else 'available'
        fig,axes=plt.subplots(1,2,figsize=(10.5,4.3),layout='constrained',sharey=True)
        for mode,color,label in [('seq1000','#126DAB','1 μs steps'),('seq500','#D4762E','0.5 μs steps')]:
            for ax,metric in zip(axes,('endpoint','whole_us_mean')):
                q=df[(df.scope==scope)&(df['mode']==mode)&(df.metric==metric)].sort_values('time_us')
                if q.empty:continue
                ax.plot(q.time_us,q.balanced_accuracy*100,color=color,label=label,marker='o',markersize=3.2)
            if mode=='seq500':
                q=df[(df.scope==scope)&(df['mode']==mode)&(df.metric=='all_frame_mean')].sort_values('time_us')
                if not q.empty:axes[1].plot(q.time_us,q.balanced_accuracy*100,color=color,ls='--',label='0.5 μs · all frames')
        q=df[(df.scope==scope)&(df['mode']=='direct_subset3')]
        if not q.empty:
            axes[0].scatter([10],[q.iloc[0].balanced_accuracy*100],color='#555555',marker='D',s=45,zorder=4,label='Direct, 3 replicas')
        for ax,title in zip(axes,('Endpoint iRMSD','Cumulative mean iRMSD')):
            ax.set(title=title,xlabel='Propagation time (μs)',xticks=[1,3,5,7,10,12,15],ylim=(0,100))
            ax.axhline(50,color='gray',ls='--',lw=.8);ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9)
        axes[0].set_ylabel('Balanced accuracy')
        fig.suptitle(f'15 μs sequential propagation · {len(common)} matched pairs' if common else '15 μs sequential propagation · available pairs')
        fig.savefig(dest/'step_size_curves.png',dpi=220);plt.close(fig)
    count={mode:len(v) for mode,v in model_data.items()}
    highlights = [row for row in metrics_rows if row['time_us'] in (10,15)]
    result=dict(available_pairs=count,matched_pairs=len(common),expected_pairs=len(groups),metrics=highlights)
    lines=['# Sequential step-size experiment','',
           f'Complete 3-replica pairs: {count["seq1000"]}/96 at 1 μs steps and {count["seq500"]}/96 at 0.5 μs steps. {len(common)}/96 pairs are complete for both.',
           'A trajectory has 15 or 30 frames. Every frame is aligned and scored relative to its own original pose. The endpoint metric uses the frame at each whole microsecond. The comparable cumulative mean uses the same whole-microsecond frame times in both arms, excluding the starting pose. The finer arm also reports its cumulative mean across all half-microsecond frames. Each pose score is averaged across the three independent trajectories before ranking. Lower iRMSD wins; ties are unsuccessful.',
           'Direct 10 μs comparisons use identical eligible pairs and three-replica averages, with either the first three direct indices or the same 2,000 sampled three-index subsets from the 30-replica direct pool. Bootstrap intervals resample matched original round IDs, with the extra pilot fixed.', '',
           '| Cohort | Method | Time | Score | Rescue | Retention | Balanced accuracy |','|---|---|---:|---|---:|---:|---:|']
    def pct(v):return f'{v:.2%}' if v is not None else 'NA'
    for row in highlights:
        method=row['mode'];ref=row.get('reference_sequential_mode');method+=f' ({ref})' if ref else ''
        lines.append(f'| {row["scope"]} | {method} | {row["time_us"]} μs | {row["metric"]} | {pct(row["rescue_rate"])} | {pct(row["retention_rate"])} | {pct(row["balanced_accuracy"])} |')
    if len(df):lines+=['','![Step-size curves](step_size_curves.png)']
    lines+=['','[All time points and bootstrap intervals](metrics.csv) · [Coverage](coverage.csv) · [Paired differences](paired_bootstrap.csv) · [Per-pair scores](per_pair.csv.gz)']
    (dest/'README.md').write_text('\n'.join(lines)+'\n')
    tmp=dest/'summary.tmp';tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(dest/'summary.json')
    print(json.dumps(dict(available_pairs=count,matched_pairs=len(common))),flush=True)


if __name__=='__main__':
    report(Path(sys.argv[1]))
