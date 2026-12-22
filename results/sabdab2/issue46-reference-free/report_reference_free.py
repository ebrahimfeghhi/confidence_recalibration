"""Compare prediction-only agreement with native-mapped agreement and denoising depth."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reference_free_agreement import D,OUT,atomic


def metrics(a,b):
    return dict(spearman=float(spearmanr(a,b).statistic),pearson=float(pearsonr(a,b)[0]),mae=float(np.abs(a-b).mean()),
                bias=float((b-a).mean()),left_mean=float(a.mean()),right_mean=float(b.mean()),
                left_above_080=float(np.mean(a>.8)),right_above_080=float(np.mean(b>.8)),same_above_080=float(np.mean((a>.8)==(b>.8))),
                left_high_right_low=int(np.count_nonzero((a>.8)&(b<=.8))),left_low_right_high=int(np.count_nonzero((a<=.8)&(b>.8))))


def main(partial):
    data=[]
    for p in sorted(OUT.glob('*.json')):
        v=json.loads(p.read_text());assert len(v['seeds'])==5;data.extend(v['seeds'])
    if not partial:assert len(data)==12495 and len({r['input_id'] for r in data})==2499
    out=D/('report_partial' if partial else 'report');out.mkdir(exist_ok=True)
    cols=['input_id','split','seed','tokens','old_free','new_free','old_native','new_native']
    with (out/'agreement_by_input_seed.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(data)
    matched=[r for r in data if r['old_native'] is not None and r['new_native'] is not None];unscorable=[r for r in data if r['old_native'] is None]
    compar=[('old_free','new_free','Reference-free, 200 vs 20 steps'),('old_native','old_free','200 steps, native-mapped vs reference-free'),('new_native','new_free','20 steps, native-mapped vs reference-free')]
    report=[]
    for split in ('train','val','pooled'):
        group=[r for r in matched if split=='pooled' or r['split']==split]
        if not group:continue
        for x,y,label in compar:
            a=np.array([r[x] for r in group]);b=np.array([r[y] for r in group]);report.append(dict(split=split,comparison=label,matched_seeds=len(group),inputs=len({r['input_id'] for r in group}),**metrics(a,b)))
    atomic(out/'metrics.json',dict(completed_inputs=len(data)//5,matched_seeds=len(matched),unscorable_inputs=sorted({r['input_id'] for r in unscorable}),results=report))
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.9),sharex=True,sharey=True)
    labels=[('200-step reference-free','20-step reference-free'),('200-step native-mapped','200-step reference-free'),('20-step native-mapped','20-step reference-free')]
    for column,(axis,(x,y,label),(xl,yl)) in enumerate(zip(axes,compar,labels)):
        a=np.array([r[x] for r in matched]);b=np.array([r[y] for r in matched]);m=metrics(a,b)
        axis.hexbin(a,b,gridsize=55,extent=(0,1,0,1),mincnt=1,cmap='Blues',bins='log',linewidths=0)
        axis.plot([0,1],[0,1],color='#555555',linestyle='--',linewidth=1.1)
        axis.axvline(.8,color='#b66a30',alpha=.8,linestyle=':',linewidth=1);axis.axhline(.8,color='#b66a30',alpha=.8,linestyle=':',linewidth=1)
        axis.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel=xl,ylabel=yl);axis.set_title(['Denoising schedules','200-step agreement','20-step agreement'][column],fontweight='bold',fontsize=12)
        axis.text(.04,.96,f'Spearman {m["spearman"]:.3f}\nMAE {m["mae"]:.3f}',transform=axis.transAxes,va='top',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.90,pad=4))
        axis.spines['top'].set_visible(False);axis.spines['right'].set_visible(False)
    fig.text(.07,.95,'Reference-free pose agreement',fontsize=18,fontweight='bold');fig.text(.07,.89,f'{len(matched):,} matched input–seeds · first five poses · Train + Val'+(' · preliminary' if partial else ''),fontsize=11,color='#555555');fig.subplots_adjust(left=.07,right=.98,bottom=.14,top=.80,wspace=.30);fig.savefig(out/'reference_free_agreement.png',dpi=200,bbox_inches='tight',facecolor='white');plt.close(fig)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args();main(args.partial)
