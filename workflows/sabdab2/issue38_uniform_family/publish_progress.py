"""Publish complete atomic epoch records every five epochs, leaving checkpoints on Alderaan."""
import json
from pathlib import Path
import subprocess
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue38-uniform-family'
REPO=Path.home()/'issue38-uniform-family-review'
REL=Path('workflows/sabdab2/issue38_uniform_family')
OUT=REPO/REL
METRICS=['centered_mse','top1_dockq','success_0.23','success_0.49','success_0.80','spearman']
TITLES=['Centered MSE','Mean top-1 DockQ','Top-1 ≥0.23','Top-1 ≥0.49','Top-1 ≥0.80','Within-interface Spearman']
LABELS={'equal_family':'Equal family','equal_input':'Equal input'}
COLORS={'equal_family':'#2469b1','equal_input':'#c07825'}
FILES=['metrics.csv','epoch_times.csv','train_learning_curves.png','val_learning_curves.png','online_loss.png','PROGRESS.md']


def records():
    rows=[];times=[]
    for p in sorted((RUN/'epochs').glob('epoch*.json')):
        rec=json.loads(p.read_text())
        epoch=int(rec['epoch'])
        assert set(rec['metrics'])=={'Train','Val'}
        times.append({k:v for k,v in rec.items() if k!='metrics'})
        for split,metrics in rec['metrics'].items():
            for weighting,values in metrics.items():
                rows.append(dict(epoch=epoch,split=split,weighting=weighting,**values))
    if not times:return None,None
    assert [t['epoch'] for t in times]==list(range(times[-1]['epoch']+1))
    return pd.DataFrame(rows),pd.DataFrame(times)


def render(data,timing):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    for split in ('Train','Val'):
        fig,axes=plt.subplots(2,3,figsize=(11.6,6.3))
        fig.subplots_adjust(left=.08,right=.98,bottom=.09,top=.81,wspace=.3,hspace=.47)
        for ax,metric,title in zip(axes.ravel(),METRICS,TITLES):
            for w,c in COLORS.items():
                x=data[(data.split==split)&(data.weighting==w)].sort_values('epoch')
                ax.plot(x.epoch,x[metric],color=c,marker='.',ms=3,lw=1.5,label=LABELS[w])
                ax.axhline(x.loc[x.epoch==0,metric].iloc[0],color=c,lw=.8,alpha=.5,ls='--')
            ax.set_xlabel('Epoch');ax.set_title(title);ax.grid(alpha=.17)
        fig.suptitle(f'{split} · Full 450-pose interface pools',x=.5,y=.97,fontsize=14)
        handles,names=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
        fig.savefig(OUT/f'{split.lower()}_learning_curves.png',dpi=180);plt.close(fig)
    x=timing[timing.epoch>0]
    if len(x):
        fig,ax=plt.subplots(figsize=(7.2,3.8),constrained_layout=True)
        ax.plot(x.epoch,x.online_train_loss,color=COLORS['equal_family'],marker='.',lw=1.5)
        ax.set(xlabel='Epoch',ylabel='Centered MSE',title='Online uniform-family training loss');ax.grid(alpha=.18)
        fig.savefig(OUT/'online_loss.png',dpi=180);plt.close(fig)


def snapshot(data,timing):
    latest=int(timing.epoch.iloc[-1]);data.to_csv(OUT/'metrics.csv',index=False);timing.to_csv(OUT/'epoch_times.csv',index=False);render(data,timing)
    lines=[f'# Progress through epoch {latest} of 50','',
           'Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.','',
           '| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in ('Train','Val'):
        for weighting in ('equal_family','equal_input'):
            for ep in sorted({0,latest}):
                r=data[(data.split==split)&(data.weighting==weighting)&(data.epoch==ep)].iloc[0]
                lines.append(f'| {split} | {LABELS[weighting]} | {ep} | {r.centered_mse:.5f} | {r.top1_dockq:.4f} | {100*r["success_0.23"]:.2f}% | {100*r["success_0.49"]:.2f}% | {100*r["success_0.80"]:.2f}% | {r.spearman:.4f} |')
    if latest:
        r=timing.iloc[-1];eta=float(timing[timing.epoch>0].tail(3).epoch_wall_seconds.mean()*(50-latest))
        lines+=['',f'Latest online centered MSE {r.online_train_loss:.6f}; {int(r.actual_draws):,} real draws; training {r.training_seconds:.2f}s, full Train eval {r.train_eval_seconds:.2f}s, full Val eval {r.val_eval_seconds:.2f}s; estimated remaining {eta/60:.1f} minutes.']
    lines+=['','[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)']
    (OUT/'PROGRESS.md').write_text('\n'.join(lines)+'\n')
    paths=[str(REL/name) for name in FILES if (OUT/name).exists()]
    subprocess.run(['git','-C',str(REPO),'add',*paths],check=True)
    if subprocess.run(['git','-C',str(REPO),'diff','--cached','--quiet']).returncode!=0:
        subprocess.run(['git','-C',str(REPO),'commit','-m',f'Issue 38: complete metrics through epoch {latest}'],check=True)
    subprocess.run(['git','-C',str(REPO),'push','origin','experiment/issue38-uniform-family'],check=True)
    print(f'Published epoch {latest}',flush=True)
    return latest


def main():
    last=-1
    while True:
        data,timing=records()
        active=subprocess.run(['systemctl','--user','is-active','--quiet','sabdab2-issue38-training.service']).returncode==0
        if timing is not None:
            latest=int(timing.epoch.iloc[-1])
            if latest>last and (last<0 or latest//5>last//5 or latest==50 or not active):
                try:last=snapshot(data,timing)
                except Exception as exc:print(f'Publish failed; will retry: {exc!r}',flush=True)
            if (latest==50 or not active) and last==latest:break
        elif not active:break
        time.sleep(15)


if __name__=='__main__':main()
