"""Recreate the preliminary paired scatter and the subset-size analysis from snapshots."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr,spearmanr

ROOT=Path(__file__).resolve().parent
COLORS={'train':'#3977A7','val':'#CC813A'}


def scatter():
    raw=pd.read_csv(ROOT/'matched_interface_seed_agreement.csv.gz')
    cols=['old_agreement','new_agreement']
    refs=raw.groupby(['split','input_id','seed','instance'],as_index=False)[cols].mean()
    seeds=refs.groupby(['split','input_id','seed'],as_index=False)[cols].mean()
    figure,axes=plt.subplots(1,2,figsize=(10,5.1),sharex=True,sharey=True)
    records=[]
    for axis,split in zip(axes,('train','val')):
        df=seeds[seeds.split==split];x=df.old_agreement;y=df.new_agreement
        rho=float(spearmanr(x,y).statistic);mae=float((x-y).abs().mean())
        groups=df.groupby('input_id');complete=df[df.input_id.isin(groups.size()[groups.size()==5].index)]
        within=[float(spearmanr(g.old_agreement,g.new_agreement).statistic) for _,g in complete.groupby('input_id')
                if g.old_agreement.nunique()>1 and g.new_agreement.nunique()>1]
        records.append(dict(split=split,matched_seeds=len(df),inputs=df.input_id.nunique(),spearman=rho,
                            pearson=float(pearsonr(x,y)[0]),mae=mae,bias=float((y-x).mean()),
                            mean_within_input_spearman=float(np.mean(within)),within_input_count=len(within)))
        axis.scatter(x,y,s=6,alpha=.10,color='#266B9F',edgecolors='none',rasterized=True)
        axis.plot([0,1],[0,1],color='#555555',linestyle='--',linewidth=1.1)
        axis.set(xlim=(0,1),ylim=(0,1),aspect='equal',xlabel='200-step agreement')
        axis.set_title(f'{split.title()} · {len(df):,} seeds',fontweight='bold',fontsize=13,pad=12)
        axis.text(.04,.96,f'Spearman  {rho:.3f}\nMAE  {mae:.3f}',transform=axis.transAxes,va='top',fontsize=11,
                  bbox=dict(facecolor='white',edgecolor='none',alpha=.90,pad=4))
        axis.spines['top'].set_visible(False);axis.spines['right'].set_visible(False)
    axes[0].set_ylabel('20-step agreement')
    figure.suptitle('Within-seed pose agreement',fontsize=18,fontweight='bold',x=.10,ha='left',y=.975)
    figure.text(.10,.90,f'{len(seeds):,} matched input–seeds · preliminary · 30 poses per seed',fontsize=11,color='#555555')
    figure.subplots_adjust(top=.81,left=.10,right=.98,bottom=.12,wspace=.19)
    figure.savefig(ROOT/'agreement_20_vs_200_steps.png',dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(figure)
    return records


def subsets():
    z=np.load(ROOT/'subset_snapshot.npz',allow_pickle=False);counts=[5,10,15,30]
    figure,axes=plt.subplots(1,2,figsize=(10,4.7));records=[]
    for split in ('train','val'):
        mask=z['split']==split;x=z['old'][mask]
        ys=[z[f'n{n}'][mask] for n in counts[:3]]+[z['full'][mask,None]];points=[]
        for n,y in zip(counts,ys):
            metrics=np.array([[spearmanr(x,y[:,j]).statistic,np.mean(np.abs(x-y[:,j]))] for j in range(y.shape[1])])
            means=metrics.mean(0);sd=metrics.std(0);points.append((means,sd))
            records.append(dict(split=split,matched_seeds=len(x),poses=n,random_subsets=y.shape[1],
                                spearman=float(means[0]),spearman_sd=float(sd[0]),mae=float(means[1]),mae_sd=float(sd[1])))
        means=np.array([p[0] for p in points]);sd=np.array([p[1] for p in points])
        for i,axis in enumerate(axes):
            axis.errorbar(counts,means[:,i],yerr=sd[:,i],color=COLORS[split],marker='o',markersize=6,linewidth=2,capsize=4,
                          label=f'{split.title()} ({len(x):,} seeds)')
            axis.set_xticks(counts);axis.set_xlabel('Number of 20-step poses')
            axis.spines['top'].set_visible(False);axis.spines['right'].set_visible(False);axis.grid(axis='y',color='#eeeeee');axis.set_axisbelow(True)
    axes[0].set(ylabel='Spearman correlation',ylim=(.85,1.002));axes[1].set(ylabel='Mean absolute error',ylim=(0,.12))
    axes[0].set_title('Rank agreement',loc='left',fontweight='bold');axes[1].set_title('Absolute agreement error',loc='left',fontweight='bold')
    handles,labels=axes[0].get_legend_handles_labels();figure.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.82),ncol=2,frameon=False,fontsize=11)
    figure.text(.095,.95,'How many short-diffusion poses are needed?',fontsize=17,fontweight='bold')
    figure.text(.095,.89,f'{len(z["old"]):,} matched input–seeds · reference: 30 poses at 200 steps · 100 random subsets',fontsize=10.5,color='#555555')
    figure.subplots_adjust(left=.10,right=.98,bottom=.15,top=.70,wspace=.28)
    figure.savefig(ROOT/'agreement_by_number_of_20step_poses.png',dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(figure)
    return records


if __name__=='__main__':
    report={'full_30_pose_comparison':scatter(),'subset_comparison':subsets()}
    (ROOT/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
