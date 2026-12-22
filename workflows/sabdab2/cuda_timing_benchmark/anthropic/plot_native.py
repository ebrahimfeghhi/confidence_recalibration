"""Aggregate and visualize the 20-denoising-step CUDA pose-count sweep."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


SIZES = [250,500,750,1000,1250,1500]
COUNTS = [5,10,15,20,25,30]
COLORS = ['#669bbc','#3b82b4','#2563a6','#286460','#a36820','#b14530']


def summarize(root):
    archive = root/'records/cuda'
    receipt_dir = archive if archive.is_dir() else root/'results/cuda/fast'
    records = [json.loads(path.read_text()) for path in sorted(receipt_dir.glob('*/*/complete.json'))]
    table=pd.DataFrame(records)
    if table.empty:
        raise ValueError('No completed CUDA measurements.')
    assert table.groupby(['input_id','poses']).size().max()==1
    assert set(table.steps)=={20} and set(table.cycles)=={2}
    table['post_trunk_s']=table.sampler_s+table.conf_s
    table['recycle_s']=table.recycle_update_ms/1000
    columns=['trunk_s','recycle_s','sampler_s','conf_s','post_trunk_s','compute_stage_sum_s','peak_process_mib_sampled']
    # A zero sampled peak means no poll observed the short-lived native process.
    summary_input=table.copy()
    summary_input.loc[summary_input.peak_process_mib_sampled==0,'peak_process_mib_sampled']=float('nan')
    summary=summary_input.groupby(['target_tokens','poses'])[columns].agg(['mean','std'])
    summary.columns=['_'.join(col) for col in summary.columns]
    summary['n']=table.groupby(['target_tokens','poses']).size()
    summary=summary.reset_index()
    table.to_csv(root/'cuda_pose_count_timings.csv',index=False)
    summary.to_csv(root/'cuda_pose_count_summary.csv',index=False)
    print(f'Collected {len(table)}/108 conditions with {table.input_id.nunique()} distinct inputs.')
    return summary


def plot(root,table):
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
    panels=[('sampler_s','a  Diffusion (20 denoising steps)'),('conf_s','b  Confidence scoring'),
            ('post_trunk_s','c  Diffusion + confidence'),('compute_stage_sum_s','d  Two trunk passes + diffusion + confidence')]
    handles=[]
    for ax,(metric,title) in zip(axes.flat,panels):
        for size,color in zip(SIZES,COLORS):
            group=table[table.target_tokens==size]
            if group.empty:continue
            line=ax.errorbar(group.poses,group[metric+'_mean'],yerr=group[metric+'_std'].fillna(0),color=color,marker='o',markersize=4,linewidth=1.8,capsize=2,label=f'{size:,} tokens')
            if ax is axes[0,0]: handles.append(line)
        ax.set_title(title,loc='left',fontsize=11,fontweight='semibold')
        ax.set_ylim(bottom=0);ax.set_xticks(COUNTS);ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right']].set_visible(False);ax.set_ylabel('Time (s)')
    for ax in axes[1]:ax.set_xlabel('Number of poses')
    fig.suptitle('ColabFold-CUDA pose-count scaling',x=.085,y=.965,ha='left',fontsize=18,fontweight='semibold')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.025,'Mean ± sample SD across three distinct complexes per token size. All conditions use 20 denoising steps.',ha='center',color='#475569',fontsize=9.5)
    fig.subplots_adjust(left=.085,right=.975,top=.78,bottom=.115,wspace=.25,hspace=.28)
    fig.savefig(root/'cuda_pose_count_scaling.png',dpi=220,bbox_inches='tight',pad_inches=.2);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.4),sharex=True)
    handles=[]
    for ax,size in zip(axes.flat,SIZES):
        group=table[table.target_tokens==size]
        for metric,label,color in [('recycle_s','One recycling update','#245c99'),('sampler_s','Denoising at 20 steps','#13897c')]:
            line=ax.errorbar(group.poses,group[metric+'_mean'],yerr=group[metric+'_std'].fillna(0),label=label,color=color,marker='o',markersize=4,capsize=2,linewidth=1.8)
            if ax is axes[0,0]:handles.append(line)
        ax.set_title(f'{size:,} tokens',loc='left',fontweight='semibold');ax.set_ylim(bottom=0);ax.set_xticks(COUNTS);ax.grid(axis='y',alpha=.17);ax.spines[['top','right']].set_visible(False)
    for ax in axes[:,0]:ax.set_ylabel('Time (s)')
    for ax in axes[1]:ax.set_xlabel('Number of poses')
    fig.suptitle('One recycle versus denoising different numbers of poses',x=.08,y=.97,ha='left',fontsize=16,fontweight='semibold')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
    fig.text(.5,.025,'Mean ± sample SD across three distinct complexes per token size. Confidence scoring excluded.',ha='center',color='#475569',fontsize=9.5)
    fig.subplots_adjust(left=.08,right=.98,top=.8,bottom=.12,wspace=.28,hspace=.3)
    fig.savefig(root/'cuda_pose_count_vs_recycle.png',dpi=220,bbox_inches='tight',pad_inches=.2);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    plot(args.root,summarize(args.root))
