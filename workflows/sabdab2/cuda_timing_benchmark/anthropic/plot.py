"""Plot measured sample-count scaling from matched timing records."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def plot(root, mode):
    table = pd.read_csv(root/f'comparison_{mode}_summary.csv')
    if table.empty:
        raise ValueError('No matched conditions to plot.')
    colors = {'cuda':'#245c99','anthropic':'#13897c'}
    for metric, title, filename in [
        ('sampler_s','Diffusion at 20 denoising steps','pose_count_diffusion.png'),
        ('conf_s','Confidence scoring','pose_count_confidence.png'),
        ('compute_stage_sum_s','Combined trunk, diffusion and confidence','pose_count_combined.png'),
    ]:
        fig, axes = plt.subplots(2,3,figsize=(10.5,6.6),sharex=True)
        handles = []
        for ax, size in zip(axes.flat, sorted(table.target_tokens.unique())):
            data = table[table.target_tokens==size].sort_values('poses')
            for backend, label in [('cuda','ColabFold-CUDA'),('anthropic','Anthropic Fast (compatible subset)')]:
                name = backend+'_'+metric
                line = ax.errorbar(data.poses,data[name+'_mean'],yerr=data[name+'_sd'].fillna(0),linewidth=1.9,color=colors[backend],marker='o',markersize=4,capsize=2,label=label)
                if len(handles)<2: handles.append(line)
            ax.set_title(f'{size:,} tokens',loc='left',fontweight='semibold')
            ax.set_ylim(bottom=0);ax.set_xticks([5,10,15,20,25,30]);ax.grid(axis='y',alpha=.17)
            ax.spines[['top','right']].set_visible(False)
        for ax in axes[:,0]:ax.set_ylabel('Time (s)')
        for ax in axes[1,:]:ax.set_xlabel('Number of poses')
        fig.suptitle(title,x=.08,y=.97,ha='left',fontsize=17,fontweight='semibold')
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
        fig.text(.5,.028,'Mean ± sample SD across matched complexes. Up to three inputs per token size; both backends share each panel’s scale.',ha='center',fontsize=9,color='#475569')
        fig.subplots_adjust(left=.08,right=.98,top=.80,bottom=.12,wspace=.29,hspace=.3)
        fig.savefig(root/filename,dpi=220,bbox_inches='tight',pad_inches=.18)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--mode',default='fast')
    args=parser.parse_args()
    plot(args.root,args.mode)
