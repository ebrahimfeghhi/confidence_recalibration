"""Summarize paired benchmark measurements in seconds and plot independent-input variation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(out):
    data=pd.read_csv(out/'timings.csv')
    assert len(data)==36 and set(data.steps)=={20,200} and data.input_id.nunique()==18
    assert (data.groupby(['target_tokens','steps']).size()==3).all()
    keys=['target_tokens','input_id']
    per_input=data.groupby(keys)[['initial_trunk_ms','recycle_update_ms']].mean()/1000
    rows=[]
    for target,g in data.groupby('target_tokens'):
        inp=per_input.loc[target]
        row=dict(target_tokens=target,actual_token_min=int(g.actual_tokens.min()),actual_token_max=int(g.actual_tokens.max()),initial_trunk_s=inp.initial_trunk_ms.mean(),initial_trunk_sd_s=inp.initial_trunk_ms.std(),recycle_s=inp.recycle_update_ms.mean(),recycle_sd_s=inp.recycle_update_ms.std())
        for steps in (20,200):
            a=g[g.steps==steps]
            for label,metric in [('diffusion','diffusion_ms'),('confidence','confidence_ms'),('post_trunk','diffusion_plus_confidence_ms')]:
                row[f'{label}_{steps}_s']=a[metric].mean()/1000;row[f'{label}_{steps}_sd_s']=a[metric].std()/1000
            row[f'peak_memory_{steps}_gib']=a.peak_process_memory_mib_sampled.mean()/1024
        row['diffusion_speedup_200_vs_20']=row['diffusion_200_s']/row['diffusion_20_s'];row['post_trunk_speedup_200_vs_20']=row['post_trunk_200_s']/row['post_trunk_20_s'];rows.append(row)
    table=pd.DataFrame(rows);table.to_csv(out/'timing_seconds_summary.csv',index=False,float_format='%.8g')
    fig,ax=plt.subplots(2,2,figsize=(10.3,7.4));x=table.target_tokens
    blue='#2878b5';orange='#d79035';gray='#738397'
    def line(a, y, sd, label, color):a.errorbar(x,y,yerr=sd,marker='o',markersize=4,lw=1.8,capsize=3,label=label,color=color)
    line(ax[0,0],table.initial_trunk_s,table.initial_trunk_sd_s,'Initial pass',gray);line(ax[0,0],table.recycle_s,table.recycle_sd_s,'One recycling update',blue);ax[0,0].set_title('Trunk computation');ax[0,0].legend(frameon=False)
    line(ax[0,1],table.diffusion_20_s,table.diffusion_20_sd_s,'20 steps',blue);line(ax[0,1],table.diffusion_200_s,table.diffusion_200_sd_s,'200 steps',orange);ax[0,1].set_title('Denoising 30 poses');ax[0,1].legend(frameon=False)
    line(ax[1,0],table.confidence_20_s,table.confidence_20_sd_s,'20 steps',blue);line(ax[1,0],table.confidence_200_s,table.confidence_200_sd_s,'200 steps',orange);ax[1,0].set_title('Confidence scoring of 30 poses');ax[1,0].legend(frameon=False)
    line(ax[1,1],table.post_trunk_20_s,table.post_trunk_20_sd_s,'20 steps',blue);line(ax[1,1],table.post_trunk_200_s,table.post_trunk_200_sd_s,'200 steps',orange);ax[1,1].set_title('Combined denoising + confidence');ax[1,1].legend(frameon=False)
    for a in ax.ravel():
        a.set_xlabel('Target token count');a.set_ylabel('Seconds');a.set_xticks(x);a.grid(alpha=.17);a.spines[['top','right']].set_visible(False);a.set_ylim(bottom=0)
    fig.suptitle('Protenix CUDA timing on RTX PRO 6000 Blackwell',fontsize=15,fontweight='bold');fig.text(.5,.015,'Mean ± sample SD across three distinct complexes at each token size; 30 poses per condition.',ha='center',fontsize=10,color='#475569');fig.tight_layout(rect=(0,.04,1,.94));fig.savefig(out/'cuda_timing.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print(table.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();main(a.output)
