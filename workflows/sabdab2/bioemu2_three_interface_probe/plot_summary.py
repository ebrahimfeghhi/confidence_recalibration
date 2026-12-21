"""Plot top-ranked DockQ and the rank of the oracle for the three interfaces."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def plot(path,output):
    p=pd.read_csv(path);g=[]
    for cid,s in p.groupby('interface',sort=False):
        oracle=s[s.label=='dockq_oracle'].iloc[0];ship=s[s.iptm_rank==1].iloc[0];bio=s[s.bioemu_rank==1].iloc[0]
        g.append((cid.split('_')[1][-4:].upper()+' '+oracle.reference_pair,ship.dockq,bio.dockq,oracle.dockq,int(oracle.iptm_rank),int(oracle.bioemu_rank)))
    labels=[v[0] for v in g];x=np.arange(len(g));blue='#126DAB';orange='#D4762E';fig,axes=plt.subplots(1,2,figsize=(9.2,4.1),layout='constrained',gridspec_kw={'width_ratios':[1.15,1]});ax=axes[0]
    for offset,index,color in [(-.19,1,blue),(.19,2,orange)]:
        bars=ax.bar(x+offset,[v[index] for v in g],width=.34,color=color,zorder=3)
        for bar in bars:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,f'{bar.get_height():.3f}',ha='center',fontsize=9,color=color,fontweight='bold')
    for i,v in enumerate(g):ax.hlines(v[3],i-.39,i+.39,color='#777777',linestyle='--',linewidth=1.5,zorder=2)
    ax.set(title='Quality of the top-ranked pose',ylabel='Selected DockQ',xticks=x,xticklabels=labels,ylim=(0,1.10));ax.axhline(.23,color='#999999',linestyle=':',linewidth=1,zorder=1);ax.text(2.45,.25,'Acceptable (0.23)',ha='right',color='#777777',fontsize=8);ax.grid(axis='y',alpha=.15);ax.spines[['top','right']].set_visible(False)
    ax=axes[1];y=np.arange(len(g))
    for i,v in enumerate(g):
        ax.hlines(i,v[5],v[4],color='#B8B8B8',lw=2,zorder=1);ax.scatter(v[4],i,s=75,color=blue,zorder=3);ax.scatter(v[5],i,s=75,color=orange,zorder=3);ax.text(v[4],i-.18,str(v[4]),ha='center',fontsize=10,color=blue,fontweight='bold');ax.text(v[5],i+.23,str(v[5]),ha='center',fontsize=10,color=orange,fontweight='bold')
    ax.set(title='Rank of the true best pose',xlabel='Rank (1 = best)',yticks=y,yticklabels=labels,xticks=[1,3,5,7,9,12],xlim=(.5,12.5),ylim=(2.6,-.5));ax.axvline(1,color='#777777',ls='--',lw=1);ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('BioEmu2 rescued two of three iPTM ranking failures',fontsize=15,fontweight='bold');fig.legend(handles=[Patch(color=blue,label='Shipped iPTM'),Patch(color=orange,label='BioEmu2'),Line2D([0],[0],color='#777777',ls='--',label='Oracle (best available)')],loc='lower center',bbox_to_anchor=(.5,-.10),ncol=3,frameon=False)
    fig.savefig(output,dpi=220,bbox_inches='tight',facecolor='white');plt.close(fig)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('per_pose',type=Path);a.add_argument('output',type=Path);args=a.parse_args();plot(args.per_pose,args.output)
