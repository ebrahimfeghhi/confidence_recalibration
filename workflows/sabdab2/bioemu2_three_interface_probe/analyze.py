"""Summarize direct BioEmu2 ranking on 12 fixed poses per selected interface."""
from pathlib import Path
import json
import gzip
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def run(root,dest):
    dest.mkdir(parents=True,exist_ok=True);m=json.loads((root/'manifest.json').read_text());rows=[];summaries=[]
    bundle=root/'endpoint_records.json.gz';records={}
    if bundle.exists():
        with gzip.open(bundle,'rt') as f:records={(r['complex_id'],r['label'],r['replica']):r for r in json.load(f)}
        assert len(records)==108
    for g in m['groups']:
        cid=g['complex_id'];part=[]
        for label in g['pose_order']:
            pose=g['poses'][label];r=[]
            for replica in range(3):
                rec=records[cid,label,replica] if records else json.loads((root/'results'/cid/label/f'r{replica:02d}.json').read_text());assert rec['status']=='complete' and rec['lag_ns']==1000 and rec['replica']==replica and rec['source_sha256']==pose['source_sha256'];r.append(rec['irmsd']['irmsd'])
            part.append(dict(interface=cid,reference_pair='-'.join(g['reference_pair']),label=label,seed=pose['seed'],sample_id=pose['sample_id'],dockq=pose['dockq'],iptm=pose['iptm'],mean_irmsd=float(np.mean(r)),replica0=r[0],replica1=r[1],replica2=r[2],interface_CA=len(pose['mask_indices'])))
        q=pd.DataFrame(part);assert len(q)==12;assert q.iptm.idxmax()==q.index[q.label=='iptm_top'][0] and q.dockq.idxmax()==q.index[q.label=='dockq_oracle'][0]
        for key,ascending,rank in [('iptm',False,'iptm_rank'),('mean_irmsd',True,'bioemu_rank'),('dockq',False,'oracle_rank')]:
            order=q.sort_values([key,'seed','sample_id'],ascending=[ascending,True,True]);q.loc[order.index,rank]=np.arange(1,13)
        top=q.loc[q.iptm_rank==1].iloc[0];bio=q.loc[q.bioemu_rank==1].iloc[0];oracle=q.loc[q.oracle_rank==1].iloc[0]
        summaries.append(dict(interface=cid,reference_pair='-'.join(g['reference_pair']),iptm_selected_dockq=float(top.dockq),bioemu_selected_dockq=float(bio.dockq),bioemu_selected_label=bio.label,oracle_dockq=float(oracle.dockq),bioemu_oracle_rank=int(oracle.bioemu_rank),iptm_oracle_rank=int(oracle.iptm_rank),bioemu_first_acceptable_rank=int(q.loc[q.dockq>.23,'bioemu_rank'].min()),iptm_first_acceptable_rank=int(q.loc[q.dockq>.23,'iptm_rank'].min()),bioemu_spearman=float(spearmanr(-q.mean_irmsd,q.dockq).statistic),iptm_spearman=float(spearmanr(q.iptm,q.dockq).statistic)))
        rows.extend(q.to_dict('records'))
    data=pd.DataFrame(rows);data.to_csv(dest/'per_pose.csv',index=False);summary=pd.DataFrame(summaries);summary.to_csv(dest/'per_interface.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.2),sharey=True);fig.subplots_adjust(left=.065,right=.985,bottom=.14,top=.76,wspace=.08)
    for ax,g in zip(axes,m['groups']):
        q=data[data.interface==g['complex_id']]
        for rank,label,color in [('iptm_rank','Shipped iPTM','#126DAB'),('bioemu_rank','BioEmu2 iRMSD','#D4762E')]:
            s=q.sort_values(rank);ax.plot(s[rank],s.dockq,marker='o',markersize=4,color=color,label=label)
        ax.axhline(q.dockq.max(),color='#777777',ls='--',lw=1,label='Oracle');ax.set_title(g['complex_id'].split('_')[1][-4:].upper()+' '+'-'.join(g['reference_pair']));ax.set(xticks=[1,3,6,9,12],xlabel='Rank (1 = top scored)',ylim=(0,1.05));ax.grid(alpha=.17)
    axes[0].set_ylabel('True DockQ');handles,legend_labels=axes[0].get_legend_handles_labels();fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.5,.88),ncol=3,frameon=False,fontsize=9);fig.suptitle('Three iPTM ranking failures · 12 poses each · 1 μs direct BioEmu2',fontweight='bold',y=.98);fig.savefig(dest/'ranking_comparison.png',dpi=220);plt.close(fig)
    (dest/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n');print(summary.to_string(index=False),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
