"""Direct endpoint stability for six lags, with paired-complex LOCO evaluation."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze import LABELS,metrics,loco,RESAMPLES,SEED
from run import fitted_rmsd
from prepare_inputs import sha

LAGS=(30,70,100,250,500,1000)


def run(root,dest):
    dest.mkdir(parents=True,exist_ok=True);manifest=json.loads((root/'manifest.json').read_text());raw=[]
    shared_path=root/'autohmd_shared_masks.json';shared=json.loads(shared_path.read_text()) if shared_path.exists() else {}
    for comp in manifest['complexes']:
        cid=comp['complex_id']
        for lag in LAGS:
            for label in LABELS:
                for r in range(3):
                    path=root/'results_direct'/cid/f'lag{lag:04d}'/label/f'r{r:02d}.json'
                    if not path.exists():continue
                    rec=json.loads(path.read_text());assert rec['status']=='complete' and rec['steps']==1 and rec['actual_dt_ps']==lag*1000
                    assert (rec['complex_id'],rec['label'],rec['lag_ns'],rec['replica'])==(cid,label,lag,r)
                    values=dict(rec['irmsd'])
                    if cid in shared and label in shared[cid]:
                        ids=shared[cid][label];start=np.load(root/'inputs'/cid/'starts.npy',allow_pickle=False)[LABELS.index(label)];assert sha(path.with_suffix('.npy'))==rec['coords_sha256'];end=np.load(path.with_suffix('.npy'),allow_pickle=False)
                        values['shared_autohmd']=fitted_rmsd(end[ids].astype(float),start[ids].astype(float))
                    for mask,value in values.items():raw.append(dict(complex_id=cid,label=label,lag_ns=lag,replica=r,mask=mask,irmsd=value,seed=rec['seed'],source_sha256=rec['source_sha256'],coords_sha256=rec['coords_sha256']))
    if not raw:raise RuntimeError('Direct endpoint results not available')
    frame=pd.DataFrame(raw);assert not frame.duplicated(['complex_id','label','lag_ns','replica','mask']).any() and np.isfinite(frame.irmsd).all()
    frame.to_csv(dest/'endpoint_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rows=[];poses=[];pairs=[];coverage=[]
    for mask,part in frame.groupby('mask'):
        expected=set((l,r,g) for l in LABELS for r in range(3) for g in LAGS);eligible=[]
        for cid,g in part.groupby('complex_id'):
            actual=set(zip(g.label,g.replica,g.lag_ns))
            coverage.append(dict(mask=mask,complex_id=cid,endpoints=len(actual),expected=36))
            if actual==expected:eligible.append(cid)
        if len(eligible)<2:continue
        n=len(eligible);rng=np.random.default_rng(SEED);draw=rng.integers(n,size=(RESAMPLES,n));weights=np.array([np.bincount(row,minlength=n) for row in draw]);point=np.ones((1,n),dtype=int)
        for lag in LAGS:
            x=part[(part.lag_ns==lag)&part.complex_id.isin(eligible)].pivot(index='complex_id',columns=['label','replica'],values='irmsd').reindex(index=eligible,columns=pd.MultiIndex.from_product([LABELS,range(3)]))
            replicas=x.to_numpy().reshape(n,2,3);scores=replicas.mean(2);pred,threshold=loco(scores);stats=metrics(scores,pred,point);ci=metrics(scores,pred,weights)
            row=dict(mask=mask,lag_ns=lag,n_complexes=n,replicas=3,threshold_mean=float(threshold.mean()))
            for key,v in stats.items():row[key]=float(v[0]);row[key+'_low'],row[key+'_high']=map(float,np.quantile(ci[key],[.025,.975]))
            rows.append(row)
            draw3=np.array(list(__import__('itertools').product(range(3),repeat=3)))
            for k,cid in enumerate(eligible):
                sample=replicas[k][:,draw3].mean(axis=2)
                delta=(sample[1,:,None]-sample[0,None,:]).ravel();lo,hi=np.quantile(delta,[.025,.975]);pairs.append(dict(mask=mask,lag_ns=lag,complex_id=cid,incorrect_minus_high=scores[k,1]-scores[k,0],difference_low=lo,difference_high=hi,paired_win=bool(scores[k,1]>scores[k,0]+1e-6)))
                for j,label in enumerate(LABELS):
                    lo,hi=np.quantile(sample[j],[.025,.975]);poses.append(dict(mask=mask,lag_ns=lag,complex_id=cid,label=label,mean_irmsd=scores[k,j],replica_0=replicas[k,j,0],replica_1=replicas[k,j,1],replica_2=replicas[k,j,2],replica_bootstrap_low=lo,replica_bootstrap_high=hi,heldout_threshold=threshold[k],prediction='incorrect' if pred[k,j] else 'high-quality'))
    pd.DataFrame(coverage).to_csv(dest/'coverage.csv',index=False);pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False);pd.DataFrame(poses).to_csv(dest/'per_pose.csv',index=False);pd.DataFrame(pairs).to_csv(dest/'per_complex.csv',index=False)
    if not rows:return
    data=pd.DataFrame(rows);q=data[data['mask']=='all_atom'].sort_values('lag_ns');fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,key,ref,title in zip(axes,('auroc','balanced_accuracy','mcc'),(.933,.90,.80),('AUROC','Balanced accuracy','MCC')):
        if not q.empty:
            ax.plot(q.lag_ns,q[key],marker='o',color='#126DAB',label='BioEmu2 direct');ax.fill_between(q.lag_ns,q[key+'_low'],q[key+'_high'],color='#126DAB',alpha=.14)
        ax.axhline(ref,color='#D4762E',ls='--',label='Published AutoHMD 70 ns');ax.axhline(0 if key=='mcc' else .5,color='gray',ls=':',lw=.8)
        ax.set(xscale='log',xticks=list(LAGS),xticklabels=['30','70','100','250','500','1000'],xlabel='Direct propagation lag (ns)',title=title,ylim=(-.1,1.05) if key=='mcc' else (.3,1.05));ax.grid(alpha=.15)
    axes[0].legend(frameon=False,fontsize=8);fig.suptitle(f'Identical starting poses · {int(q.n_complexes.iloc[0]) if not q.empty else 0}/30 matched complexes');fig.savefig(dest/'direct_discrimination.png',dpi=220);plt.close(fig)
    shared_comparison=[]
    autohmd_path=root/'autohmd_irmsd_frames.csv.gz'
    if shared and autohmd_path.exists():
        auto=pd.read_csv(autohmd_path)
        direct=frame[frame['mask']=='shared_autohmd']
        for lag in (30,70):
            direct_part=direct[direct.lag_ns==lag].groupby(['complex_id','label']).irmsd.mean().unstack('label').reindex(columns=LABELS)
            for method in ('autohmd_1ns','autohmd_full'):
                p=auto[(auto.method==method)&(auto.time_ns<=lag)]
                grouped=p.groupby(['complex_id','label','replica']).irmsd.mean().groupby(['complex_id','label']).mean().unstack('label').reindex(columns=LABELS)
                common=sorted(set(direct_part.dropna().index)&set(grouped.dropna().index));n=len(common)
                if n<2:continue
                rng=np.random.default_rng(SEED);draw=rng.integers(n,size=(RESAMPLES,n));weights=np.array([np.bincount(z,minlength=n) for z in draw]);point=np.ones((1,n),dtype=int)
                for name,s in [('bioemu2_direct',direct_part), (method,grouped)]:
                    scores=s.loc[common].to_numpy();pred,_=loco(scores);stats=metrics(scores,pred,point);ci=metrics(scores,pred,weights);rr=dict(comparison_method=method,method=name,lag_ns=lag,n_complexes=n,mask='shared_autohmd')
                    for key,v in stats.items():rr[key]=float(v[0]);rr[key+'_low'],rr[key+'_high']=map(float,np.quantile(ci[key],[.025,.975]))
                    shared_comparison.append(rr)
        pd.DataFrame(shared_comparison).to_csv(dest/'matched_autohmd_comparison.csv',index=False)
    result=dict(primary_mask='all_atom',metrics=q.to_dict('records'),all_metrics=rows,matched_autohmd_comparison=shared_comparison,published_autohmd=dict(auroc_mean_irmsd=.933,balanced_accuracy=.90,mcc=.80,source='https://doi.org/10.1093/bioinformatics/btag757'),classification='Leave-one-complex-out threshold optimized by training MCC, then BA; paired-complex bootstrap of held-out predictions')
    atomic=dest/'summary.tmp';atomic.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');atomic.replace(dest/'summary.json');print(q[['lag_ns','n_complexes','auroc','balanced_accuracy','mcc','paired_accuracy']].to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('dest',type=Path);args=p.parse_args();run(args.root,args.dest)
