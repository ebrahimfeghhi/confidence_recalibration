"""Compare 70 ns stability descriptors on the 30 paired AutoHMD complexes."""
from itertools import product
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

LABELS=('high-quality','incorrect')
HORIZONS=(5,10,20,30,40,50,60,70)
DESCRIPTORS=('mean','max','sd')
RESAMPLES=2000
SEED=20261220


def mcc(tp,tn,fp,fn):
    denom=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return np.divide(tp*tn-fp*fn,denom,out=np.zeros_like(denom,dtype=float),where=denom>0)


def threshold_fit(scores):
    """Select the best training MCC, then balanced accuracy, deterministically."""
    unique=np.unique(scores)
    thresholds=np.r_[np.nextafter(unique[0],-np.inf),unique[:-1]+np.diff(unique)/2,np.nextafter(unique[-1],np.inf)]
    p=scores[:,:,None]>=thresholds
    tp=p[:,1].sum(0);fp=p[:,0].sum(0);tn=len(scores)-fp;fn=len(scores)-tp
    metric=mcc(tp,tn,fp,fn);balanced=(tp+tn)/(2*len(scores));best=np.flatnonzero(metric==metric.max());best=best[balanced[best]==balanced[best].max()]
    return float(thresholds[best[len(best)//2]])


def loco(scores):
    thresholds=np.array([threshold_fit(np.delete(scores,k,axis=0)) for k in range(len(scores))])
    return scores>=thresholds[:,None],thresholds


def metrics(scores,pred,weights):
    """Paired-complex resampling; each weight replicates both poses together."""
    n=weights.sum(axis=1)
    tp=weights@pred[:,1].astype(float);fp=weights@pred[:,0].astype(float);tn=n-fp;fn=n-tp
    differences=scores[:,1,None]-scores[None,:,0]
    wins=(differences>0)+.5*(differences==0)
    auc=np.einsum('bi,ij,bj->b',weights,wins,weights)/n**2
    ba=(tp+tn)/(2*n)
    paired=weights@((scores[:,1]-scores[:,0])>1e-6).astype(float)/n
    return dict(auroc=auc,balanced_accuracy=ba,mcc=mcc(tp,tn,fp,fn),paired_accuracy=paired,rescue=tp/n,retention=tn/n)


def descriptor(a):
    return np.stack([a.mean(-1),a.max(-1),a.std(-1,ddof=0)],axis=-1)


def collect_bioemu(root):
    rows=[]
    manifest=json.loads((root/'manifest.json').read_text())
    for comp in manifest['complexes']:
        cid=comp['complex_id']
        for label in LABELS:
            for replica in range(3):
                path=root/'results'/cid/label/f'r{replica:02d}.json'
                if not path.exists():continue
                rec=json.loads(path.read_text())
                if rec.get('status')!='complete':continue
                assert len(rec['frames'])==70
                for i,frame in enumerate(rec['frames'],1):
                    for mask,value in frame.items():
                        rows.append(dict(method='bioemu2',mask=mask,complex_id=cid,label=label,replica=replica,time_ns=i,irmsd=value))
    return pd.DataFrame(rows)


def run(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    frame=collect_bioemu(root)
    external=root/'autohmd_irmsd_frames.csv.gz'
    if external.exists():frame=pd.concat([frame,pd.read_csv(external)],ignore_index=True)
    if frame.empty:raise RuntimeError('No completed trajectories available')
    assert not frame.duplicated(['method','mask','complex_id','label','replica','time_ns']).any()
    frame.to_csv(dest/'frame_scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary,poses,pairs,coverage=[],[],[],[];trend=[]
    # Use complete 70 ns trajectories at each duration so the cohort never changes along a curve.
    for (method,mask),part in frame.groupby(['method','mask']):
        time=np.sort(part.time_ns.unique());eligible=[];arrays=[]
        for cid,g in part.groupby('complex_id'):
            values=[]
            for label,r in product(LABELS,range(3)):
                s=g[(g.label==label)&(g.replica==r)].sort_values('time_ns')
                if len(s)!=len(time) or not np.allclose(s.time_ns.to_numpy(),time) or not np.isfinite(s.irmsd).all():break
                values.append(s.irmsd.to_numpy())
            if len(values)==6 and np.isclose(time[-1],70):
                eligible.append(cid);arrays.append(np.array(values).reshape(2,3,-1))
        coverage.append(dict(method=method,mask=mask,complete_pairs=len(eligible),expected_pairs=30))
        if len(eligible)<2:continue
        x=np.array(arrays);rng=np.random.default_rng(SEED);n=len(x)
        picks=rng.integers(0,n,size=(RESAMPLES,n));weights=np.array([np.bincount(row,minlength=n) for row in picks]);point=np.ones((1,n),dtype=int)
        # Group mean trajectory and cluster-level confidence intervals.
        per_pose=x.mean(axis=2)
        for label_index,label in enumerate(LABELS):
            values=per_pose[:,label_index,:];sample=weights@values/n;lo,hi=np.quantile(sample,[.025,.975],axis=0)
            trend.extend(dict(method=method,mask=mask,label=label,time_ns=t,mean_irmsd=y,ci_low=l,ci_high=h,n=n) for t,y,l,h in zip(time,values.mean(0),lo,hi))
        all_replica_draws=np.array(list(product(range(3),repeat=3)))
        for horizon in HORIZONS:
            z=descriptor(x[:,:,:,time<=horizon]);mean=z.mean(axis=2)
            for d,name in enumerate(DESCRIPTORS):
                value=mean[:,:,d];pred,threshold=loco(value)
                stats=metrics(value,pred,point);ci=metrics(value,pred,weights)
                row=dict(method=method,mask=mask,horizon_ns=horizon,descriptor=name,n_complexes=n,threshold_mean=float(threshold.mean()))
                for key,v in stats.items():
                    row[key]=float(v[0]);row[key+'_low'],row[key+'_high']=map(float,np.quantile(ci[key],[.025,.975]))
                summary.append(row)
                for k,cid in enumerate(eligible):
                    replicates=z[k,:,:,d];draws=replicates[:,all_replica_draws].mean(axis=2)
                    delta=(draws[1,:,None]-draws[0,None,:]).ravel();diff_ci=np.quantile(delta,[.025,.975]);pair_win=value[k,1]>value[k,0]+1e-6
                    pairs.append(dict(method=method,mask=mask,horizon_ns=horizon,descriptor=name,complex_id=cid,incorrect_minus_high=value[k,1]-value[k,0],difference_low=diff_ci[0],difference_high=diff_ci[1],paired_win=bool(pair_win),both_predictions_correct=bool(not pred[k,0] and pred[k,1])))
                    for j,label in enumerate(LABELS):
                        lo,hi=np.quantile(draws[j],[.025,.975]);poses.append(dict(method=method,mask=mask,horizon_ns=horizon,descriptor=name,complex_id=cid,label=label,mean_across_replicas=value[k,j],replica_0=replicates[j,0],replica_1=replicates[j,1],replica_2=replicates[j,2],replica_bootstrap_low=lo,replica_bootstrap_high=hi,heldout_threshold=threshold[k],prediction='incorrect' if pred[k,j] else 'high-quality'))
    pd.DataFrame(coverage).to_csv(dest/'coverage.csv',index=False)
    pd.DataFrame(summary).to_csv(dest/'classification_metrics.csv',index=False)
    pd.DataFrame(poses).to_csv(dest/'per_pose.csv',index=False)
    pd.DataFrame(pairs).to_csv(dest/'per_complex.csv',index=False)
    pd.DataFrame(trend).to_csv(dest/'time_curves.csv',index=False)
    if not summary:return
    df=pd.DataFrame(summary);curves=pd.DataFrame(trend);per=pd.DataFrame(poses)
    # Primary original-structure interface. AutoHMD full-resolution and 1 ns comparisons get separate method labels.
    preferred=[(method,mask) for method,mask in df[['method','mask']].drop_duplicates().itertuples(index=False,name=None) if mask=='all_atom' or method.startswith('autohmd')]
    for method,mask in preferred:
        q=df[(df.method==method)&(df['mask']==mask)];v=curves[(curves.method==method)&(curves['mask']==mask)];po=per[(per.method==method)&(per['mask']==mask)&(per.horizon_ns==70)&(per.descriptor=='mean')]
        tag=method.replace('/','_')+'_'+mask
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        for label,color in zip(LABELS,('#126DAB','#D4762E')):
            s=v[v.label==label];ax.plot(s.time_ns,s.mean_irmsd,color=color,label=label);ax.fill_between(s.time_ns,s.ci_low,s.ci_high,color=color,alpha=.15)
        ax.set(xlabel='Simulation time (ns)',ylabel='Mean interface RMSD (Å)',title=f'{method} · {int(q.n_complexes.iloc[0])} matched complexes');ax.legend(frameon=False);ax.grid(alpha=.2);fig.savefig(dest/f'{tag}_trajectory.png',dpi=200);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
        for ax,key,title in zip(axes,('auroc','balanced_accuracy','mcc'),('AUROC','Balanced accuracy','MCC')):
            for name,color in zip(DESCRIPTORS,('#126DAB','#D4762E','#008D72')):
                s=q[q.descriptor==name];ax.plot(s.horizon_ns,s[key],color=color,marker='o',label=name);ax.fill_between(s.horizon_ns,s[key+'_low'],s[key+'_high'],color=color,alpha=.12)
            ax.set(title=title,xlabel='Simulation time (ns)');ax.axhline(0 if key=='mcc' else .5,color='gray',ls='--',lw=.8);ax.grid(alpha=.15)
        axes[0].legend(frameon=False);fig.savefig(dest/f'{tag}_discrimination.png',dpi=200);plt.close(fig)
        fig,ax=plt.subplots(figsize=(5.6,4),layout='constrained');values=[po[po.label==l].mean_across_replicas.to_numpy() for l in LABELS];ax.boxplot(values,labels=LABELS,showfliers=False)
        rng=np.random.default_rng(SEED)
        for j,v in enumerate(values,1):ax.scatter(j+rng.uniform(-.12,.12,len(v)),v,alpha=.65,s=15,color=('#126DAB','#D4762E')[j-1])
        ax.set(ylabel='Mean interface RMSD (Å)',title=f'{method} · 70 ns');ax.grid(axis='y',alpha=.15);fig.savefig(dest/f'{tag}_distribution.png',dpi=200);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path);parser.add_argument('destination',type=Path);args=parser.parse_args();run(args.root,args.destination)
