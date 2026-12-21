"""Paired agreement and accuracy changes with whole-input bootstrap intervals."""
import csv,json,sys,gzip
from pathlib import Path
import numpy as np
from fold43 import D,sha,frozen,atomic

METRICS=('agreement','mean_iptm','mean_dockq','selected_dockq','oracle_dockq','no_contact_rate')


def measure(d,q,m,no):
    return np.array([m,q.mean(1).mean(),d.mean(1).mean(),d[np.arange(len(d)),np.argmax(q,axis=1)].mean(),d.max(1).mean(),no.mean()])


def summarize():
    dest=D/'report';dest.mkdir(exist_ok=True);rows=[];paired=[];paired_ids=[];complete=0;prefix_rows=[];pose_rows=[];interface_rows=[]
    for g in json.loads((D/'selection_cached_gap02.json').read_text())['inputs']:
        pair=[]
        for r in g['chosen']:
            key=f"{g['input_id']}-s{r['seed']}";path=D/'scores'/key;extended=D/'extended'/key
            if (extended/'ready.json').exists():
                prefix=json.loads((extended/'prefix_verification.json').read_text());prefix_rows.append(prefix)
                for v in json.loads((extended/'pose-index.json').read_text())['poses']:
                    pose_rows.append(dict(input_id=g['input_id'],merged_group=g['merged_group'],label=r['label'],seed=r['seed'],passes=15,**v))
            if not (path/'complete.json').exists():continue
            with (path/'interface_scores.csv').open() as f:
                interface_rows.extend(dict(label=r['label'],passes=15,**v) for v in csv.DictReader(f))
            receipt=json.loads((path/'complete.json').read_text());assert sha(path/'matrix.npz')==receipt['matrix_sha256'];d0=np.asarray(r['baseline_native_dockq']);q0=np.asarray(r['baseline_iptm']);f0=np.asarray(r['baseline_no_contact']);base=measure(d0,q0,r['baseline_agreement'],f0)
            with np.load(path/'matrix.npz',allow_pickle=False) as z:
                assert z['interfaces'].tolist()==g['interfaces'];m=z['dockq'];f=z['no_contact'];a=z['native_dockq_iptm']
            ij=np.triu_indices(30,1);agreement=float(((m[:,ij[0],ij[1]].astype(float)+m[:,ij[1],ij[0]].astype(float))*.5).mean(1).mean());new=measure(a[:,:,0],a[:,:,1],agreement,f);pair.append((base,new));rows.append([g['input_id'],g['merged_group'],r['label'],r['seed'],*base,*new,*(new-base)])
        if len(pair)==2:paired.append(pair);paired_ids.append((g['input_id'],g['merged_group']));complete+=1
    with (dest/'per_seed.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['input_id','merged_group','seed_group','seed',*[f'{depth}_{m}' for depth in ('baseline','extended','change') for m in METRICS]]);w.writerows(rows)
    for name,records in [('prefix_checks.csv',prefix_rows),('pose_index.csv',pose_rows),('per_pose_scores.csv.gz',interface_rows)]:
        if records:
            opener=gzip.open if name.endswith('.gz') else open
            with opener(dest/name,'wt',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    if not paired:
        atomic(dest/'coverage.json',dict(complete_pairs=0,expected_pairs=94,completed_seeds=len(rows)));return dest
    a=np.array(paired);d=a[:,:,1]-a[:,:,0]
    with (dest/'per_input.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['input_id','merged_group',*[f'{label}_{depth}_{m}' for label in ('low','high') for depth in ('baseline','extended','change') for m in METRICS],*[f'low_minus_high_change_{m}' for m in METRICS]])
        for j,(ident,cluster) in enumerate(paired_ids):
            vals=[v for k in range(2) for block in (a[j,k,0],a[j,k,1],d[j,k]) for v in block];w.writerow([ident,cluster,*vals,*(d[j,0]-d[j,1])])
    rng=np.random.default_rng(43);idx=rng.integers(0,len(a),size=(10000,len(a)));samples=d[idx].mean(1);results=[]
    for j,label in enumerate(('low','high')):
        for k,m in enumerate(METRICS):
            lo,hi=np.quantile(samples[:,j,k],[.025,.975]);results.append([label,m,float(a[:,j,0,k].mean()),float(a[:,j,1,k].mean()),float(d[:,j,k].mean()),float(lo),float(hi),float((d[:,j,k]>0).mean())])
    for k,m in enumerate(METRICS):
        lo,hi=np.quantile(samples[:,0,k]-samples[:,1,k],[.025,.975]);results.append(['low_minus_high_change',m,'','',float((d[:,0,k]-d[:,1,k]).mean()),float(lo),float(hi),float((d[:,0,k]>d[:,1,k]).mean())])
    with (dest/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['seed_group','metric','baseline','extended','change','ci_low','ci_high','fraction_increasing']);w.writerows(results)
    atomic(dest/'coverage.json',dict(complete_pairs=complete,expected_pairs=94,completed_seeds=len(rows)))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(10,4.7));colors=['#377eb8','#e28c3d']
    for j,label in enumerate(('Low agreement','High agreement')):
        ax[0].scatter(a[:,j,0,0],a[:,j,1,0],label=label,s=24,alpha=.65,color=colors[j]);ax[1].scatter(d[:,j,0],np.full(len(d),j)+np.random.default_rng(43+j).uniform(-.17,.17,len(d)),color=colors[j],alpha=.6,s=20);ax[1].scatter(d[:,j,0].mean(),j,marker='D',color='black',s=55,zorder=4)
    ax[0].plot([0,1],[0,1],ls='--',color='gray');ax[0].set(xlim=(0,1),ylim=(0,1),xlabel='Agreement, 10 passes',ylabel='Agreement, 15 passes');ax[0].legend(frameon=False);ax[1].axvline(0,ls='--',color='gray');ax[1].set(yticks=[0,1],yticklabels=['Low agreement','High agreement'],xlabel='Agreement change (15 − 10 passes)');ax[1].invert_yaxis()
    fig.suptitle(f'Extra trunk passes: {complete} completed input pairs',fontweight='bold');fig.tight_layout();fig.savefig(dest/'paired_changes.png',dpi=180,bbox_inches='tight');plt.close(fig)
    return dest


if __name__=='__main__':summarize()
