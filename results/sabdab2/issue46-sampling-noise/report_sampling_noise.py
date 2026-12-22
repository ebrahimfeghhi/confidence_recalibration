"""Summarize 1,000 disjoint groups-of-five comparisons per fixed trunk."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sampling_noise import D,OUT,REPEATS,atomic,digest

PERCENTILES=(1,5,10,20,25,50,75,80,90,95,99)
THRESHOLDS=(0,.02,.05,.10)


def distribution(x):
    values=np.ravel(x);positive=values[values>0]
    return dict(draws=len(values),mean=float(values.mean()),sd=float(values.std()),tie_fraction=float(np.mean(values==0)),
                signed_percentiles={str(p):float(v) for p,v in zip(PERCENTILES,np.percentile(values,PERCENTILES),strict=True)},
                fraction_exceeding={str(t):float(np.mean(values>t)) for t in THRESHOLDS},
                positive_draws=len(positive),positive_only_percentiles={str(p):float(v) for p,v in zip(PERCENTILES,np.percentile(positive,PERCENTILES),strict=True)} if len(positive) else {})


def main(partial=False):
    all_rows=[];differences=[];full=[];splits=[];max_error=0
    for receipt in sorted(OUT.glob('*.json')):
        meta=json.loads(receipt.read_text());path=receipt.with_suffix('.npz');assert digest(path)==meta['sha256']
        with np.load(path,allow_pickle=False) as z:
            ids=z['seed_ids'];v=z['sampled_agreements'];f=z['full_agreement'];err=z['first5_abs_error'];assert v.shape==(5,2,REPEATS) and len(f)==5;d=v[:,1,:]-v[:,0,:];split=str(z['split']);ident=str(z['input_id']);assert np.isfinite(d).all()
            for i,seed in enumerate(ids):
                x=d[i];pos=x[x>0];all_rows.append(dict(split=split,input_id=ident,seed=int(seed),full_agreement=float(f[i]),mean_difference=float(x.mean()),sd_difference=float(x.std()),mean_absolute_difference=float(np.abs(x).mean()),tie_fraction=float(np.mean(x==0)),positive_draws=len(pos),**{f'p{p}_signed':float(np.percentile(x,p)) for p in (80,90,95,99)},**{f'fraction_gt_{t}':float(np.mean(x>t)) for t in THRESHOLDS}))
            differences.append(d);full.append(f);splits.extend([split]*5);max_error=max(max_error,float(err.max()))
    d=np.concatenate(differences);full=np.concatenate(full);splits=np.asarray(splits);out=D/('report_partial' if partial else 'report');out.mkdir(exist_ok=True)
    if not partial:assert len(all_rows)==12495 and np.count_nonzero(splits=='train')==10675 and np.count_nonzero(splits=='val')==1820
    with (out/'per_seed_noise.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]),lineterminator='\n');w.writeheader();w.writerows(all_rows)
    metrics=[];bins=[];edges=np.linspace(0,1,11);fig,axes=plt.subplots(2,2,figsize=(11,7.7));colors={'train':'#3777a8','val':'#ce833b'}
    for row,split in enumerate(('train','val')):
        mask=splits==split;v=d[mask];a=full[mask];m=distribution(v);m.update(split=split,seeds=len(v),inputs=len(v)//5);metrics.append(m)
        axis=axes[row,0];axis.hist(v.ravel(),bins=np.linspace(-1,1,161),density=True,color=colors[split],alpha=.85);axis.axvline(0,color='#333333',linewidth=1)
        for t in (.02,.05,.10):axis.axvline(t,color='#a34f25',linestyle='--',alpha=.7,linewidth=.8)
        axis.set(xlim=(-1,1),xlabel='Agreement difference (B − A)',ylabel='Density');axis.set_title(f'{split.title()} · {len(v):,} seeds',loc='left',fontweight='bold')
        axis.spines['top'].set_visible(False);axis.spines['right'].set_visible(False)
        for lo,hi in zip(edges[:-1],edges[1:]):
            maskbin=(a>=lo)&((a<hi) if hi<1 else (a<=hi+1e-6));x=v[maskbin];
            if len(x):bins.append(dict(split=split,agreement_lower=float(lo),agreement_upper=float(hi),seeds=len(x),draws=x.size,mean_absolute_difference=float(np.abs(x).mean()),p90_absolute=float(np.percentile(np.abs(x),90)),p95_signed=float(np.percentile(x,95)),fraction_gt_005=float(np.mean(x>.05)),fraction_gt_010=float(np.mean(x>.1))))
        b=[r for r in bins if r['split']==split];axis=axes[row,1];centers=[(r['agreement_lower']+r['agreement_upper'])/2 for r in b]
        axis.plot(centers,[r['p95_signed'] for r in b],color=colors[split],marker='o',label='95th percentile, signed');axis.plot(centers,[r['mean_absolute_difference'] for r in b],color=colors[split],linestyle='--',marker='o',alpha=.7,label='Mean absolute difference')
        axis.set(xlim=(0,1),ylim=(0,None),xlabel='Full 30-pose agreement',ylabel='Agreement difference');axis.set_title('Sampling noise by agreement',loc='left',fontweight='bold');axis.legend(frameon=False,fontsize=9);axis.spines['top'].set_visible(False);axis.spines['right'].set_visible(False);axis.grid(axis='y',color='#eeeeee')
    fig.suptitle('Agreement variation from different five-pose samples',x=.085,ha='left',fontsize=17,fontweight='bold');fig.text(.085,.925,'Fixed 10-pass trunk · 20-step poses · 1,000 disjoint comparisons per seed',color='#555555',fontsize=11);fig.subplots_adjust(top=.87,bottom=.09,left=.085,right=.97,hspace=.43,wspace=.27);fig.savefig(out/'five_pose_sampling_noise.png',dpi=200,bbox_inches='tight');plt.close(fig)
    with (out/'noise_by_full_agreement.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(bins[0]),lineterminator='\n');w.writeheader();w.writerows(bins)
    atomic(out/'metrics.json',dict(seeds=len(all_rows),draws=len(all_rows)*REPEATS,max_first5_abs_error=max_error,results=metrics));print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args();main(args.partial)
