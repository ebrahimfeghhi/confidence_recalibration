"""Render the preregistered direct-stage paired discrimination results."""
from pathlib import Path
import argparse
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

LAGS=(10,70,250,500,1000,5000)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    root=args.run;out=args.out;out.mkdir(parents=True,exist_ok=True)
    decision=json.loads((root/'adaptive_decision.json').read_text())
    manifest=json.loads((root/'manifest.json').read_text())
    pairs={g['pair_id']:g for g in manifest['groups']}
    common=decision['common_pairs']; assert len(common)==len(set(common))
    rows=[]
    for ident in common:
        g=pairs[ident];group=g['group']
        for lag in LAGS:
            for replica in range(10):
                path=root/'results/direct'/ident/f'lag{lag:04d}'
                a=json.loads((path/f'r{replica:02d}-acceptable.json').read_text())
                b=json.loads((path/f'r{replica:02d}-incorrect.json').read_text())
                assert a['status']==b['status']=='complete'
                assert a['lag_ns']==b['lag_ns']==lag and a['replica']==b['replica']==replica
                x=a['frames'][0]['irmsd'];y=b['frames'][0]['irmsd']
                assert x is not None and y is not None and np.isfinite([x,y]).all()
                rows.append(dict(pair_id=ident,group=group,round_id=g['round_id'],lag_ns=lag,replica=replica,acceptable_irmsd=x,
                                 incorrect_irmsd=y,success=float(y-x>1e-6),tie=float(abs(y-x)<=1e-6)))
    df=pd.DataFrame(rows);by_pair=df.groupby(['pair_id','group','round_id','lag_ns'],as_index=False)[['success','tie']].mean()
    # Keep matched A/B members in the same bootstrap cluster; the extra pilot is fixed in the inclusive analysis.
    def summarize(lag,include_pilot):
        x=by_pair[by_pair.lag_ns==lag]
        if not include_pilot:x=x[x.pair_id!='pilot']
        regular=x[x.pair_id!='pilot'];rounds=sorted(regular.round_id.unique())
        values=np.zeros((len(rounds),2));counts=np.zeros_like(values);idx={r:i for i,r in enumerate(rounds)}
        for row in regular.itertuples():
            i=idx[row.round_id];j=int(row.group=='retention')
            values[i,j]+=row.success;counts[i,j]+=1
        pilot=np.zeros(2);pcount=np.zeros(2)
        ps=x[x.pair_id=='pilot']
        if len(ps):pilot[0]=ps.success.iloc[0];pcount[0]=1
        denom=counts.sum(0)+pcount;assert (denom>0).all()
        rates=(values.sum(0)+pilot)/denom
        rng=np.random.default_rng(20261220)
        pick=rng.integers(len(rounds),size=(5000,len(rounds)))
        n=counts[pick].sum(1)+pcount
        good=(n>0).all(1)
        samples=(values[pick].sum(1)+pilot)[good]/n[good]
        rates=np.r_[rates,rates.mean()];samples=np.c_[samples,samples.mean(1)]
        ci=np.quantile(samples,[.025,.975],axis=0)
        return [dict(lag_ns=lag,scope='including_pilot' if include_pilot else 'matched_only',metric=metric,
                     rate=float(rates[i]),ci_low=float(ci[0,i]),ci_high=float(ci[1,i]),rescue_n=int(denom[0]),retention_n=int(denom[1]))
                for i,metric in enumerate(('rescue','retention','balanced_accuracy'))]
    all_stats=[r for lag in LAGS for incl in (True,False) for r in summarize(lag,incl)]
    table=pd.DataFrame(all_stats)
    main=table[table.scope=='including_pilot']
    expected={v['lag_ns']:v for v in decision['scores']['irmsd']}
    for r in main.itertuples():
        k={'rescue':'rescue_rate','retention':'retention_rate','balanced_accuracy':'balanced_accuracy'}[r.metric]
        assert abs(r.rate-expected[r.lag_ns][k])<1e-12,(r,expected[r.lag_ns])
    table.to_csv(out/'direct_lag_results.csv',index=False)
    by_pair.to_csv(out/'direct_lag_per_complex.csv',index=False)
    df.to_csv(out/'direct_lag_per_replica.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    fig,axes=plt.subplots(1,3,figsize=(12.2,4.75),sharey=True)
    fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.76,wspace=.17)
    ink='#172334';muted='#526273';colors=['#2468a5','#218377','#6c55a1']
    n=main.iloc[0]
    fig.text(.08,.95,'Direct BioEmu2 pose discrimination',fontsize=18,fontweight='semibold',color=ink,va='top')
    fig.text(.08,.872,f'{int(n.rescue_n)} rescue + {int(n.retention_n)} retention pairs · 10 independent endpoints per pose at each lag',fontsize=10,color=muted)
    fig.text(.08,.827,'Mean success over matched replica indices · 95% bootstrap intervals over matched complex rounds',fontsize=9.5,color=muted)
    xx=np.arange(6)
    lo=min(.5,float(main.ci_low.min()));hi=max(.5,float(main.ci_high.max()))
    ymin=max(0,float(np.floor((lo-.045)*10)/10));ymax=min(1,float(np.ceil((hi+.045)*10)/10))
    if ymax-ymin<.35:ymin=max(0,ymin-.1);ymax=min(1,ymax+.1)
    for ax,metric,label,color in zip(axes,('rescue','retention','balanced_accuracy'),('Rescue','Retention','Balanced accuracy'),colors):
        subset=main[main.metric==metric].sort_values('lag_ns')
        y=subset.rate.to_numpy();l=subset.ci_low.to_numpy();h=subset.ci_high.to_numpy()
        ax.errorbar(xx,y,yerr=np.maximum(0,np.array([y-l,h-y])),fmt='o-',lw=1.8,ms=5.5,c=color,ecolor=color,elinewidth=1.1,capsize=3,zorder=3)
        ax.axhline(.5,color='#97a4b0',ls='--',lw=.9,zorder=1)
        ax.set(xlabel='Propagation lag (ns)',xticks=xx,xticklabels=['10','70','250','500','1,000','5,000'],ylim=(ymin,ymax))
        ax.set_title(label,loc='left',fontsize=12,fontweight='semibold',color=ink,pad=10)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.grid(axis='y',alpha=.16)
        ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#bdc6cf')
        ax.tick_params(length=0,labelsize=9,colors=muted,pad=5)
        ax.xaxis.label.set_color(muted)
        for i,v in enumerate(y):
            offset=.018 if h[i]+.035<ymax else -.018
            ax.annotate(f'{v*100:.1f}%',(i,h[i] if offset>0 else l[i]),xytext=(0,4 if offset>0 else -4),
                        textcoords='offset points',ha='center',va='bottom' if offset>0 else 'top',fontsize=8,color=color,fontweight='medium')
    fig.text(.08,.065,f'Sequential horizons selected by preregistered rule: {", ".join(f"{v:,}" for v in decision["selected"])} ns.  Dashed line: 50%.',fontsize=9,color=muted)
    fig.savefig(out/'direct_lag_results.png',dpi=200,facecolor='white')
    fig.savefig(out/'direct_lag_results.pdf',facecolor='white')
    plt.close(fig)
    print(table[table.scope=='including_pilot'].pivot(index='lag_ns',columns='metric',values='rate').to_string())
    print('Selected:',decision['selected'],'complete pairs:',len(common))
if __name__=='__main__':main()
