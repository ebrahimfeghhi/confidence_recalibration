"""Reproducible paired outcome tables and cluster bootstrap for issue 40."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from prepare40 import D,LAGS,LABELS
METRICS=('irmsd','lrmsd','fnat','dockq_similarity')
DIR={'irmsd':-1,'lrmsd':-1,'fnat':1,'dockq_similarity':1}

def load():
    m=json.loads((D/'manifest.json').read_text());groups={g['pair_id']:g for g in m['groups']}
    flags={}
    for p in (D/'geometry').glob('*.json'):
        for r in json.loads(p.read_text())['rows']:flags[(r['record'],r['frame'])]=r['geometry_valid']
    data={};raw=[]
    for p in (D/'results').glob('*/*/*/*.json'):
        r=json.loads(p.read_text());key=(r['mode'],r['pair_id'],r['lag_ns'],r['replica'],r['pose_type'])
        if r['status']!='complete':continue
        f=r['frames'];valid=[flags.get((str(p.relative_to(D)),i+1)) for i in range(len(f))]
        data[key]=(f,valid)
        for i,v in enumerate(f):
            raw.append(dict(mode=key[0],pair_id=key[1],round_id=r['round_id'],group=r['group'],lag_ns=key[2],replica=key[3],
                            pose=key[4],frame=i+1,time_ns=(i+1)*r['step_lag_ns'],geometry_valid=valid[i],**v))
    return groups,data,pd.DataFrame(raw)

def one(data,mode,p,lag,rep,pose,metric,summary,strict=False):
    x=data.get((mode,p,lag,rep,pose))
    if x is None:return None
    frames,flags=x
    if strict and not all(v is True for v in flags):return None
    vals=[f[metric] for f in frames]
    if any(v is None for v in vals):return None
    z=np.asarray(vals)
    return float({'final':lambda:z[-1],'mean':z.mean,'sd':z.std,'min':z.min,'max':z.max}[summary]())

def pair_result(data,mode,p,lag,reps,metric,summary,strict=False):
    vals=[[one(data,mode,p,lag,r,l,metric,summary,strict) for r in reps] for l in LABELS]
    if any(v is None for z in vals for v in z):return None
    a,b=map(np.mean,vals);d=DIR[metric]*(a-b)
    return float(d>1e-6),float(abs(d)<=1e-6),float(a),float(b)

def across_subsets(data,groups,mode,lag,subsets,metric,summary,strict=False,required=None):
    # Vectorize same-index subsets while preserving complete pair eligibility.
    all_reps=sorted(set().union(*map(set,subsets)));out={};rates=[]
    ri={r:i for i,r in enumerate(all_reps)}
    picks=np.array([[ri[r] for r in subset] for subset in subsets])
    sums={g:np.zeros(len(subsets)) for g in ('rescue','retention')};counts=defaultdict(int)
    for p in groups:
        if required is not None and p not in required:continue
        values=[[one(data,mode,p,lag,r,l,metric,summary,strict) for r in all_reps] for l in LABELS]
        if any(v is None for row in values for v in row):continue
        a,b=np.asarray(values)[:,picks].mean(axis=2);delta=DIR[metric]*(a-b)
        success=delta>1e-6;ties=np.abs(delta)<=1e-6
        out[p]=dict(success=float(success.mean()),ties=float(ties.mean()),acceptable=float(a.mean()),incorrect=float(b.mean()))
        group=groups[p]['group'];sums[group]+=success;counts[group]+=1
    if counts['rescue'] and counts['retention']:
        rates=((sums['rescue']/counts['rescue']+sums['retention']/counts['retention'])/2).tolist()
    return out,rates

def rate(m,groups,g):
    v=[x['success'] for p,x in m.items() if groups[p]['group']==g]
    return (float(np.mean(v)) if v else None,len(v))

def summarize(m,groups):
    a,na=rate(m,groups,'rescue');b,nb=rate(m,groups,'retention')
    return dict(rescue_rate=a,retention_rate=b,rescue_n=na,retention_n=nb,balanced_accuracy=None if a is None or b is None else (a+b)/2,tie_rate=float(np.mean([x['ties'] for x in m.values()])) if m else None)

def bootstrap(a,b,groups,include_pilot=True):
    ids=sorted((set(a)&set(b))-(set() if include_pilot else {'pilot'}))
    # Resample original matched round IDs; pilot remains separate (fixed additional observation).
    regular=[p for p in ids if p!='pilot'];rounds=sorted({groups[p]['round_id'] for p in regular})
    if not rounds:return {}
    values=np.zeros((len(rounds),2));counts=np.zeros_like(values);lookup={r:i for i,r in enumerate(rounds)}
    for p in regular:
        i=lookup[groups[p]['round_id']];j=0 if groups[p]['group']=='rescue' else 1
        values[i,j]+=a[p]['success']-b[p]['success'];counts[i,j]+=1
    pilot=np.zeros(2);pc=np.zeros(2)
    if 'pilot' in ids:pilot[0]=a['pilot']['success']-b['pilot']['success'];pc[0]=1
    rng=np.random.default_rng(20261220);pick=rng.integers(len(rounds),size=(2000,len(rounds)))
    n=counts[pick].sum(1)+pc;v=values[pick].sum(1)+pilot
    valid=(n>0).all(1)
    if not valid.any():return {}
    z=v[valid]/n[valid];point=(values.sum(0)+pilot)/(counts.sum(0)+pc)
    ans=dict(rescue_n=int(counts[:,0].sum()+pc[0]),retention_n=int(counts[:,1].sum()+pc[1]))
    for k,x,s in [('rescue',point[0],z[:,0]),('retention',point[1],z[:,1]),('balanced',point.mean(),z.mean(1))]:
        ans[k+'_diff']=float(x);ans[k+'_low'],ans[k+'_high']=map(float,np.quantile(s,[.025,.975]))
    return ans

def report(dest):
    dest.mkdir(parents=True,exist_ok=True);groups,data,frames=load()
    frames.to_csv(dest/'frame_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    d=json.loads((D/'adaptive_decision.json').read_text()) if (D/'adaptive_decision.json').exists() else {}
    original=d.get('selected',[])
    prioritized=(D/'priority_override.json').exists()
    chosen=original+([5000] if prioritized else [])
    common=d.get('common_pairs',[p for p in groups if all((('direct',p,lag,r,l) in data) for lag in LAGS for r in range(10) for l in LABELS)])
    coverage=[]
    for mode,lags,n in [('direct',LAGS,10),('seq',original,3)]+([('seq',[5000],10)] if prioritized else []):
        for lag in lags:
            for g in ('rescue','retention'):
                ids=[p for p in groups if groups[p]['group']==g]
                coverage.append(dict(mode=mode,lag_ns=lag,group=g,expected_pairs=len(ids),complete_pairs=sum(all((mode,p,lag,r,l) in data for r in range(n) for l in LABELS) for p in ids),
                                     complete_jobs=sum((mode,p,lag,r,l) in data for p in ids for r in range(n) for l in LABELS),expected_jobs=len(ids)*n*2))
    pd.DataFrame(coverage).to_csv(dest/'coverage.csv',index=False)
    rows=[];points=[];diffs=[];models={}
    def add(name,mode,lag,n,metric,summary,subsets,strict=False,required=None):
        a,rates=across_subsets(data,groups,mode,lag,subsets,metric,summary,strict,required)
        if not a:return
        models[name]=a
        for scope in ('with_pilot','matched_only'):
            z=a if scope=='with_pilot' else {k:v for k,v in a.items() if k!='pilot'}
            rows.append(dict(name=name,mode=mode,lag_ns=lag,replicas=n,metric=metric,summary=summary,strict_geometry=strict,scope=scope,
                             subset_count=len(subsets),subset_sd=float(np.std(rates)) if rates else None,subset_min=min(rates) if rates else None,subset_max=max(rates) if rates else None,**summarize(z,groups)))
        points.extend(dict(name=name,pair_id=p,group=groups[p]['group'],round_id=groups[p]['round_id'],**v) for p,v in a.items())
    # Direct, primary complete common cohort and all requested replica sensitivities.
    for metric in METRICS:
        for lag in LAGS:
            for n in (1,2,3,5,10):
                sub=list(combinations(range(10),n))
                add(f'direct-{lag}-{n}-{metric}','direct',lag,n,metric,'final',sub,required=common)
            add(f'direct-{lag}-strict-{metric}','direct',lag,1,metric,'final',[(r,) for r in range(10)],True,common)
    # Matched replica indices for direct versus sequential. The priority arm also has ten indices.
    for lag in chosen:
        for metric in METRICS:
            for n in ((1,3,10) if lag==5000 and prioritized else (1,3)):
                sub=[tuple(range(10))] if n==10 else list(combinations(range(3),n))
                add(f'direct-matched-{lag}-{n}-{metric}','direct',lag,n,metric,'final',sub)
                for summary in ('final','mean','sd','max','min'):
                    add(f'seq-{lag}-{n}-{metric}-{summary}','seq',lag,n,metric,summary,sub)
                add(f'seq-strict-{lag}-{n}-{metric}-final','seq',lag,n,metric,'final',sub,True)
    def compare(a,b):
        if a not in models or b not in models:return
        for scope in ('with_pilot','matched_only'):
            stat=bootstrap(models[a],models[b],groups,scope=='with_pilot')
            if stat:diffs.append(dict(model=a,reference=b,scope=scope,**stat))
    for metric in METRICS:
        for lag in LAGS:
            if lag!=70:
                for n in (1,2,3,5,10):compare(f'direct-{lag}-{n}-{metric}',f'direct-70-{n}-{metric}')
        for lag in chosen:
            for n in ((1,3,10) if lag==5000 and prioritized else (1,3)):
                compare(f'seq-{lag}-{n}-{metric}-final',f'direct-matched-{lag}-{n}-{metric}')
                for summary in ('mean','sd','max','min'):compare(f'seq-{lag}-{n}-{metric}-{summary}',f'seq-{lag}-{n}-{metric}-final')
            compare(f'seq-{lag}-3-{metric}-final',f'seq-{lag}-1-{metric}-final')
        for lag in LAGS:
            for n in (2,3,5,10):compare(f'direct-{lag}-{n}-{metric}',f'direct-{lag}-1-{metric}')
    pd.DataFrame(rows).to_csv(dest/'metrics.csv',index=False)
    pd.DataFrame(points).to_csv(dest/'per_complex_outcomes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.DataFrame(diffs).to_csv(dest/'paired_bootstrap.csv',index=False)
    if not rows:
        (dest/'RESULTS.md').write_text('# Issue 40 partial results\n\nNo pair has complete direct results across all six durations. The coverage table and per-frame scores preserve completed outputs. No adaptive comparison is made.\n')
        return
    df=pd.DataFrame(rows)
    direct=df[(df['mode']=='direct')&(df.metric=='irmsd')&(df.scope=='with_pilot')&(~df.strict_geometry)&df.name.str.match(r'direct-\d+-\d+-irmsd')]
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for n in (1,2,3,5,10):
        s=direct[direct.replicas==n].sort_values('lag_ns');ax[0].plot(s.lag_ns,s.balanced_accuracy,marker='o',label=str(n))
    ax[0].set(xscale='log',xlabel='Direct propagation horizon (ns)',ylabel='Balanced accuracy',title='Direct propagation');ax[0].legend(title='Replicas')
    s=df[(df.metric=='irmsd')&(df.scope=='with_pilot')&(~df.strict_geometry)&(df.replicas==3)&(df['mode']=='seq')]
    for l in chosen:
        q=s[s.lag_ns==l].set_index('summary').reindex(['final','mean','sd','max','min']);ax[1].plot(q.index,q.balanced_accuracy,marker='o',label=f'{l} ns')
    ax[1].set(title='Sequential, three replicas',ylabel='Balanced accuracy');ax[1].legend()
    for a in ax:a.grid(alpha=.2);a.axhline(.5,color='gray',ls='--',lw=.8)
    fig.savefig(dest/'lag_replica_summary.png',dpi=180);plt.close(fig)
    flags=frames.geometry_valid.value_counts(dropna=False).to_dict() if len(frames) else {}
    text=['# Issue 40 adaptive BioEmu2 study','',f'Completed {len(frames):,} propagation frames; geometry flags {flags}.',
          f'Historical #25 reproduced 28/49 rescue and 30/47 retention. Original direct selected durations: {original}.',
          'The 5 μs priority override and ten-replica analysis are separately documented in priority_report/.' if prioritized else '',
          'All direct durations used for selection share the complete iRMSD evaluable cohort. Selection and comparison use the same cohort, so these exploratory estimates can be optimistically biased. Pilot is separately identified; matched-only rows exclude it.',
          'Subsets and repeated frames are not independent complexes. Confidence intervals resample original matched rounds, keeping additional pilot fixed when included. Geometry-flagged finite values remain in the primary results. Undefined metrics are excluded explicitly. Ties are counted separately and do not count as successes.','',
          '| Lag (ns) | Rescue | Retention | Balanced accuracy | N rescue | N retention |','|---:|---:|---:|---:|---:|---:|']
    for r in direct[direct.replicas==1].sort_values('lag_ns').to_dict('records'):
        text.append(f'| {r["lag_ns"]} | {r["rescue_rate"]:.3f} | {r["retention_rate"]:.3f} | {r["balanced_accuracy"]:.3f} | {r["rescue_n"]} | {r["retention_n"]} |')
    text+=['','[All metrics](metrics.csv) · [Paired bootstrap](paired_bootstrap.csv) · [Per-complex outcomes](per_complex_outcomes.csv.gz) · [Per-frame scores](frame_metrics.csv.gz) · [Figure](lag_replica_summary.png)']
    (dest/'RESULTS.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':report(Path(sys.argv[1]))
