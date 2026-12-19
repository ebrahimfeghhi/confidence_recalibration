"""Sweep greedy diversity similarity thresholds on the exact Issue 28 Train cohort."""
import argparse
import json
from pathlib import Path
import time
from collections import defaultdict,Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from evaluate import greedy,metrics,matched_metrics,load_input,validate_snapshot,safety,synthetic,KS,TS,KEY,METRICS,BASELINE_HASH

CUTS=(.23,.35,.49,.60,.70,.80,.90)


def aggregate(df):
    return df.groupby(['method','input_id','instance'],sort=True)[METRICS].mean().groupby(level=['method','input_id']).mean().groupby(level='method').mean()


def evaluate(root,snapshot,previous,out):
    synthetic();validate_snapshot(root,snapshot);out.mkdir(parents=True,exist_ok=True)
    entries=[e for e in json.loads((root/'plan_index.json').read_text())['inputs'] if e['split']=='train'];assert len(entries)==2135 and sum(e['interfaces'] for e in entries)==6784
    rows=[];paired=[];counts=[];audit=defaultdict(Counter);start=time.monotonic();peak=0;minimum=float('inf')
    for j,e in enumerate(entries,1):
        plan,matrix,flags,seeds,samples=load_input(root,e)
        for i,iface in enumerate(plan['interfaces']):
            dq=np.asarray(iface['native_dockq'],float);iptm=np.asarray(iface['shipped_iptm'],float);order=np.lexsort((samples,seeds,-iptm));base=metrics(dq,order)
            key=dict(zip(KEY,[e['input_id'],*iface['key']],strict=True));rows.append({**key,'method':'iptm',**base})
            for cutoff in CUTS:
                name=f'{cutoff:.2f}';leaders,stats=greedy(order,matrix[i],flags[i],threshold=cutoff)
                val=metrics(dq,leaders);matched=matched_metrics(dq,order,len(leaders));assert val['best_1']==matched['best_1']==base['best_1']
                rows.append({**key,'method':name,**val});paired.append({**key,'method':name,**matched});counts.append({**key,'method':name,'leader_count':len(leaders)})
                audit[name].update(stats);audit[name]['cap_interfaces']+=len(leaders)==100
        if j%50==0 or j==len(entries):
            ram,host=safety();peak=max(peak,ram);minimum=min(minimum,host);print(f'{j}/{len(entries)} inputs; {time.monotonic()-start:.1f}s; RAM {ram:.1f} GB',flush=True)
    df=pd.DataFrame(rows);matched=pd.DataFrame(paired);counts=pd.DataFrame(counts)
    assert len(df)==6784*8 and len(matched)==len(counts)==6784*7
    old=pd.read_csv(previous/'per_interface.csv.gz',keep_default_na=False,dtype={k:str for k in KEY})
    for name,past in [('iptm','iptm'),('0.23','diverse_strict')]:
        a=df[df.method==name].set_index(KEY).sort_index();b=old[old.method==past].set_index(KEY).sort_index();assert a.index.equals(b.index);assert np.max(np.abs(a[METRICS].to_numpy(float)-b[METRICS].to_numpy(float)))<1e-12
    primary=aggregate(df);match=aggregate(matched);summary=[]
    base=primary.loc['iptm']
    for name in ['iptm',*[f'{c:.2f}' for c in CUTS]]:
        value=primary.loc[name];group=counts[counts.method==name].leader_count.to_numpy() if name!='iptm' else np.full(6784,450)
        for k in KS:
            row={'method':name,'K':k,'mean_size':float(np.minimum(group,k).mean()),'reaches_K_pct':100*float((group>=k).mean()),'underfilled_interfaces':int((group<k).sum())}
            for metric,scale in [(f'success_{t:.2f}_{k}',100) for t in TS]+[(f'best_{k}',1)]:
                label=metric.rsplit('_',1)[0];row[label]=float(value[metric]*scale);row[label+'_gain']=float((value[metric]-base[metric])*scale)
                if name!='iptm':row[label+'_matched_iptm']=float(match.loc[name,metric]*scale);row[label+'_matched_gain']=float((value[metric]-match.loc[name,metric])*scale)
            summary.append(row)
    result=pd.DataFrame(summary);result.to_csv(out/'threshold_sweep.csv',index=False);df.to_csv(out/'per_interface_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0});counts.to_csv(out/'leader_counts.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    status={'train_inputs':2135,'interfaces':6784,'source_sha256':BASELINE_HASH,'thresholds':list(CUTS),'policy':'strict defined pair comparisons; no 8 Å contact filter; no backfill; same first pose and original denominator','exact_issue28_baseline_and_023_check':'passed','seconds':time.monotonic()-start,'peak_account_ram_gb':peak,'min_host_available_ram_gb':minimum,'selection_audit':{k:dict(v) for k,v in audit.items()}}
    (out/'audit.json').write_text(json.dumps(status,indent=2)+'\n')
    report(result,out);figures(result,out);paired_intervals(df,out)


def paired_intervals(df,out,replicates=4000,seed=20261228):
    # Same model-input bootstrap unit and hierarchy as the main results.
    inputs=df.groupby(['method','input_id','instance'],sort=True)[METRICS].mean().groupby(level=['method','input_id']).mean()
    base=inputs.loc['iptm',METRICS];n=len(base);names=[f'{c:.2f}' for c in CUTS]
    x=np.concatenate([inputs.loc[name,METRICS].reindex(base.index).to_numpy()-base.to_numpy() for name in names],axis=1)
    rng=np.random.default_rng(seed);sim=[]
    for start in range(0,replicates,128):
        weights=rng.multinomial(n,np.full(n,1/n),size=min(128,replicates-start));sim.append(weights@x/n)
    bounds=np.quantile(np.concatenate(sim),[.025,.975],axis=0);means=x.mean(axis=0);rows=[]
    for j,name in enumerate(names):
        for i,metric in enumerate(METRICS):
            k=j*len(METRICS)+i;scale=100 if metric.startswith('success') else 1
            rows.append({'cutoff':name,'metric':metric,'gain':means[k]*scale,'lower95':bounds[0,k]*scale,'upper95':bounds[1,k]*scale,'replicates':replicates,'seed':seed})
    table=pd.DataFrame(rows);table.to_csv(out/'paired_bootstrap.csv',index=False)
    text=['','## Paired 95% intervals at K=20','','Bootstrap 4,000 resamples of the 2,135 model inputs with replacement. Success gains are percentage points. The final column gives the absolute mean DockQ gain.','','| Cutoff | ≥0.23 | ≥0.49 | ≥0.80 | Mean best DockQ |','|---|---:|---:|---:|---:|']
    for name in names:
        vals=[]
        for m in ('success_0.23_20','success_0.49_20','success_0.80_20','best_20'):
            r=table[(table.cutoff==name)&(table.metric==m)].iloc[0];digits=4 if m.startswith('best') else 2
            vals.append(f'{r.gain:+.{digits}f} [{r.lower95:+.{digits}f}, {r.upper95:+.{digits}f}]')
        text.append('| '+' | '.join([name,*vals])+' |')
    path=out/'REPORT.md';initial=path.read_text().split('\n## Paired 95% intervals at K=20')[0].rstrip();path.write_text(initial+'\n'+'\n'.join(text)+'\n')


def report(result,out):
    lines=['# Greedy diversity similarity-threshold sweep','','All 2,135 Train model inputs, 6,784 scored interfaces, and 450 poses per input. Exact issue #28 strict undefined-direction policy, iPTM ordering, reference correspondence, equal-input weighting, no backfill, and 100-leader cap. The 0.23 cutoff and shipped per-interface results are reproduced exactly. Every selected pair satisfies the corresponding strict similarity threshold.','','Cells show performance and gain vs plain iPTM (percentage points for success; absolute gain for mean best DockQ).']
    base=result[result.method=='iptm'].set_index('K')
    for metric,title,pct in [(f'success_{t:.2f}',f'Success@K, DockQ ≥ {t:.2f}',True) for t in TS]+[('best','Mean best DockQ',False)]:
        lines.extend(['',f'## {title}','','| Similarity cutoff | '+ ' | '.join(map(str,KS))+' |','|---|'+ '---:|'*len(KS)])
        for name in ['iptm',*[f'{c:.2f}' for c in CUTS]]:
            a=result[result.method==name].set_index('K');cells=[f'{a.loc[k,metric]:.2f}% ({a.loc[k,metric+"_gain"]:+.2f})' if pct else f'{a.loc[k,metric]:.4f} ({a.loc[k,metric+"_gain"]:+.4f})' for k in KS];lines.append('| '+ ' | '.join(['Shipped iPTM' if name=='iptm' else '<'+name,*cells])+' |')
    lines.extend(['','## Tradeoff at K=20','','| Cutoff | ≥0.23 | ≥0.80 | Mean best DockQ | Mean actual size |','|---|---:|---:|---:|---:|'])
    for r in result[result.K==20].to_dict('records'):lines.append(f'| {r["method"]} | {r["success_0.23"]:.2f}% ({r["success_0.23_gain"]:+.2f}) | {r["success_0.80"]:.2f}% ({r["success_0.80_gain"]:+.2f}) | {r["best"]:.4f} ({r["best_gain"]:+.4f}) | {r["mean_size"]:.2f} |')
    lines.extend(['','## Retained shortlist size','','Each cell gives mean actual size / fraction reaching the requested K. Counts are computed over reference interfaces.','','| Cutoff | '+' | '.join(map(str,KS))+' |','|---|'+ '---:|'*len(KS)])
    for name in ['iptm',*[f'{c:.2f}' for c in CUTS]]:
        a=result[result.method==name].set_index('K');lines.append('| '+' | '.join([name,*[f'{a.loc[k,"mean_size"]:.1f} / {a.loc[k,"reaches_K_pct"]:.1f}%' for k in KS]])+' |')
    lines.extend(['','The full `threshold_sweep.csv` contains matched-size iPTM controls, matched gains and underfilled counts for every cutoff and K. The Train-only sweep is exploratory. No Test or Val inputs are used.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def figures(result,out):
    cut_names=[f'{c:.2f}' for c in CUTS];labels=[str(k) for k in KS];fig,axes=plt.subplots(2,2,figsize=(11,7.6));shown=[(f'success_{t:.2f}',f'DockQ ≥ {t:.2f}',True) for t in TS]+[('best','Mean best DockQ',False)]
    for ax,(metric,title,pct) in zip(axes.flat,shown):
        data=result[result.method!='iptm'].pivot(index='method',columns='K',values=metric+'_gain').loc[cut_names,list(KS)].to_numpy();lim=max(abs(data).max(),.0001);img=ax.imshow(data,cmap='RdBu',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim),aspect='auto')
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v=data[i,j];text=f'{v:+.2f}' if pct else f'{v:+.3f}';ax.text(j,i,text,ha='center',va='center',fontsize=9,color='white' if abs(v)>.65*lim else '#202020')
        ax.set_xticks(range(len(KS)),labels);ax.set_yticks(range(len(cut_names)),cut_names);ax.set_xlabel('Shortlist size K');ax.set_ylabel('Similarity cutoff');ax.set_title(title+(' · pp' if pct else ' · Δ'),loc='left',fontsize=12,fontweight='bold');fig.colorbar(img,ax=ax,shrink=.82,pad=.03)
    fig.suptitle('Greedy diversity threshold sweep · gain over shipped iPTM',fontsize=16,fontweight='bold',y=.98);fig.subplots_adjust(left=.09,right=.97,top=.89,bottom=.09,wspace=.36,hspace=.35);fig.savefig(out/'threshold_gain_heatmap.png',dpi=180,bbox_inches='tight');fig.savefig(out/'threshold_gain_heatmap.pdf',bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('snapshot',type=Path);p.add_argument('previous',type=Path);p.add_argument('out',type=Path);p.add_argument('--bootstrap-only',action='store_true');a=p.parse_args();
    if a.bootstrap_only:paired_intervals(pd.read_csv(a.out/'per_interface_metrics.csv.gz',keep_default_na=False,dtype={**{k:str for k in KEY},'method':str}),a.out)
    else:evaluate(a.root,a.snapshot,a.previous,a.out)
