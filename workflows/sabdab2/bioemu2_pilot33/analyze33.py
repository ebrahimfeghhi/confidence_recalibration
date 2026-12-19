"""CPU-only plots and held-out-complex paired ranking comparison for issue 33."""
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr

D=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/bioemu2-native-pilot33'
OUT=D/'analysis'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def rank(values):
    # All feature ranks are label-free within each candidate pool, ties get average ranks.
    return (rankdata(values,method='average')-1)/(len(values)-1) if len(values)>1 else np.full(len(values),.5)


def corr(a,b):
    if len(a)<2 or len(np.unique(a))<2 or len(np.unique(b))<2:return None
    r=float(spearmanr(a,b).statistic);return r if np.isfinite(r) else None


def choose(df,score):
    ranked=df.assign(score=score).sort_values(['score','seed','sample'],ascending=[False,True,True],kind='stable')
    row=ranked.iloc[0];return row


def stats(x):
    values=np.asarray([a for a in x if a is not None and np.isfinite(a)],dtype=float)
    return {'n':len(values),'mean':float(values.mean()) if len(values) else None,'median':float(np.median(values)) if len(values) else None,'q25':float(np.quantile(values,.25)) if len(values) else None,'q75':float(np.quantile(values,.75)) if len(values) else None,'positive':int((values>0).sum())}


def paired_bootstrap(values,rng):
    x=np.array([v for v in values if v is not None and np.isfinite(v)],dtype=float)
    if not len(x):return {'n':0,'mean':None,'ci95':None}
    means=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    return {'n':len(x),'mean':float(x.mean()),'ci95':[float(v) for v in np.quantile(means,[.025,.975])]}


def scatter(group,rows,pdf):
    path=OUT/'scatterplots'/f'{group["cohort_index"]:02d}_{group["input_id"]}.png'
    fig,ax=plt.subplots(figsize=(6.1,4.5),layout='constrained');visible=rows.dropna(subset=['final_interface_displacement_angstrom'])
    points=ax.scatter(visible.dockq,visible.final_interface_displacement_angstrom,c=visible.iptm,vmin=0,vmax=1,cmap='viridis',s=15,alpha=.78,linewidths=0,rasterized=True)
    win=visible[visible.winner]
    if len(win):ax.scatter(win.dockq,win.final_interface_displacement_angstrom,marker='*',s=250,facecolors='none',edgecolors='#D54B40',linewidths=1.7,zorder=4,label='Shipped iPTM winner');ax.legend(frameon=False,loc='upper left')
    else:ax.text(.02,.98,'iPTM winner displacement undefined',transform=ax.transAxes,va='top',fontsize=9,color='#9D3D35')
    ax.axvline(.23,color='#999999',ls='--',lw=1);ax.set(xlim=(-.03,1.03),xlabel='Native DockQ of starting pose',ylabel='Final interface Cα displacement (Å)');ax.set_title(f'{group["cohort_index"]+1:02d} · {group["instance"]} · {group["reference_pair"][0]}–{group["reference_pair"][1]}',loc='left',fontsize=11,fontweight='bold');fig.colorbar(points,ax=ax,label='Shipped interface iPTM',shrink=.85)
    ax.text(.99,.98,f'{group["tokens"]} tokens · {group["stratum"]} winner\n{len(visible)}/450 defined',ha='right',va='top',transform=ax.transAxes,fontsize=8,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none','pad':3})
    ax.spines[['top','right']].set_visible(False);fig.savefig(path,dpi=140);pdf.savefig(fig);plt.close(fig)


def cross_validate(by_input,groups):
    # Five deterministic stratified folds by merged group. Each complex and every pose it contains are held out together.
    rng=np.random.default_rng(20261219);folds=[[] for _ in range(5)]
    for stratum in ('acceptable','incorrect'):
        ids=sorted(g['input_id'] for g in groups if g['stratum']==stratum and len(by_input[g['input_id']])>=3);rng.shuffle(ids)
        for i,ident in enumerate(ids):folds[i%5].append(ident)
    all_ids=set(ident for f in folds for ident in f);rows=[];weights=[]
    for f,test_ids in enumerate(folds):
        train_ids=sorted(all_ids-set(test_ids));design=[];target=[]
        for ident in train_ids:
            d=by_input[ident];n=len(d);x=np.column_stack((rank(d.iptm),rank(-d.final_interface_displacement_angstrom)));y=rank(d.dockq);w=np.sqrt(1/n);design.append(np.column_stack((np.ones(n),x))*w);target.append(y*w)
        if not design or not test_ids:continue
        coef=np.linalg.lstsq(np.concatenate(design),np.concatenate(target),rcond=None)[0];weights.append({'fold':f,'train_inputs':len(train_ids),'test_inputs':len(test_ids),'intercept':float(coef[0]),'iptm_rank_weight':float(coef[1]),'negative_displacement_rank_weight':float(coef[2]),'test_ids':test_ids})
        for ident in test_ids:
            d=by_input[ident];base=d.iptm.to_numpy();combined=coef[0]+coef[1]*rank(base)+coef[2]*rank(-d.final_interface_displacement_angstrom.to_numpy());ship=choose(d,base);new=choose(d,combined);base_r=corr(d.dockq,base);new_r=corr(d.dockq,combined)
            rows.append({'input_id':ident,'stratum':str(d.stratum.iloc[0]),'fold':f,'n_common_eligible':len(d),'iptm_spearman':base_r,'combined_spearman':new_r,'delta_spearman':new_r-base_r if base_r is not None and new_r is not None else None,'iptm_top1_dockq':float(ship.dockq),'combined_top1_dockq':float(new.dockq),'delta_top1_dockq':float(new.dockq-ship.dockq),'iptm_top1_acceptable':int(ship.dockq>=.23),'combined_top1_acceptable':int(new.dockq>=.23),'delta_top1_acceptable':int(new.dockq>=.23)-int(ship.dockq>=.23),'iptm_top1_ge_049':int(ship.dockq>=.49),'combined_top1_ge_049':int(new.dockq>=.49),'delta_top1_ge_049':int(new.dockq>=.49)-int(ship.dockq>=.49),'baseline_seed':int(ship.seed),'baseline_sample':int(ship['sample']),'combined_seed':int(new.seed),'combined_sample':int(new['sample'])})
    assert len(rows)==(len(all_ids) if len(all_ids)>=2 else 0) and len({r['input_id'] for r in rows})==len(rows)
    rng=np.random.default_rng(20261219);comparison={}
    for stratum in ('all','acceptable','incorrect'):
        subset=[r for r in rows if stratum=='all' or r['stratum']==stratum];comparison[stratum]={'inputs':len(subset)}
        for name in ('spearman','top1_dockq','top1_acceptable','top1_ge_049'):
            comparison[stratum][name]={'iptm':stats([r['iptm_'+name] for r in subset]),'combined':stats([r['combined_'+name] for r in subset]),'paired_delta':paired_bootstrap([r['delta_'+name] for r in subset],rng)}
    return rows,weights,comparison


def main():
    assert json.loads((D/'run/handoff.json').read_text())['restored'];manifest=json.loads((D/'manifest.json').read_text());groups=manifest['inputs'];(OUT/'scatterplots').mkdir(exist_ok=True);all_rows=[];metrics=[];by_input={};physicality=Counter();geometry=json.loads((OUT/'geometry_summary.json').read_text())
    with PdfPages(OUT/'all_complex_scatterplots.pdf') as pdf:
        for g in groups:
            path=OUT/'geometry'/f'{g["input_id"]}.json';data=json.loads(path.read_text());rows=pd.DataFrame(data['rows']);all_rows.extend(data['rows']);scatter(g,rows,pdf);visible=rows.dropna(subset=['final_interface_displacement_angstrom']).copy();by_input[g['input_id']]=visible if data['summary']['complete']==450 else visible.iloc[:0]
            row={'input_id':g['input_id'],'cohort_index':g['cohort_index'],'merged_group':g['merged_group'],'stratum':g['stratum'],'tokens':g['tokens'],'endpoints':data['summary']['complete'],'undefined_masks':data['summary']['undefined_masks'],'geometry_flagged':data['summary']['physicality_flagged'],'geometry_passed':data['summary']['physicality_passed'],'defined_for_analysis':len(visible),'full_shipped_top1_dockq':g['winner']['dockq'],'full_shipped_top1_iptm':g['winner']['iptm'],'oracle_dockq':g['max_dockq'],'iptm_spearman':corr(visible.dockq,visible.iptm),'negative_displacement_spearman':corr(visible.dockq,-visible.final_interface_displacement_angstrom),'iptm_displacement_spearman':corr(visible.iptm,-visible.final_interface_displacement_angstrom),'winner_displacement_defined':bool(visible.winner.any())}
            metrics.append(row);physicality.update(r['geometry_reason'] for r in data['rows'] if r['geometry_valid'] is False)
    pd.DataFrame(metrics).to_csv(OUT/'complex_metrics.csv',index=False)
    # Retain compact per-pose scores, displacement and geometry flags/counts; no coordinate data.
    df=pd.DataFrame(all_rows);df['geometry_counts']=df['geometry_counts'].map(lambda v:json.dumps(v,separators=(',',':')) if isinstance(v,dict) else '');df.to_csv(OUT/'pose_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rows,weights,comparison=cross_validate(by_input,groups);pd.DataFrame(rows).to_csv(OUT/'heldout_paired.csv',index=False);summary={'cohort_manifest_sha256':sha(D/'manifest.json'),'geometry':geometry,'geometry_flag_reasons':dict(physicality),'folds':weights,'paired_comparison':comparison,'spearman_distributions':{},'method':'Equal complex weights. Stratified deterministic five-fold held-out complex comparison; within-complex average-tie percentile iPTM and negative displacement features, DockQ percentile regression target; common defined-mask candidate pool for both shipped and combined rankings. All finite geometry-flagged endpoints retained; no mask imputation; no Val or Test.'}
    for s in ('all','acceptable','incorrect'):
        subset=[m for m in metrics if s=='all' or m['stratum']==s];summary['spearman_distributions'][s]={k:stats([m[k] for m in subset]) for k in ('iptm_spearman','negative_displacement_spearman','iptm_displacement_spearman')}
        summary['spearman_distributions'][s]['inputs']=len(subset);summary['spearman_distributions'][s]['undefined_masks']=sum(m['undefined_masks'] for m in subset);summary['spearman_distributions'][s]['winners_undefined']=sum(not m['winner_displacement_defined'] for m in subset)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    # Compact cohort-level figure with equal-complex points and paired held-out change.
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained');table=pd.DataFrame(metrics);paired=pd.DataFrame(rows,columns=list(rows[0]) if rows else ['stratum','delta_top1_dockq'])
    for i,(s,color) in enumerate([('acceptable','#217587'),('incorrect','#BC7049')]):
        subset=table[table.stratum==s];x=np.arange(len(subset));jitter=np.random.default_rng(i+21).uniform(-.075,.075,len(subset));
        for k,col in enumerate(['iptm_spearman','negative_displacement_spearman']):axes[0].scatter(np.full(len(subset),k+i*.22-.11)+jitter,subset[col],color=color,s=23,alpha=.65,label=f'{s} winner' if k==0 else None)
        v=paired[paired.stratum==s];axes[1].scatter(np.full(len(v),i)+np.random.default_rng(i+32).uniform(-.14,.14,len(v)),v.delta_top1_dockq,color=color,s=25,alpha=.7)
        if len(v):
            avg=v.delta_top1_dockq.mean();axes[1].plot([i-.18,i+.18],[avg,avg],color='black',lw=2)
    if not rows:axes[1].text(.5,.5,'Insufficient complete complexes for held-out fit',ha='center',va='center',transform=axes[1].transAxes)
    for ax in axes:ax.axhline(0,color='#a0a0a0',lw=.9);ax.spines[['right','top']].set_visible(False)
    axes[0].set(xticks=[0,1],xticklabels=['iPTM','− displacement'],ylabel='Within-complex Spearman');axes[0].legend(frameon=False,fontsize=9);axes[1].set(xticks=[0,1],xticklabels=['Acceptable winner','Incorrect winner'],ylabel='Held-out combined − shipped top-1 DockQ');axes[0].set_title('a   Association with native DockQ',loc='left',fontweight='bold');axes[1].set_title('b   Paired ranking change',loc='left',fontweight='bold');fig.savefig(OUT/'cohort_summary.png',dpi=180);fig.savefig(OUT/'cohort_summary.pdf');plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('geometry','folds')},indent=2),flush=True)

if __name__=='__main__':main()
