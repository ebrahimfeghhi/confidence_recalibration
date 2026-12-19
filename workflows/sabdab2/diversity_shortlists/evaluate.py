"""Greedy shipped-iPTM-ranked diversity shortlists from verified Train matrices."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

KS=(1,5,10,20,50,100)
TS=(.23,.49,.80)
KEY=['input_id','instance','ref_chain1','ref_chain2']
METRICS=[f'success_{t:.2f}_{k}' for t in TS for k in KS]+[f'best_{k}' for k in KS]
BASELINE_HASH='8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4'


def greedy(order,matrix,no_contact,zero_convention=False,threshold=.23):
    """Only the prediction matrix and score order participate in selection."""
    leaders=np.empty(100,dtype=np.int64);leaders[0]=order[0];n=1;stats=Counter()
    for candidate in order[1:]:
        if n==100:break
        previous=leaders[:n]
        # Float64 arithmetic preserves full precision of both saved float32 values.
        a=matrix[candidate,previous].astype(np.float64);b=matrix[previous,candidate].astype(np.float64)
        missing=~np.isfinite(a)|~np.isfinite(b);flagged=no_contact[candidate]|no_contact[previous]
        unresolved=missing if zero_convention else (missing|flagged)
        similarity=(a+b)*.5
        stop=np.flatnonzero(unresolved|(similarity>=threshold))
        visited=int(stop[0])+1 if stop.size else n
        stats['candidates_scanned']+=1;stats['pair_comparisons']+=visited
        stats['flagged_pairs_visited']+=int(flagged[:visited].sum());stats['numeric_missing_pairs']+=int(missing[:visited].sum())
        if stop.size:
            if unresolved[stop[0]]:stats['unresolved_rejections']+=1
            else:stats['similarity_rejections']+=1
            continue
        leaders[n]=candidate;n+=1
    chosen=leaders[:n].copy();assert len(set(chosen))==n and chosen[0]==order[0]
    assert stats['candidates_scanned']==n-1+stats['unresolved_rejections']+stats['similarity_rejections']
    if n>1:
        idx=np.triu_indices(n,1);sub=matrix[np.ix_(chosen,chosen)].astype(np.float64);s=(sub+sub.T)*.5
        assert np.isfinite(s[idx]).all() and (s[idx]<threshold).all()
        if not zero_convention:assert not no_contact[chosen].any()
    return chosen,dict(stats)


def metrics(dockq,ranking):
    vals=dockq[ranking];assert len(vals)>0
    out={f'best_{k}':float(vals[:k].max()) for k in KS}
    for t in TS:
        for k in KS:out[f'success_{t:.2f}_{k}']=int(out[f'best_{k}']>=t)
    assert all(out[f'best_{a}']<=out[f'best_{b}'] for a,b in zip(KS,KS[1:]))
    assert out[f'best_{KS[-1]}']<=float(dockq.max())
    return out


def matched_metrics(dockq,order,leader_count):
    out={f'best_{k}':float(dockq[order[:min(k,leader_count)]].max()) for k in KS}
    for t in TS:
        for k in KS:out[f'success_{t:.2f}_{k}']=int(out[f'best_{k}']>=t)
    return out


def validate_snapshot(root,original):
    h=hashlib.sha256();n=0
    with gzip.open(root/'scores_snapshot.csv.gz','rb') as f:
        h.update(f.readline())
        for line in f:
            if line.startswith(b'train,'):h.update(line);n+=1
    with gzip.open(original,'rb') as f:old=hashlib.file_digest(f,'sha256').hexdigest()
    assert n==3365100 and h.hexdigest()==old==BASELINE_HASH


def load_input(root,entry):
    with gzip.open(root/'plans'/f'{entry["input_id"]}.json.gz','rt') as f:plan=json.load(f)
    digest=plan.pop('source_hash');assert digest==entry['source_hash']==hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert plan['split']=='train' and len(plan['poses'])==450
    path=root/'train'/f'{entry["input_id"]}.npz'
    with np.load(path,allow_pickle=False) as z:
        assert str(z['source_hash'])==digest
        axes=z['interfaces'].tolist();seeds=z['seed_ids'];samples=z['sample_ids'];matrix=z['dockq'];flags=z['no_contact_reference'];pairs=z['model_chain_pairs'];native=z['native_dockq'];iptm=z['shipped_iptm']
    assert axes==[v['key'] for v in plan['interfaces']] and matrix.shape==(len(axes),450,450)
    assert list(zip(seeds,samples))==[(s,p) for s in range(500000,500015) for p in range(30)]==[(p['seed'],p['sample']) for p in plan['poses']]
    assert flags.shape==(len(axes),450) and pairs.shape==(len(axes),450,2)
    if not np.isfinite(matrix).all():raise ValueError(f'Unexpected missing numerical matrix values: {entry["input_id"]}')
    assert matrix.min()>=0 and matrix.max()<=1.00001
    for i,iface in enumerate(plan['interfaces']):
        assert pairs[i].tolist()==iface['model_pairs'];assert np.array_equal(iptm[i],iface['shipped_iptm'])
        assert np.max(abs(np.asarray(iface['native_dockq'],float)-native[i]))<=1e-6
        assert np.all(matrix[i][flags[i],:]==0)
    return plan,matrix,flags,seeds,samples


def evaluate_input(root,entry):
    plan,matrix,flags,seeds,samples=load_input(root,entry)
    rows=[];audit=[];leaders_rows=[]
    for i,iface in enumerate(plan['interfaces']):
        dq=np.asarray(iface['native_dockq'],float);score=np.asarray(iface['shipped_iptm'],float)
        order=np.lexsort((samples,seeds,-score));m=matrix[i];f=flags[i]
        strict,st=greedy(order,m,f);zero,zt=greedy(order,m,f,True)
        k=dict(zip(KEY,[entry['input_id'],*iface['key']],strict=True));base=metrics(dq,order)
        # Baseline K=15 is audited against #26, although not in the requested plots.
        base['best_15']=float(dq[order[:15]].max())
        for t in TS:base[f'success_{t:.2f}_15']=int(base['best_15']>=t)
        oracle=float(dq.max());rows.append({**k,'method':'iptm','leader_count':450,'oracle':oracle,**base})
        for name,chosen,stats in [('diverse_strict',strict,st),('diverse_zero',zero,zt)]:
            selected=metrics(dq,chosen);matched=matched_metrics(dq,order,len(chosen));assert selected['best_1']==base['best_1']==matched['best_1']
            rows.append({**k,'method':name,'leader_count':len(chosen),'oracle':oracle,**selected})
            rows.append({**k,'method':'matched_'+name,'leader_count':len(chosen),'oracle':oracle,**matched})
            audit.append({**k,'method':name,'leader_count':len(chosen),'no_contact_poses':int(f.sum()),'no_contact_winner':int(f[order[0]]),'unresolved_rejections':stats.get('unresolved_rejections',0),'similarity_rejections':stats.get('similarity_rejections',0),'flagged_pairs_visited':stats.get('flagged_pairs_visited',0),'numeric_missing_pairs':stats.get('numeric_missing_pairs',0),'pair_comparisons':stats.get('pair_comparisons',0),'candidates_scanned':stats.get('candidates_scanned',0),'unscanned_after_cap':449-stats.get('candidates_scanned',0)})
            leaders_rows.append({**k,'method':name,'leaders_seed_sample':';'.join(f'{seeds[j]}:{samples[j]}' for j in chosen)})
    return rows,audit,leaders_rows


def safety():
    p=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/memory.current');ram=int(p.read_text());host=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'))
    if ram>170e9 or host<200e9:raise RuntimeError(f'Resource guard: account {ram/1e9:.1f} GB, host available {host/1e9:.1f} GB')
    return ram/1e9,host/1e9


def synthetic():
    # Candidate 2 is rejected by leader 0, and never serves as a leader for 3.
    m=np.eye(5);m[0,1]=.1;m[1,0]=.2;m[0,2]=.18;m[2,0]=.28;m[0,3]=.1;m[3,0]=.1;m[1,3]=.1;m[3,1]=.1;m[2,3]=m[3,2]=.9;m[4,:]=0;m[:,4]=0
    flags=np.array([False,False,False,False,True]);order=np.arange(5)
    # Construct exact equality using identical .23 values, no tolerance.
    m[0,2]=m[2,0]=.23
    strict,_=greedy(order,m,flags);zero,_=greedy(order,m,flags,True)
    assert strict.tolist()==[0,1,3] and zero.tolist()==[0,1,3,4]
    strict,_=greedy(np.array([4,0,1,2,3]),m,flags);assert strict.tolist()==[4]


def weight(df,columns):
    return df.groupby(['method','input_id','instance'],sort=True)[columns].mean().groupby(level=['method','input_id']).mean().groupby(level='method').mean()


def summarize(df,checks,leaders,baseline,out,timing):
    old=pd.read_csv(baseline/'interface_metrics.csv.gz',keep_default_na=False,dtype={k:str for k in KEY}).set_index(KEY).sort_index()
    base=df[df.method=='iptm'].set_index(KEY).sort_index();assert base.index.equals(old.index)
    overlap=[f'best_{k}' for k in (1,5,10,15)]+[f'success_{t:.2f}_{k}' for t in TS for k in (1,5,10,15)]
    difference=np.max(abs(base[overlap].to_numpy(float)-old[overlap].to_numpy(float)));assert difference<1e-12
    # Preserve full-pool oracle from the fixed reference labels.
    for t in TS:df[f'oracle_{t:.2f}']=(df.oracle>=t).astype(int)
    weighted=weight(df,METRICS+['oracle']+[f'oracle_{t:.2f}' for t in TS]);assert len(weighted)==5
    methods=['iptm','diverse_strict','matched_diverse_strict','diverse_zero','matched_diverse_zero']
    rows=[];coverage=[]
    for method in methods:
        group=df[df.method==method];values=weighted.loc[method];assert len(group)==6784
        for k in KS:
            row={'method':method,'K':k,**{f'success_ge_{t:.2f}_pct':100*values[f'success_{t:.2f}_{k}'] for t in TS},'mean_best_dockq':values[f'best_{k}']}
            rows.append(row);n=group.leader_count.to_numpy();coverage.append({'method':method,'K':k,'interfaces':len(n),'reaching_K':int((n>=k).sum()),'fraction_reaching_K':float((n>=k).mean()),'average_actual_size':float(np.minimum(n,k).mean()),'underfilled_interfaces':int((n<k).sum())})
    oracle={'method':'oracle','K':450,**{f'success_ge_{t:.2f}_pct':100*weighted.loc['iptm',f'oracle_{t:.2f}'] for t in TS},'mean_best_dockq':weighted.loc['iptm','oracle']};rows.append(oracle)
    table=pd.DataFrame(rows);coverage=pd.DataFrame(coverage);checks=pd.DataFrame(checks);leaders=pd.DataFrame(leaders)
    assert set(checks.method)=={'diverse_strict','diverse_zero'} and len(checks)==2*6784
    cols=[f'success_ge_{t:.2f}_pct' for t in TS]+['mean_best_dockq'];gains=[]
    for arm,control in [('diverse_strict','iptm'),('diverse_strict','matched_diverse_strict'),('diverse_zero','iptm'),('diverse_zero','matched_diverse_zero')]:
        a=table[table.method==arm].set_index('K');b=table[table.method==control].set_index('K')
        for k in KS:gains.append({'method':arm,'control':control,'K':k,**{c:float(a.loc[k,c]-b.loc[k,c]) for c in cols}})
    gains=pd.DataFrame(gains)
    status={'train_inputs':2135,'poses':960750,'scored_interfaces':6784,'scored_pose_interface_rows':3052800,'snapshot_sha256':BASELINE_HASH,'matrix_precision':'stored float32 values; pair average uses float64; strict <0.23','missing_numeric_scores':0,'max_issue26_per_interface_difference':float(difference),'timing':timing,'comparison_coverage':{}}
    for method in ('diverse_strict','diverse_zero'):
        g=checks[checks.method==method];status['comparison_coverage'][method]={'no_contact_poses':int(g.no_contact_poses.sum()),'undefined_directional_nonself_scores':int(g.no_contact_poses.sum()*449),'interfaces_with_no_contact_pose':int((g.no_contact_poses>0).sum()),'no_contact_top1_winners':int(g.no_contact_winner.sum()),'interfaces_with_unresolved_rejections':int((g.unresolved_rejections>0).sum()),'unresolved_candidate_rejections':int(g.unresolved_rejections.sum()),'visited_pairs_with_undefined_direction':int(g.flagged_pairs_visited.sum()),'numeric_missing_pairs':int(g.numeric_missing_pairs.sum()),'total_pair_comparisons':int(g.pair_comparisons.sum()),'similarity_rejections':int(g.similarity_rejections.sum()),'interfaces_at_100_cap':int((g.leader_count==100).sum()),'mean_leaders':float(g.leader_count.mean())}
    for name,data in [('metrics',table),('gains',gains),('coverage',coverage),('per_interface',df),('selection_audit',checks),('leader_ids',leaders)]:
        extension='.csv.gz' if name in ('per_interface','selection_audit','leader_ids') else '.csv';data.to_csv(out/(name+extension),index=False,**({'compression':{'method':'gzip','mtime':0}} if extension.endswith('gz') else {}))
    (out/'audit.json').write_text(json.dumps(status,indent=2)+'\n');report(table,coverage,gains,status,out);figures(table,out)


def report(table,coverage,gains,audit,out):
    names={'iptm':'Shipped iPTM','diverse_strict':'Greedy diversity (strict defined scores)','matched_diverse_strict':'Matched-size iPTM','diverse_zero':'Greedy diversity (explicit cache-zero convention)','matched_diverse_zero':'Matched-size iPTM'}
    lines=['# Train-only greedy diversity shortlists','','All 2,135 Train model inputs and 6,784 scored reference interfaces, with 450 poses each (960,750 distinct poses), were evaluated from the exact #26 snapshot and complete cached directional matrices. No Val or Test data or new inference was used. The greedy order uses shipped iPTM, ascending seed/sample tie-breaking, and the average of the two directional DockQ scores in float64 arithmetic. Retain the first candidate; certify every subsequent pair at a strict similarity <0.23 against all previously retained leaders; stop at 100 or exhaustion. Reference-native DockQ is used only after selection. Prefixes are nested and top-1 picks identical.','','## Undefined directional scores','','A pose with zero predicted 5 Å contacts has undefined DockQ when used as reference. The cache explicitly flags that row and stores 0. The main analysis rejects an uncertifiable candidate when a comparison requiring an undefined direction is encountered (including an undefined comparison with the always-kept first leader). This preserves the original evaluation denominator. The separate zero-row sensitivity follows the legacy cache convention explicitly and reports every visited flagged pair. No missing numerical values were found. There is no #27 contact filter or backfill.','']
    keys=[f'success_ge_{t:.2f}_pct' for t in TS]+['mean_best_dockq']
    def comparison(arm,control,title):
        lines.extend([f'## {title}','','Each cell is control → diversity (gain in percentage points for success, absolute gain for mean DockQ).','','| K | DockQ ≥0.23 | DockQ ≥0.49 | DockQ ≥0.80 | Mean best DockQ |','|---:|---:|---:|---:|---:|'])
        a=table[table.method==arm].set_index('K');b=table[table.method==control].set_index('K')
        for k in KS:
            values=[f'{b.loc[k,c]:.2f}% → {a.loc[k,c]:.2f}% ({a.loc[k,c]-b.loc[k,c]:+.2f})' if c!='mean_best_dockq' else f'{b.loc[k,c]:.4f} → {a.loc[k,c]:.4f} ({a.loc[k,c]-b.loc[k,c]:+.4f})' for c in keys]
            lines.append('| '+' | '.join([str(k),*values])+' |')
        lines.append('')
    comparison('diverse_strict','iptm','Main comparison: plain iPTM vs greedy diversity')
    oracle=table[table.method=='oracle'].iloc[0];lines.extend([f'Full 450-pose oracle: ≥0.23 **{oracle[keys[0]]:.2f}%**, ≥0.49 **{oracle[keys[1]]:.2f}%**, ≥0.80 **{oracle[keys[2]]:.2f}%**, mean best DockQ **{oracle[keys[3]]:.4f}**.',''])
    comparison('diverse_strict','matched_diverse_strict','Matched-size sensitivity: strict')
    comparison('diverse_zero','iptm','Zero-row convention sensitivity: plain iPTM vs diversity')
    comparison('diverse_zero','matched_diverse_zero','Matched-size sensitivity: zero-row convention')
    lines.extend(['## Shortlist coverage','','Fractions and sizes give each scored reference interface equal weight. Plain iPTM reaches every K. The metric tables retain the #26 hierarchical equal-input weighting.','','| Method | K | Reaching K | Mean actual size | Underfilled interfaces |','|---|---:|---:|---:|---:|'])
    for r in coverage[coverage.method.isin(['diverse_strict','diverse_zero'])].to_dict('records'):
        lines.append(f'| {names[r["method"]]} | {r["K"]} | {100*r["fraction_reaching_K"]:.2f}% | {r["average_actual_size"]:.2f} | {r["underfilled_interfaces"]:,} |')
    lines.extend(['','## Coverage and exact checks','',f'Maximum absolute difference from every overlapping #26 per-interface baseline metric: {audit["max_issue26_per_interface_difference"]:.1f}. The two leader lists use the verified model chain pair for each pose in the same reference-chain order for both directions. Equivalent chain-copy changes are recorded in the existing matrix and validated against the scorer. Every retained pair satisfied the exact strict threshold under its stated mask policy. All prefix metrics are monotone and bounded by the oracle. No missing matrix values, coordinates or mappings were encountered.',''])
    for method,stats in audit['comparison_coverage'].items():
        lines.append(f'- {names[method]}: {stats["no_contact_poses"]:,} scored pose–interface rows have no 5 Å contacts, spanning {stats["interfaces_with_no_contact_pose"]:,} interfaces; {stats["no_contact_top1_winners"]:,} original winners have no contacts. {stats["undefined_directional_nonself_scores"]:,} directional non-self scores are flagged. Of {stats["total_pair_comparisons"]:,} pairs visited by the greedy scan, {stats["visited_pairs_with_undefined_direction"]:,} had a flagged direction, with {stats["unresolved_candidate_rejections"]:,} unresolved candidate rejections; {stats["interfaces_at_100_cap"]:,} interfaces reached the cap.')
    lines.extend(['','See `reference_validation.json` for the independent OST comparison and `audit.json` for timing and unresolved counts. `leader_ids.csv.gz` preserves all selected pose identities. Mean best DockQ and success rates are **best within shortlist**, with no native-reference information used for selecting leaders.'])
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def figures(table,out):
    metrics=[(f'success_ge_{t:.2f}_pct',f'Success · DockQ ≥ {t:.2f}',True) for t in TS]+[('mean_best_dockq','Mean best DockQ',False)]
    style=[('iptm','Shipped iPTM','#216A9B'),('diverse_strict','Greedy diversity','#2A8874')]
    for scenario,name in [('diverse_strict','diversity_shortlists'),('diverse_zero','diversity_zero_convention')]:
        fig,axes=plt.subplots(2,2,figsize=(10.2,7.1));x=np.arange(len(KS))
        for ax,(key,title,pct) in zip(axes.flat,metrics):
            for method,label,color in [('iptm','Shipped iPTM','#216A9B'),(scenario,'Greedy diversity','#2A8874')]:
                d=table[table.method==method].set_index('K').loc[list(KS)];ax.plot(x,d[key],'-o',lw=2,ms=5,color=color,label=label)
            oracle=float(table[table.method=='oracle'][key].iloc[0]);ax.axhline(oracle,ls='--',lw=1.5,color='#777777',label='450-pose oracle');ax.set_title(title,loc='left',fontweight='bold',fontsize=12);ax.set_xticks(x,KS);ax.set_xlabel('Shortlist size K');ax.grid(axis='y',alpha=.23);ax.spines[['top','right']].set_visible(False)
            if pct:ax.yaxis.set_major_formatter(PercentFormatter(100))
        handles,labels=axes.flat[0].get_legend_handles_labels();fig.suptitle('Train greedy diversity shortlists'+(' · zero-row sensitivity' if scenario=='diverse_zero' else ''),fontsize=16,fontweight='bold',y=.985);fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.93),ncol=3,frameon=False);fig.subplots_adjust(left=.095,right=.98,top=.82,bottom=.10,wspace=.24,hspace=.38);fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)


def run(root,original,baseline,out,benchmark):
    synthetic();out.mkdir(parents=True,exist_ok=True);assert (out/'reference_validation.json').exists()
    index=json.loads((root/'plan_index.json').read_text());entries=[e for e in index['inputs'] if e['split']=='train'];assert len(entries)==2135 and sum(e['interfaces'] for e in entries)==6784
    if benchmark:
        sample=random.Random(20261228).sample(entries,benchmark);start=time.monotonic();n=0
        for e in sample:r,a,l=evaluate_input(root,e);n+=len(a)//2
        elapsed=time.monotonic()-start;timing={'sample_inputs':benchmark,'sample_interfaces':n,'sample_seconds':elapsed,'estimated_full_seconds':elapsed*2135/benchmark};(out/'timing.json').write_text(json.dumps(timing,indent=2)+'\n');print(timing,flush=True);return
    validate_snapshot(root,original);timing=json.loads((out/'timing.json').read_text());rows=[];checks=[];leaders=[];start=time.monotonic();peak=0.;minimum=float('inf')
    for j,e in enumerate(entries,1):
        r,a,l=evaluate_input(root,e);rows.extend(r);checks.extend(a);leaders.extend(l)
        if j%50==0 or j==len(entries):
            ram,host=safety();peak=max(peak,ram);minimum=min(minimum,host);print(f'{j}/{len(entries)} inputs; elapsed {time.monotonic()-start:.1f}s; RAM {ram:.1f} GB',flush=True)
    timing.update(actual_evaluation_seconds=time.monotonic()-start,peak_account_ram_gb=peak,min_host_available_ram_gb=minimum)
    assert len(rows)==6784*5;summarize(pd.DataFrame(rows),checks,leaders,baseline,out,timing)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('original',type=Path);p.add_argument('baseline',type=Path);p.add_argument('out',type=Path);p.add_argument('--benchmark',type=int,default=0);a=p.parse_args();run(a.root,a.original,a.baseline,a.out,a.benchmark)
