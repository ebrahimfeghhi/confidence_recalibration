"""Full Train 15-seed shipped iPTM shortlist evaluation, CPU only."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

KS=(1,5,10,15)
THRESHOLDS=(.23,.49,.80)
SEEDS=tuple(range(500000,500015))
GRID={(s,p) for s in SEEDS for p in range(30)}
INTERFACE=['input_id','instance','ref_chain1','ref_chain2']


def ranked_metrics(group):
    """One deterministic ranking. DockQ is inspected only after ranking."""
    ranked=group.sort_values(['iptm_num','seed','sample_id'],ascending=[False,True,True],kind='stable')
    values=ranked['dockq_num'].to_numpy(dtype=float)
    best=np.maximum.accumulate(values)
    result={f'best_{k}':float(best[k-1]) for k in KS}
    result['best_oracle']=float(best[-1])
    for t in THRESHOLDS:
        tag=f'{t:.2f}'
        for k in (*KS,'oracle'):
            result[f'success_{tag}_{k}']=int(result[f'best_{k}']>=t)
    assert all(result[f'best_{i}']<=result[f'best_{j}'] for i,j in zip(KS,KS[1:]))
    assert result['best_15']<=result['best_oracle']
    return result


def weight(metrics):
    table=metrics.set_index(INTERFACE)
    # Same convention as ground_truth_itm/verify_and_summarize.py: interface -> reference -> input.
    by_reference=table.groupby(level=INTERFACE[:2]).mean()
    by_input=by_reference.groupby(level='input_id').mean()
    return by_input.mean().to_dict(),table.mean().to_dict(),len(by_input),len(by_reference)


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def audit_and_rank(snapshot,metadata,inventory):
    meta=json.loads(metadata.read_text());assert sha(inventory)==meta['inventory_sha256']
    with gzip.open(snapshot,'rb') as source:assert hashlib.file_digest(source,'sha256').hexdigest()==meta['snapshot_sha256_uncompressed_csv']
    inv=json.loads(inventory.read_text());train={k:v for k,v in inv['inputs'].items() if inv['split_by_input'][k]=='train'}
    dtype={k:str for k in ('ref_chain1','ref_chain2','model_chain1','model_chain2','dockq','iptm','mapping_method')}
    data=pd.read_csv(snapshot,compression='gzip',keep_default_na=False,dtype=dtype)
    assert set(data.split)=={'train'} and len(data)==meta['train_rows'] and set(data.input_id)==set(train)
    def parse_score(value):
        try:return float(value)
        except ValueError:return np.nan
    data['dockq_num']=data.dockq.map(parse_score);data['iptm_num']=data.iptm.map(parse_score)
    stats=Counter();excluded=[];metrics=[];missing_inputs=[];all_refs=set();scored_refs=set();missing_pose_ids=0
    for i,(input_id,rows) in enumerate(data.groupby('input_id',sort=True),1):
        plan=train[input_id];expected={}
        for instance in plan['instances']:
            native={tuple(sorted(pair)) for pair in inv['native'][instance]}
            for pair in inv['chains'][instance]:
                k=(instance,*sorted(pair));expected[k]=tuple(sorted(pair)) in native
        all_refs.update((input_id,x) for x in plan['instances'])
        actual_grid=set(zip(rows.seed,rows.sample_id));stats['distinct_predictions']+=len(actual_grid)
        if actual_grid!=GRID:
            missing_pose_ids+=len(GRID-actual_grid);missing_inputs.append(input_id)
        stats['interfaces_expected']+=len(expected)
        stats['native_interfaces_expected']+=sum(expected.values())
        groups={key:group for key,group in rows.groupby(['instance','ref_chain1','ref_chain2'],sort=False)}
        if set(groups)!=set(expected):
            stats['unexpected_interface_groups']+=len(set(groups)-set(expected));stats['missing_interface_groups']+=len(set(expected)-set(groups))
        # Validate the global reference-to-model assignments for every pose and reference.
        forward=defaultdict(dict);reverse=defaultdict(dict);bad_pose_refs=set();bad_interfaces=defaultdict(set)
        for row in rows.itertuples(index=False):
            key=(row.instance,row.ref_chain1,row.ref_chain2);pose_key=(row.instance,int(row.seed),int(row.sample_id))
            if key not in expected:continue
            if not expected[key]:
                if row.status!='no_native_contact' or any((row.dockq,row.iptm,row.model_chain1,row.model_chain2,row.mapping_method)):
                    bad_interfaces[key].add('unexpected nonnative score')
                continue
            if row.status!='scored' or not np.isfinite(row.dockq_num) or not np.isfinite(row.iptm_num) or not 0<=row.dockq_num<=1 or not 0<=row.iptm_num<=1:
                stats['missing_or_invalid_native_score_rows']+=1;bad_interfaces[key].add('missing or invalid native score');continue
            method=row.mapping_method
            if not method:stats['blank_mapping_method_rows']+=1
            else:stats[f'mapping_method_{method}']+=1
            if plan['equivalent_chains'] and method!='max_total_dockq':
                stats['equivalent_chain_provenance_errors']+=1;bad_interfaces[key].add('equivalent chain mapping provenance')
            ref=(row.ref_chain1,row.ref_chain2);mapped=(row.model_chain1,row.model_chain2)
            allowed=plan['allowed_chains'][row.instance]
            if len(set(mapped))!=2 or not all(mapped) or any(m not in allowed.get(r,[]) for r,m in zip(ref,mapped)):
                bad_pose_refs.add(pose_key);continue
            fwd,rev=forward[pose_key],reverse[pose_key]
            for r,m in zip(ref,mapped):
                if (r in fwd and fwd[r]!=m) or (m in rev and rev[m]!=r):bad_pose_refs.add(pose_key)
                fwd[r]=m;rev[m]=r
        stats['conflicting_pose_reference_mappings']+=len(bad_pose_refs)
        bad_refs={key[0] for key in bad_pose_refs}
        for key,native in expected.items():
            group=groups.get(key)
            if group is None:
                excluded.append({'input_id':input_id,'interface':key,'reasons':['missing entire interface']});continue
            observed=set(zip(group.seed,group.sample_id));duplicates=len(group)-len(observed);stats['duplicate_pose_interface_rows']+=duplicates
            stats['missing_pose_interface_rows']+=len(GRID-observed)
            if not native:
                stats['noncontact_interfaces']+=1;stats['noncontact_rows']+=len(group)
                if observed!=GRID or duplicates or bad_interfaces[key]:
                    raise RuntimeError(f'Invalid no-native-contact row grid for {input_id}, {key}')
                continue
            reasons=set(bad_interfaces[key])
            if observed!=GRID or duplicates or len(group)!=450:reasons.add('incomplete or duplicate pose grid')
            if key[0] in bad_refs:reasons.add('ambiguous reference mapping in one or more poses')
            if reasons:
                excluded.append({'input_id':input_id,'interface':key,'reasons':sorted(reasons)});continue
            stats['scored_interfaces']+=1;stats['scored_rows']+=len(group);scored_refs.add((input_id,key[0]))
            metrics.append({'input_id':input_id,'instance':key[0],'ref_chain1':key[1],'ref_chain2':key[2],**ranked_metrics(group)})
        if i%500==0:print(f'Audited {i}/{len(train)} inputs',flush=True)
    if missing_inputs or stats['unexpected_interface_groups']:
        raise RuntimeError(f'Input grids or unexpected interfaces detected: {missing_inputs[:5]}')
    stats.update(train_inputs=len(train),all_reference_instances=len(all_refs),scored_reference_instances=len(scored_refs),
                 missing_distinct_predictions=missing_pose_ids,inputs_without_complete_prediction_grid=len(missing_inputs),
                 excluded_native_interfaces=len(excluded),total_csv_rows=len(data),
                 expected_predictions=len(train)*len(GRID),inputs_with_450_predictions=len(train)-len(missing_inputs))
    df=pd.DataFrame(metrics);primary,interface_only,ninputs,nrefs=weight(df)
    stats['scored_inputs']=ninputs;stats['scored_reference_instances']=nrefs;stats['inputs_without_scored_interfaces']=len(train)-ninputs
    stats['expected_noncontact_interfaces']=stats['interfaces_expected']-stats['native_interfaces_expected']
    for key in ('missing_or_invalid_native_score_rows','equivalent_chain_provenance_errors','unexpected_interface_groups','missing_interface_groups'):
        stats.setdefault(key,0)
    if len(df)!=stats['native_interfaces_expected']-len(excluded):raise RuntimeError('Scored-interface coverage differs from inventory')
    return meta,dict(stats),excluded,df,primary,interface_only


def table(metrics):
    return pd.DataFrame([{'K':k,**{f'success_dockq_ge_{t:.2f}_pct':100*metrics[f'success_{t:.2f}_{k}'] for t in THRESHOLDS},'mean_best_dockq':metrics[f'best_{k}']} for k in (*KS,'oracle')])


def figures(table,stats,dest):
    x=np.array(KS);top=table.iloc[:4];oracle=table.iloc[4]
    colors=['#216A9B','#2A8874','#BD7234'];fig,axes=plt.subplots(2,1,figsize=(7.5,8.8),gridspec_kw={'height_ratios':[1.3,1]})
    fig.patch.set_facecolor('white')
    ax=axes[0]
    for t,c in zip(THRESHOLDS,colors):
        key=f'success_dockq_ge_{t:.2f}_pct';ax.plot(x,top[key],'-o',color=c,lw=2.5,ms=6,label=f'DockQ ≥ {t:.2f}');ax.axhline(oracle[key],color=c,ls='--',lw=1.5,alpha=.85)
    ax.set_title('a   Success@K',loc='left',fontsize=15,fontweight='bold',pad=10)
    ax.set_ylabel('Success (%)',fontsize=12);ax.set_ylim(0,105);ax.yaxis.set_major_formatter(PercentFormatter(100));ax.set_yticks([0,20,40,60,80,100])
    handles=[Line2D([0],[0],color=c,marker='o',lw=2,label=f'≥ {t:.2f}') for t,c in zip(THRESHOLDS,colors)]
    leg=ax.legend(handles=handles,loc='lower right',title='DockQ threshold',frameon=False,ncol=1,fontsize=10,title_fontsize=10);ax.add_artist(leg)
    styles=[Line2D([0],[0],color='#4D555C',lw=2,label='iPTM shortlist'),Line2D([0],[0],color='#4D555C',lw=1.5,ls='--',label='450-pose oracle')]
    ax.legend(handles=styles,loc='lower left',frameon=False,fontsize=10)
    bx=axes[1];bx.plot(x,top.mean_best_dockq,'-o',color='#344D70',lw=2.5,ms=6,label='Best DockQ in shortlist');bx.axhline(oracle.mean_best_dockq,ls='--',color='#344D70',lw=1.5,label='Best of all 450')
    bx.set_title('b   Mean best DockQ',loc='left',fontsize=15,fontweight='bold',pad=10);bx.set_ylabel('Mean DockQ',fontsize=12)
    bottom=max(0,float(top.mean_best_dockq.min())-.065);upper=min(1,float(oracle.mean_best_dockq)+.065);bx.set_ylim(bottom,upper)
    for k,y in zip(x,top.mean_best_dockq):bx.annotate(f'{y:.3f}',(k,y),xytext=(0,9),textcoords='offset points',ha='center',fontsize=10,color='#344D70')
    bx.annotate(f'Oracle {oracle.mean_best_dockq:.3f}',(15,oracle.mean_best_dockq),xytext=(-3,8),textcoords='offset points',ha='right',fontsize=10,color='#344D70')
    for a in axes:
        a.set_xticks(x);a.set_xlim(.4,15.6);a.set_xlabel('Top K poses ranked by shipped iPTM',fontsize=12);a.tick_params(labelsize=10);a.grid(axis='y',alpha=.20,lw=.7);a.spines[['top','right']].set_visible(False)
    fig.suptitle('Shipped Protenix v2 shortlist performance',fontsize=17,fontweight='bold',y=.985)
    fig.text(.5,.944,f'SAbDab2 Train · {stats["scored_inputs"]:,} scored inputs · {stats["scored_interfaces"]:,} interfaces · 450 poses per input',ha='center',fontsize=10,color='#555E65')
    fig.text(.5,.012,'Best DockQ among the K highest-iPTM poses · equal model-input weighting',ha='center',fontsize=10,color='#555E65')
    fig.tight_layout(rect=[.04,.045,.99,.925],h_pad=2.2);fig.savefig(dest/'train_shortlist_performance.png',dpi=210,bbox_inches='tight');fig.savefig(dest/'train_shortlist_performance.pdf',bbox_inches='tight');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('snapshot',type=Path);p.add_argument('metadata',type=Path);p.add_argument('inventory',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    meta,stats,excluded,per_interface,primary,secondary=audit_and_rank(a.snapshot,a.metadata,a.inventory)
    primary_table=table(primary);secondary_table=table(secondary)
    for result in (primary_table,secondary_table):
        numeric=result.iloc[:,1:].to_numpy(float);assert np.all(np.diff(numeric,axis=0)>=-1e-12)
        assert np.all(numeric[:4]<=numeric[4]+1e-12)
    primary_table.to_csv(a.output/'shortlist_metrics.csv',index=False);secondary_table.to_csv(a.output/'interface_weighted_sensitivity.csv',index=False)
    per_interface.to_csv(a.output/'interface_metrics.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    gains=[]
    for i,j in zip(range(3),range(1,4)):
        row={'from_K':KS[i],'to_K':KS[j]}
        for t in THRESHOLDS:row[f'success_dockq_ge_{t:.2f}_pp']=float(primary_table.iloc[j][f'success_dockq_ge_{t:.2f}_pct']-primary_table.iloc[i][f'success_dockq_ge_{t:.2f}_pct'])
        row['mean_best_dockq_gain']=float(primary_table.iloc[j]['mean_best_dockq']-primary_table.iloc[i]['mean_best_dockq']);gains.append(row)
    pd.DataFrame(gains).to_csv(a.output/'shortlist_gains.csv',index=False)
    meta.pop('source_inode',None)
    out={'snapshot':meta,'coverage':stats,'exclusions':excluded,'weighting':'interface within reference, reference within input, equal distinct model input; interface-only sensitivity also provided','thresholds_inclusive':list(THRESHOLDS),'prefixes':list(KS),'monotonicity_and_oracle_checks':'passed','gains':gains}
    (a.output/'coverage.json').write_text(json.dumps(out,indent=2)+'\n');figures(primary_table,stats,a.output)
    print(json.dumps(stats,indent=2));print(primary_table.to_string(index=False));print(secondary_table.to_string(index=False));print(pd.DataFrame(gains).to_string(index=False))

if __name__=='__main__':main()
