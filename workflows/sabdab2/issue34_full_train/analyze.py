"""Frozen grouped five-fold Ridge comparisons and raw feature audit for issue 34."""
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from extract import (F, BANK, OUT, SNAPSHOT, TRAIN_HASH, GEOM, AGR, SEEDS, SAMPLES,
                     sha, load_plan, output_valid, atomic_json)

KEY = ['input_id', 'instance', 'ref_chain1', 'ref_chain2']
BASE = ['shipped_iptm', 'initial_contacts_5A', 'initial_interface_residues_10A', 'density']
STATIC = ['interface_residues_5A', 'contacts_10A', 'clashes_2A', 'min_interchain_distance_A']
AGREEMENT = ['all_agreement', 'within_seed_agreement', 'max_agreement', 'top10_mean_agreement',
             'agreement_std', 'support_other_seeds_70']
CONFIDENCE = ['seed_mean_iptm', 'seed_std_iptm']
MODELS = {
    'iptm': [], 'ridge3': BASE[:3], 'ridge4': BASE,
    'ridge4_all': BASE + AGREEMENT[:1], 'ridge4_within': BASE + AGREEMENT[1:2],
    'ridge4_both': BASE + AGREEMENT[:2],
    'ridge4_max': BASE+['max_agreement'],
    'ridge4_top10': BASE+['top10_mean_agreement'],
    'ridge4_agreement_sd': BASE+['agreement_std'],
    'ridge4_seed_support': BASE+['support_other_seeds_70'],
    'ridge4_top10_support': BASE+['top10_mean_agreement','support_other_seeds_70'],
    'ridge4_residues5': BASE+['interface_residues_5A'],
    'ridge4_contacts10': BASE+['contacts_10A'],
    'ridge4_clashes': BASE+['clashes_2A'],
    'ridge4_min_distance': BASE+['min_interchain_distance_A'],
    'ridge4_geometry': BASE+STATIC,
    'ridge4_seed_mean': BASE+['seed_mean_iptm'],
    'ridge4_seed_sd': BASE+['seed_std_iptm'],
    'ridge4_seed_confidence': BASE+CONFIDENCE,
    'ridge4_all_agreement_features': BASE+AGREEMENT,
    'ridge4_all_features': BASE+STATIC+AGREEMENT+CONFIDENCE,
}
FEATURES = BASE+STATIC+AGREEMENT+CONFIDENCE
KS = (1,5,10)
THRESHOLDS = (.23,.49,.80)
METRICS = [f'best_{k}' for k in KS] + [f'success_{t:.2f}_{k}' for t in THRESHOLDS for k in KS]
PILOT = F/'training_ready/bioemu2-native-pilot33'


def merged_groups(input_ids):
    group_path = F/'training_ready/validation_draft/build.py'
    spec = importlib.util.spec_from_file_location('validation_build', group_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    instances = F/'msa_only_jobs/instances.csv'
    rows = [r for r in csv.DictReader(instances.open()) if r['split']=='train' and int(r['tokens_nominal'])<=2000]
    groups = mod.group_examples(rows)
    lookup = {}
    for group in groups:
        clusters = sorted({r['ab_ag_cluster'] for r in group}, key=lambda x: (int(x) if x.isdigit() else float('inf'), x))
        name = 'merged:'+','.join(clusters)
        for row in group:
            ident = row['input_id']
            assert ident not in lookup or lookup[ident] == name
            lookup[ident] = name
    selected = {i:lookup[i] for i in input_ids}
    manifest = json.loads((PILOT/'manifest.json').read_text())
    assert all(selected[e['input_id']] == e['merged_group'] for e in manifest['inputs'])
    # Largest groups distributed greedily to balance number of model inputs.
    sizes = Counter(selected.values())
    loads = [0]*5
    assignment = {}
    for group,size in sorted(sizes.items(), key=lambda entry: (-entry[1],entry[0])):
        fold = min(range(5), key=lambda i: (loads[i],i))
        assignment[group] = fold
        loads[fold] += size
    table = pd.DataFrame([dict(input_id=i, merged_group=selected[i], fold=assignment[selected[i]],
                               pilot_group=selected[i] in {e['merged_group'] for e in manifest['inputs']})
                          for i in sorted(input_ids)])
    assert len(table)==2135 and table.groupby('merged_group').fold.nunique().max()==1
    table.to_csv(OUT/'fold_assignments.csv',index=False)
    return table, dict(group_builder_sha256=sha(group_path),instances_sha256=sha(instances),
                       groups=len(sizes),max_group_inputs=max(sizes.values()),fold_input_counts=loads)


def verify_pilot():
    data = pd.read_csv(PILOT/'analysis/displacement_metrics/pose_displacement_metrics.csv.gz')
    old = pd.read_csv(PILOT/'analysis/issue34-pilot-agreement/pilot_features.csv.gz')
    n, mismatches, all_heavy_mismatches = 0,0,0
    for ident, g in data.groupby('input_id'):
        g = g.sort_values(['seed','sample'])
        h = old[old.input_id==ident].sort_values(['seed','sample'])
        with np.load(OUT/'shards'/f'{ident}.npz',allow_pickle=False) as z:
            at = np.flatnonzero((z['interfaces']==g[KEY[1:]].iloc[0].to_numpy()).all(1))
            assert len(at)==1
            i=int(at[0])
            assert z['model_chain_pairs'][i].tolist()==g[['model_chain1','model_chain2']].values.tolist()
            assert np.array_equal(z['native_dockq'][i],g.native_dockq.to_numpy())
            assert np.allclose(z['shipped_iptm'][i],g.shipped_iptm.to_numpy(),rtol=0,atol=1e-12)
            geom=z['geometry'][i]; agr=z['agreement'][i]
            target=g[['initial_contacts_5A','initial_interface_residues_10A']].to_numpy()
            mismatches+=int(np.any(geom[:,[0,3]]!=target,axis=1).sum())
            all_heavy_mismatches+=int(np.any(geom[:,[6,9]]!=target,axis=1).sum())
            assert np.allclose(agr[:,:4],h[['all_agreement','all_valid_neighbors','within_seed_agreement','within_seed_valid_neighbors']].to_numpy(),rtol=0,atol=1e-12,equal_nan=True)
            n+=len(g)
    assert n==22500 and mismatches==0
    return dict(pilot_rows=n,pilot_C_R_mismatches=mismatches,all_heavy_C_R_differences=all_heavy_mismatches)


def read_features():
    start=time.monotonic()
    index=json.loads((BANK/'plan_index.json').read_text())
    entries=sorted([e for e in index['inputs'] if e['split']=='train'],key=lambda e:e['input_id'])
    fold_table, audit=merged_groups([e['input_id'] for e in entries])
    audit.update(verify_pilot())
    shape=(6784,450)
    raw=np.empty((*shape,len(FEATURES)),dtype=np.float64)
    dockq=np.empty(shape,dtype=np.float64)
    pair1=np.empty(shape,dtype='U4')
    pair2=np.empty(shape,dtype='U4')
    key_rows=[]
    no_neighbors=Counter()
    atom_policies=Counter()
    i=0
    for e in entries:
        ident=e['input_id']; path=OUT/'shards'/f'{ident}.npz'
        assert output_valid(path,e)
        with np.load(path,allow_pickle=False) as z:
            keys=z['interfaces']
            assert keys.tolist()==sorted(keys.tolist())
            num=len(keys); sl=slice(i,i+num)
            key_rows.extend([dict(zip(KEY,[ident,*map(str,key)])) for key in keys])
            assert z['geometry_names'].tolist()==GEOM and z['agreement_names'].tolist()==AGR
            assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
            g=z['geometry']; a=z['agreement']; conf=z['confidence']
            features={name:g[:,:,j] for j,name in enumerate(GEOM)}
            features.update({name:a[:,:,j] for j,name in enumerate(AGR)})
            features.update(shipped_iptm=z['shipped_iptm'],density=g[:,:,0]/np.maximum(g[:,:,3],1),
                            seed_mean_iptm=conf[:,:,0],seed_std_iptm=conf[:,:,1])
            # Support is undefined only if no other seed has a valid comparison; keep raw zero & denominator in cache.
            features['support_other_seeds_70']=np.where(features['valid_other_neighbor_seeds']>0,
                                                       features['support_other_seeds_70'],np.nan)
            for j,name in enumerate(FEATURES):
                raw[sl,:,j]=features[name]
                no_neighbors[name]+=int((~np.isfinite(features[name])).sum())
            dockq[sl]=z['native_dockq']
            pairs=z['model_chain_pairs']
            pair1[sl]=pairs[:,:,0];pair2[sl]=pairs[:,:,1]
            atom_policies.update(z['atom_policy'].tolist())
            i+=num
    assert i==6784 and np.isfinite(dockq).all()
    meta=pd.DataFrame(key_rows).merge(fold_table,on='input_id',validate='many_to_one')
    assert len(meta)==6784 and not meta.duplicated(KEY).any()
    # Independent verification against the frozen issue #26 score snapshot.
    columns=['split',*KEY,'seed','sample_id','model_chain1','model_chain2','dockq','iptm','status','mapping_method']
    score=pd.read_csv(SNAPSHOT,usecols=columns,keep_default_na=False,dtype={c:str for c in KEY+['model_chain1','model_chain2']})
    assert len(score)==3365100 and set(score.split)=={'train'}
    score=score[score.status=='scored'].sort_values(KEY+['seed','sample_id'],kind='stable')
    assert len(score)==3052800 and not score.duplicated(KEY+['seed','sample_id']).any()
    assert score[KEY].iloc[::450].values.tolist()==meta[KEY].values.tolist()
    assert np.array_equal(score.seed.to_numpy(),np.tile(SEEDS,6784))
    assert np.array_equal(score.sample_id.to_numpy(),np.tile(SAMPLES,6784))
    assert np.array_equal(score.model_chain1.to_numpy(str),pair1.ravel())
    assert np.array_equal(score.model_chain2.to_numpy(str),pair2.ravel())
    assert np.allclose(pd.to_numeric(score.dockq).to_numpy(),dockq.ravel(),rtol=0,atol=1e-12)
    assert np.allclose(pd.to_numeric(score.iptm).to_numpy(),raw[:,:,0].ravel(),rtol=0,atol=1e-12)
    inventory=json.loads((F/'train_pose15/inventory_train_val.json').read_text())
    blank=score[score.mapping_method=='']
    blank_equivalent=int(blank.input_id.map(lambda ident:bool(inventory['inputs'][ident]['equivalent_chains'])).sum())
    audit.update(mapping_methods={str(k):int(v) for k,v in score.mapping_method.value_counts().items()},
                 missing_mapping_method_inputs=int(blank.input_id.nunique()),
                 missing_mapping_method_equivalent_rows=blank_equivalent,
                 missing_feature_rows=dict(no_neighbors),atom_policies=dict(atom_policies),interfaces=i,
                 distinct_poses=2135*450,pose_interface_rows=i*450,source_sha256=TRAIN_HASH,
                 feature_cache_seconds=time.monotonic()-start)
    meta.to_csv(OUT/'interface_index.csv',index=False)
    atomic_json(OUT/'coverage_audit.json',audit)
    print(json.dumps(audit,indent=2),flush=True)
    return raw,dockq,meta,audit


def ranks(values, eligible):
    valid=eligible & np.isfinite(values)
    ranked=rankdata(np.where(valid,values,np.nan),axis=1,method='average',nan_policy='omit')-1
    cnt=valid.sum(axis=1,keepdims=True)
    out=np.full(values.shape,.5)
    np.divide(ranked,cnt-1,out=out,where=valid&(cnt>1))
    return out


def interface_weights(meta, eligible):
    # Training input/reference/interface weighting on eligible candidates. Empty interfaces have no training rows.
    n=eligible.sum(1)
    active=meta.loc[n>0,KEY].copy()
    refs=active[['input_id','instance']].drop_duplicates().groupby('input_id').size()
    n_interfaces=active.groupby(['input_id','instance']).size()
    w=np.zeros(len(meta))
    for i,row in active.iterrows():
        w[i]=1./refs[row.input_id]/n_interfaces[row.input_id,row.instance]/n[i]
    return w


def picks_for(score, dockq, iptm, eligible):
    # Stable tie-breaking by decreasing score, decreasing iPTM, increasing seed/sample.
    tie=np.broadcast_to(np.arange(450),score.shape)
    score=np.where(eligible,score,-np.inf)
    iptm=np.where(eligible,iptm,-np.inf)
    order=np.lexsort((tie,-iptm,-score),axis=1)
    sorted_dq=np.take_along_axis(np.where(eligible,dockq,0.),order,axis=1)
    out={}
    n=eligible.sum(1)
    out['winner_pose']=np.where(n>0,order[:,0],-1)
    out['winner_seed']=np.where(n>0,SEEDS[order[:,0]],-1)
    out['winner_sample']=np.where(n>0,SAMPLES[order[:,0]],-1)
    out['candidate_count']=n
    for k in KS:
        out[f'best_{k}']=sorted_dq[:,:k].max(1)
        for t in THRESHOLDS:
            out[f'success_{t:.2f}_{k}']=(out[f'best_{k}']>=t).astype(np.int8)
    return pd.DataFrame(out)


def fit_scope(raw,dockq,meta,scope,eligible):
    t0=time.monotonic()
    ranked=np.stack([ranks(raw[:,:,j],eligible) for j in range(len(FEATURES))],axis=-1)
    target=ranks(dockq,eligible)
    weights=interface_weights(meta,eligible)
    folds=meta.fold.to_numpy()
    fold_data=[]
    for fold in range(5):
        train=folds!=fold
        test=~train
        mask=eligible[train]
        x=ranked[train][mask]
        y=target[train][mask]
        w=np.broadcast_to(weights[train,None],mask.shape)[mask].copy()
        w/=w.mean()
        test_x=ranked[test].reshape(-1,len(FEATURES))
        fold_data.append((test,x,y,w,test_x))
    del ranked
    model_scores=[]
    coefficients=[]
    for model, features in MODELS.items():
        start=time.monotonic()
        if not features:
            scores=raw[:,:,0]
        else:
            scores=np.full(dockq.shape,np.nan)
            inds=[FEATURES.index(name) for name in features]
            for fold,(test,x,y,w,test_x) in enumerate(fold_data):
                fit=Ridge(alpha=10,fit_intercept=True,solver='cholesky').fit(x[:,inds],y,sample_weight=w)
                scores[test]=fit.predict(test_x[:,inds]).reshape(-1,450)
                coefficients.extend([dict(scope=scope,method=model,fold=fold,feature=f,coefficient=float(c),intercept=float(fit.intercept_)) for f,c in zip(features,fit.coef_,strict=True)])
            assert np.isfinite(scores).all()
        selected=picks_for(scores,dockq,raw[:,:,0],eligible)
        # Use true raw score for each winner to allow exact reconstruction.
        ix=selected.winner_pose.to_numpy()
        selected['winner_score']=np.where(ix>=0,scores[np.arange(len(ix)),np.maximum(ix,0)],np.nan)
        model_scores.append(pd.concat([meta,selected],axis=1).assign(scope=scope,method=model))
        print(f'{scope} {model}: {time.monotonic()-start:.1f}s',flush=True)
    picks=pd.concat(model_scores,ignore_index=True)
    print(f'{scope} finished in {time.monotonic()-t0:.1f}s',flush=True)
    return picks,pd.DataFrame(coefficients)


def summarize(picks):
    summary=[]; changes=[]; rng=np.random.default_rng(20261219)
    for scope, table in picks.groupby('scope',sort=False):
        # Verify the hierarchy exactly as #26.
        for population, part in [('all_train',table),('outside_pilot_groups',table[~table.pilot_group])]:
            refs=part.groupby(['method','input_id','merged_group','instance'],sort=True)[METRICS].mean()
            inp=refs.groupby(level=['method','input_id','merged_group']).mean().reset_index()
            group_means=inp.groupby(['method','merged_group'])[METRICS].mean()
            grouped=inp.groupby(['method','merged_group'])[METRICS].sum()
            by={m:g.set_index('input_id').sort_index() for m,g in inp.groupby('method')}
            by_if={m:g.set_index(KEY).sort_index() for m,g in part.groupby('method')}
            group_counts=inp[inp.method=='iptm'].groupby('merged_group').size().sort_index()
            group_names=group_counts.index
            n=len(group_names)
            draws=rng.multinomial(n,np.full(n,1/n),size=4000)
            denominator=draws@group_counts.to_numpy()
            for model,g in by.items():
                row=dict(scope=scope,population=population,method=model,inputs=len(g),groups=n,
                         interfaces=len(by_if[model]),empty_interfaces=int((by_if[model].candidate_count==0).sum()))
                row.update(g[METRICS].mean().to_dict())
                row.update({f'equal_group_{k}':float(v) for k,v in group_means.loc[model].mean().items()})
                summary.append(row)
            comparisons=[(m,b) for m in MODELS for b in ('iptm','ridge3','ridge4')
                         if m!=b and (m not in ('iptm','ridge3','ridge4') or
                                     (m,b) in (('ridge3','iptm'),('ridge4','iptm'),('ridge4','ridge3')))]
            comparisons.append(('ridge4_both','ridge4_all'))
            for model,baseline in comparisons:
                a,b=by[model],by[baseline]
                assert a.index.equals(b.index) and a.merged_group.equals(b.merged_group)
                d=a[METRICS]-b[METRICS]
                group_delta=(grouped.loc[model]-grouped.loc[baseline]).reindex(group_names).to_numpy()
                boot=(draws@group_delta)/denominator[:,None]
                ci=np.quantile(boot,[.025,.975],axis=0)
                ai,bi=by_if[model],by_if[baseline]
                assert ai.index.equals(bi.index)
                di=ai[METRICS]-bi[METRICS]
                # Interface-level event counts plus hierarchical equal-input gain/loss rates.
                for j,col in enumerate(METRICS):
                    rec=dict(scope=scope,population=population,method=model,baseline=baseline,metric=col,
                             change=float(d[col].mean()),ci_low=float(ci[0,j]),ci_high=float(ci[1,j]))
                    if col.startswith('success_'):
                        ev=di[col].reset_index()
                        ev['rescued']=ev[col]>0;ev['lost']=ev[col]<0
                        evt=ev.groupby(['input_id','instance'])[['rescued','lost']].mean().groupby(level=0).mean()
                        rec.update(rescues=int(ev.rescued.sum()),losses=int(ev.lost.sum()),
                                   weighted_rescues=float(evt.rescued.mean()),weighted_losses=float(evt.lost.mean()))
                    changes.append(rec)
    return pd.DataFrame(summary),pd.DataFrame(changes)


def main():
    start=time.monotonic()
    raw,dockq,meta,audit=read_features()
    all_eligible=np.ones(dockq.shape,dtype=bool)
    old=pd.read_csv(Path.home()/'iptm-shortlists-issue26/workflows/sabdab2/train_shortlists/interface_metrics.csv.gz',
                    keep_default_na=False,dtype={k:str for k in KEY}).set_index(KEY).sort_index()
    base=pd.concat([meta,picks_for(raw[:,:,0],dockq,raw[:,:,0],all_eligible)],axis=1).set_index(KEY).sort_index()
    assert base.index.tolist()==old.index.tolist()
    diff=float(np.max(np.abs(base[METRICS].to_numpy(float)-old[METRICS].to_numpy(float))))
    assert diff<1e-12
    audit['maximum_prior_baseline_difference']=diff
    atomic_json(OUT/'coverage_audit.json',audit)
    all_picks,all_coefs=fit_scope(raw,dockq,meta,'all_450',all_eligible)
    filtered,filtered_coefs=fit_scope(raw,dockq,meta,'contacts_gt_zero',raw[:,:,1]>0)
    picks=pd.concat([all_picks,filtered],ignore_index=True)
    picks.to_csv(OUT/'per_interface_picks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pd.concat([all_coefs,filtered_coefs],ignore_index=True).to_csv(OUT/'coefficients.csv',index=False)
    # Group and fold breakdown to expose the dominant 837-input merged group.
    grouped_inputs=(picks.groupby(['scope','method','fold','merged_group','input_id','instance'])[METRICS].mean()
                    .groupby(level=[0,1,2,3,4]).mean().reset_index())
    group_metrics=grouped_inputs.groupby(['scope','method','fold','merged_group'])[METRICS].mean().reset_index()
    group_metrics['inputs']=grouped_inputs.groupby(['scope','method','fold','merged_group']).size().to_numpy()
    group_metrics.to_csv(OUT/'group_metrics.csv',index=False)
    fold_metrics=grouped_inputs.groupby(['scope','method','fold'])[METRICS].mean().reset_index()
    fold_metrics['inputs']=grouped_inputs.groupby(['scope','method','fold']).size().to_numpy()
    fold_metrics.to_csv(OUT/'fold_metrics.csv',index=False)
    summary,changes=summarize(picks)
    summary.to_csv(OUT/'summary.csv',index=False)
    changes.to_csv(OUT/'paired_changes.csv',index=False)
    audit.update(analysis_seconds=time.monotonic()-start,feature_names=FEATURES,models=MODELS,
                 empty_contact_interfaces=int(((raw[:,:,1]>0).sum(1)==0).sum()))
    atomic_json(OUT/'coverage_audit.json',audit)
    print(summary[(summary.scope=='all_450')&(summary.population=='all_train')][['method','best_1','success_0.23_1','success_0.49_1','success_0.80_1','success_0.23_5','success_0.23_10']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
