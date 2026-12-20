"""Frozen grouped CV of shallow HGB rerankers on the 51-neighborhood representation."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import json
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from neighbors import OUT,BASE,N,KEY,NAMES,SEEDS,SAMPLES,guard,atomic_json,sha,SCHEMA
from analyze import interface_weights, picks_for, METRICS

RANDOM_STATE=20261219
# Columns of raw or relative cache. Mean raw iPTM is included once in the hybrid.
ALL=list(range(51))
REL_HYBRID=list(range(50))
GROUPS={'own_iptm':[0],'neighbor_iptm':list(range(1,11)),
        'neighbor_distance':list(range(11,21)),'sibling_distance':list(range(21,50)),
        'complex_mean':[50]}
MODELS={
    'own_raw':([0],[]),'own_relative':([],[0]),'own_hybrid':([0],[0]),
    'raw':(ALL,[]),'relative':([50],list(range(50))),
    'hybrid':(ALL,REL_HYBRID)
}
for block,cols in GROUPS.items():
    MODELS['hybrid_without_'+block]=([c for c in ALL if c not in cols],
                                    [c for c in REL_HYBRID if c not in cols])
PARAMS=dict(max_depth=3,learning_rate=.05,max_iter=100,early_stopping=False,
            random_state=RANDOM_STATE,loss='squared_error',min_samples_leaf=20,max_bins=255,
            l2_regularization=0.)
FIT_SCHEMA='hgb-neighborhood-v1'


def init_data(threads):
    global META, RAW, REL, NATIVE, LABELS, WEIGHTS, THREADS
    THREADS=threads
    META=pd.read_csv(OUT/'interface_index.csv',keep_default_na=False)
    RAW=np.load(OUT/'raw.npy',mmap_mode='r')
    REL=np.load(OUT/'relative.npy',mmap_mode='r')
    NATIVE=np.load(OUT/'native_dockq.npy',mmap_mode='r')
    assert RAW.shape==REL.shape==(6784,N,51) and NATIVE.shape==(6784,N)
    assert np.isfinite(NATIVE).all()
    LABELS=(rankdata(NATIVE,axis=1,method='average')-1)/(N-1)
    weights=interface_weights(META,np.ones(NATIVE.shape,bool))
    counts=META[['input_id','merged_group']].drop_duplicates().groupby('merged_group').size()
    WEIGHTS=weights/META.merged_group.map(counts).to_numpy()
    per_group=pd.DataFrame({'group':META.merged_group,'weight':WEIGHTS*N}).groupby('group').weight.sum()
    assert np.allclose(per_group.to_numpy(),1.,rtol=0,atol=1e-10)
    assert META.groupby('merged_group').fold.nunique().max()==1
    assert META.groupby('input_id').fold.nunique().max()==1


def make_matrix(indices,raw_cols,rel_cols):
    # Select only required columns from the mapped data; avoid duplicating the 101-column full bank.
    chunks=[]
    for source,cols in ((RAW,raw_cols),(REL,rel_cols)):
        if cols:
            block=source[np.ix_(indices,np.arange(N),np.asarray(cols))]
            chunks.append(np.ascontiguousarray(block.reshape(-1,len(cols))))
    assert chunks
    return chunks[0] if len(chunks)==1 else np.ascontiguousarray(np.concatenate(chunks,axis=1))


def score_path(model,fold):
    return OUT/'fits'/f'{model}-fold{fold}.npz'


def valid_result(model,fold):
    p=score_path(model,fold)
    if not p.exists():return False
    with np.load(p,allow_pickle=False) as z:
        return (str(z['schema'])==FIT_SCHEMA and str(z['model'])==model and int(z['fold'])==fold
                and np.array_equal(z['interface_indices'],np.flatnonzero(META.fold.to_numpy()==fold))
                and str(z['feature_index_sha256'])==sha(OUT/'interface_index.csv')
                and np.isfinite(z['scores']).all())


def fit_one(job):
    model,fold=job
    if valid_result(model,fold):return dict(model=model,fold=fold,status='reused')
    start=time.monotonic()
    raw_cols,rel_cols=MODELS[model]
    train=np.flatnonzero(META.fold.to_numpy()!=fold)
    test=np.flatnonzero(META.fold.to_numpy()==fold)
    assert set(META.iloc[train].merged_group).isdisjoint(META.iloc[test].merged_group)
    x=make_matrix(train,raw_cols,rel_cols)
    y=LABELS[train].ravel()
    w=np.repeat(WEIGHTS[train],N)
    w/=w.mean()
    assert len(x)==len(y)==len(w) and np.isfinite(y).all() and (w>0).all()
    n_train=len(x);n_features=x.shape[1]
    with threadpool_limits(limits=THREADS,user_api='openmp'),threadpool_limits(limits=1,user_api='blas'):
        fit=HistGradientBoostingRegressor(**PARAMS)
        fit.fit(x,y,sample_weight=w)
        del x,y,w
        xt=make_matrix(test,raw_cols,rel_cols)
        scores=fit.predict(xt).reshape(len(test),N)
        assert np.isfinite(scores).all() and fit.n_iter_==PARAMS['max_iter']
        del xt
    p=score_path(model,fold);tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f,schema=FIT_SCHEMA,model=model,fold=fold,interface_indices=test,scores=scores,
                            feature_index_sha256=sha(OUT/'interface_index.csv'),raw_columns=raw_cols,relative_columns=rel_cols)
        f.flush();os.fsync(f.fileno())
    tmp.replace(p)
    joblib.dump(fit,OUT/'fits'/f'{model}-fold{fold}.joblib',compress=3)
    result=dict(model=model,fold=fold,status='complete',train_rows=n_train,test_rows=len(test)*N,features=n_features,
                iterations=fit.n_iter_,seconds=time.monotonic()-start)
    return result


def run(workers,threads):
    start=time.monotonic()
    extract=json.loads((OUT/'extract_summary.json').read_text())
    assert extract['completed']==2135 and not extract['failures']
    init_data(threads)
    (OUT/'fits').mkdir(exist_ok=True)
    jobs=[(m,f) for m in MODELS for f in range(5)]
    pending=[j for j in jobs if not valid_result(*j)]
    complete=len(jobs)-len(pending);failed=[];active={};prev=None;quota=85
    print(f'{complete} verified fits; {len(pending)} remaining on up to {workers} workers with {threads} OpenMP threads each',flush=True)
    pool=ProcessPoolExecutor(max_workers=workers)
    try:
        while pending or active:
            prev,quota,status=guard(prev,quota,'sabdab2-issue34-neighborhood-fit.service')
            limit=max(1,min(workers,quota//threads))
            if status['account_ram_gb']>155:limit=max(1,limit-2)
            if status['host_free_cores']<50:limit=min(limit,64//threads)
            while pending and len(active)<limit and status['account_ram_gb']<165 and status['account_cores']<95:
                j=pending.pop(0);active[pool.submit(fit_one,j)]=j
            if not active:time.sleep(2);continue
            done,_=wait(active,timeout=3,return_when=FIRST_COMPLETED)
            for future in done:
                model,fold=active.pop(future)
                try:r=future.result();complete+=1
                except Exception as exc:
                    r=dict(model=model,fold=fold,status='failed',error=repr(exc));failed.append(r)
                print(json.dumps(r),flush=True)
                with (OUT/'fit_results.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
            status.update(completed=complete,total=len(jobs),failed=len(failed),active=[dict(model=m,fold=f) for m,f in active.values()],
                          workers=limit,seconds=time.monotonic()-start)
            atomic_json(OUT/'fit_progress.json',status)
            with (OUT/'fit_resources.jsonl').open('a') as f:f.write(json.dumps(status)+'\n')
            if failed:raise RuntimeError('A CV fit failed; stop before proceeding')
    except BaseException:
        for proc in list(pool._processes.values()):proc.terminate()
        raise
    finally:pool.shutdown(wait=True,cancel_futures=True)
    atomic_json(OUT/'fit_summary.json',dict(completed=complete,total=len(jobs),failures=failed,seconds=time.monotonic()-start,
                                          params=PARAMS,models=MODELS))


def model_picks():
    init_data(1)
    eligible=np.ones(NATIVE.shape,bool)
    iptm=np.asarray(RAW[:,:,0])
    meta=META.copy()
    # Reproduce prior shipped metrics at every individual interface.
    shipped=picks_for(iptm,NATIVE,iptm,eligible)
    old=pd.read_csv(Path.home()/'iptm-shortlists-issue26/workflows/sabdab2/train_shortlists/interface_metrics.csv.gz',
                    keep_default_na=False,dtype={k:str for k in KEY}).set_index(KEY).sort_index()
    control=pd.concat([meta,shipped],axis=1).set_index(KEY).sort_index()
    assert control.index.tolist()==old.index.tolist()
    difference=float(np.max(np.abs(control[METRICS].to_numpy(float)-old[METRICS].to_numpy(float))))
    assert difference<1e-12
    picks=[pd.concat([meta,shipped],axis=1).assign(method='iptm')]
    for model in MODELS:
        scores=np.full(NATIVE.shape,np.nan)
        for fold in range(5):
            assert valid_result(model,fold)
            with np.load(score_path(model,fold),allow_pickle=False) as z:
                scores[z['interface_indices']]=z['scores']
        assert np.isfinite(scores).all()
        selected=picks_for(scores,NATIVE,iptm,eligible)
        selected['winner_score']=scores[np.arange(len(scores)),selected.winner_pose.to_numpy()]
        picks.append(pd.concat([meta,selected],axis=1).assign(method=model))
    merged=pd.concat(picks,ignore_index=True)
    assert not merged.duplicated(['method',*KEY]).any()
    merged.to_csv(OUT/'per_interface_picks.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return merged,difference


def report_metrics(picks):
    summary=[];paired=[];group_details=[];fold_details=[]
    rng=np.random.default_rng(RANDOM_STATE)
    largest=set(json.loads((OUT/'feature_audit.json').read_text())['largest_groups'])
    populations={'all_train':picks,'outside_pilot_groups':picks[~picks.pilot_group],
                 'excluding_two_largest':picks[~picks.merged_group.isin(largest)],
                 'unambiguous':picks[picks.unambiguous]}
    comparisons=[(m,'iptm') for m in MODELS]
    comparisons += [('raw','own_raw'),('relative','own_relative'),('hybrid','own_hybrid')]
    comparisons += [(m,'hybrid') for m in MODELS if m.startswith('hybrid_without_')]
    for pop,part in populations.items():
        refs=part.groupby(['method','input_id','merged_group','fold','instance'],sort=True)[METRICS].mean()
        inputs=refs.groupby(level=['method','input_id','merged_group','fold']).mean().reset_index()
        group=inputs.groupby(['method','merged_group'])[METRICS].mean()
        group_sum=inputs.groupby(['method','merged_group'])[METRICS].sum()
        by={m:g.set_index('input_id').sort_index() for m,g in inputs.groupby('method')}
        by_if={m:g.set_index(KEY).sort_index() for m,g in part.groupby('method')}
        counts=inputs[inputs.method=='iptm'].groupby('merged_group').size().sort_index()
        names=counts.index
        n=len(names)
        draws=rng.multinomial(n,np.full(n,1./n),size=4000)
        denom=draws@counts.to_numpy()
        for model,i in by.items():
            # Equal family first; input-weighted companion.
            raw=group.loc[model].reindex(names)
            row=dict(population=pop,method=model,groups=n,inputs=len(i),interfaces=len(by_if[model]))
            row.update({f'group_{m}':float(raw[m].mean()) for m in METRICS})
            row.update({f'input_{m}':float(i[m].mean()) for m in METRICS})
            summary.append(row)
            for family,values in raw.iterrows():
                group_details.append(dict(population=pop,method=model,merged_group=family,inputs=int(counts[family]),**values.to_dict()))
            for f,h in i.groupby('fold'):
                row=dict(population=pop,method=model,fold=int(f),inputs=len(h),groups=h.merged_group.nunique())
                row.update({f'input_{m}':float(h[m].mean()) for m in METRICS})
                equal=h.groupby('merged_group')[METRICS].mean().mean()
                row.update({f'group_{m}':float(equal[m]) for m in METRICS})
                fold_details.append(row)
        for model,baseline in comparisons:
            a,b=by[model],by[baseline]
            assert a.index.equals(b.index) and a.merged_group.equals(b.merged_group)
            d=a[METRICS]-b[METRICS]
            gd=(group.loc[model]-group.loc[baseline]).reindex(names)
            gs=(group_sum.loc[model]-group_sum.loc[baseline]).reindex(names)
            group_ci=np.quantile(draws@gd.to_numpy()/n,[.025,.975],axis=0)
            input_ci=np.quantile((draws@gs.to_numpy())/denom[:,None],[.025,.975],axis=0)
            ai,bi=by_if[model],by_if[baseline]
            assert ai.index.equals(bi.index)
            diff=ai[METRICS]-bi[METRICS]
            for j,metric in enumerate(METRICS):
                values=gd[metric]
                row=dict(population=pop,method=model,baseline=baseline,metric=metric,groups=n,
                         group_change=float(values.mean()),group_ci_low=float(group_ci[0,j]),group_ci_high=float(group_ci[1,j]),
                         input_change=float(d[metric].mean()),input_ci_low=float(input_ci[0,j]),input_ci_high=float(input_ci[1,j]),
                         groups_improved=int((values>1e-12).sum()),groups_tied=int((values.abs()<=1e-12).sum()),
                         groups_worse=int((values<-1e-12).sum()))
                if metric.startswith('success_'):
                    events=diff[metric].reset_index()
                    row.update(rescues=int((events[metric]>0).sum()),losses=int((events[metric]<0).sum()))
                paired.append(row)
    pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(paired).to_csv(OUT/'paired_changes.csv',index=False)
    pd.DataFrame(group_details).to_csv(OUT/'group_metrics.csv',index=False)
    pd.DataFrame(fold_details).to_csv(OUT/'fold_metrics.csv',index=False)
    return pd.DataFrame(summary)


def evaluate():
    start=time.monotonic()
    picks,diff=model_picks()
    summary=report_metrics(picks)
    audit=json.loads((OUT/'feature_audit.json').read_text())
    audit.update(maximum_prior_baseline_difference=diff,evaluation_seconds=time.monotonic()-start,fit_schema=FIT_SCHEMA)
    for name in ['extract','fit']:
        resources=pd.read_json(OUT/f'{name}_resources.jsonl',lines=True)
        audit[name+'_resources']=dict(peak_account_cores=float(resources.account_cores.max()),
                                     min_host_free_cores=float(resources.host_free_cores.min()),
                                     peak_account_ram_gb=float(resources.account_ram_gb.max()),
                                     min_host_available_gb=float(resources.host_available_gb.min()))
    atomic_json(OUT/'feature_audit.json',audit)
    print(summary[summary.population=='all_train'][['method','group_success_0.23_1','group_best_1','group_success_0.49_1','group_success_0.80_1','input_success_0.23_1','input_best_1']].to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('fit','evaluate'))
    p.add_argument('--workers',type=int,default=5);p.add_argument('--threads',type=int,default=12);a=p.parse_args()
    if a.mode=='fit':run(a.workers,a.threads)
    else:evaluate()
