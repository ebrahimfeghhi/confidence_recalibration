"""Issue #42: nested cluster-held-out ridge on frozen completed BioEmu2 inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
from collections import Counter

import numpy as np
from scipy.stats import rankdata

LAMBDAS = (.001, .01, .1, 1.)
FEATURE_NAMES = ('iptm', 'mean_irmsd', 'sd_irmsd', 'iptm_x_mean_irmsd')
METHODS = ('iptm', 'bioemu2', 'ridge')
SEED = 42


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_csv(path, fields, rows):
    with path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def load(root, cohort):
    selection_path = root/'selection.json'
    assert sha(selection_path) == cohort['selection_sha256']
    selection = json.loads(selection_path.read_text())
    groups = {g['input_id']: g for g in selection['groups']}
    queue = {r['input_id']:r['category'] for r in json.loads((root/'priority_order.json').read_text())['ordered']}
    data, coverage = [], []
    for c in cohort['inputs']:
        ident = c['input_id'];g = groups[ident]
        assert g['merged_group'] == c['merged_group'] and c['endpoint_count'] == 1350
        path = root/'results'/ident/'endpoints.sqlite'
        assert sha(path) == c['endpoint_index_sha256']
        with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
            rows = db.execute('SELECT pose_index,replica,irmsd_json FROM endpoints ORDER BY pose_index,replica').fetchall()
        assert [(p,r) for p,r,_ in rows] == [(p,r) for p in range(450) for r in range(3)]
        ir = np.asarray([json.loads(v) for _,_,v in rows],dtype=float).reshape(450,3,len(g['interfaces']))
        interfaces=[]
        for j,i in enumerate(g['interfaces']):
            d = np.asarray(i['dockq'],float);q = np.asarray(i['iptm'],float)
            assert len(d)==len(q)==450 and np.isfinite(d).all() and np.isfinite(q).all()
            target = (rankdata(d,method='average')-1)/449
            valid = np.isfinite(ir[:,:,j]).all(1)
            pose_idx = np.flatnonzero(valid)
            coverage.append([ident,c['merged_group'],i['instance'],*i['reference_pair'],450,len(pose_idx),450-len(pose_idx)])
            if not len(pose_idx):
                continue
            mean = ir[valid,:,j].mean(1);sd = ir[valid,:,j].std(1,ddof=0);a = q[valid]
            x = np.column_stack((a,mean,sd,a*mean))
            assert np.isfinite(x).all() and (target>=0).all() and (target<=1).all()
            interfaces.append(dict(instance=i['instance'],reference_pair=i['reference_pair'],pose_idx=pose_idx,x=x,y=target[valid],dockq=d[valid],original_dockq=d,poses=g['poses']))
        if not interfaces:
            raise RuntimeError(f'No eligible scored interface for {ident}; cannot give it a valid equal input weight')
        data.append(dict(input_id=ident,cluster=c['merged_group'],category=queue[ident],interfaces=interfaces))
    assert len(data) == cohort['input_count'] == len({g['input_id'] for g in data})
    return data,coverage


def assign_folds(data):
    clusters=sorted({g['cluster'] for g in data})
    rng=np.random.default_rng(SEED)
    perm=rng.permutation(clusters)
    folds={str(c):k for k,group in enumerate(np.array_split(perm,5)) for c in group}
    assert len(folds)==len(clusters) and set(folds.values())==set(range(5))
    return folds


def stack(data):
    xs,ys,ws=[],[],[]
    for g in data:
        for i in g['interfaces']:
            n=len(i['y']);xs.append(i['x']);ys.append(i['y']);ws.append(np.full(n,1/(len(data)*len(g['interfaces'])*n)))
    x,y,w=np.concatenate(xs),np.concatenate(ys),np.concatenate(ws)
    assert np.isclose(w.sum(),1.,atol=1e-12)
    return x,y,w


def fit(data,lam):
    x,y,w=stack(data)
    mu=np.sum(w[:,None]*x,axis=0)
    scale=np.sqrt(np.sum(w[:,None]*(x-mu)**2,axis=0))
    scale=np.where(scale>0,scale,1.)
    z=(x-mu)/scale;intercept=float(np.dot(w,y))
    gram=z.T@(w[:,None]*z)
    rhs=z.T@(w*(y-intercept))
    beta=np.linalg.solve(gram+lam*np.eye(z.shape[1]),rhs)
    # Weighted normal equation and unpenalized intercept, with no held-out statistics.
    pred=intercept+z@beta
    assert np.max(np.abs(z.T@(w*(pred-y))+lam*beta))<1e-10
    assert abs(np.dot(w,pred-y))<1e-10
    return dict(mean=mu,scale=scale,beta=beta,intercept=intercept,lam=lam)


def predict(x,model):
    return model['intercept']+(x-model['mean'])/model['scale']@model['beta']


def evaluate(data,model):
    inputs=[];interfaces=[]
    for g in data:
        values=[]
        for i in g['interfaces']:
            scores=predict(i['x'],model)
            j=(int(np.argmax(i['x'][:,0])),int(np.argmin(i['x'][:,1])),int(np.argmax(scores)))
            picked=[i['poses'][int(i['pose_idx'][k])] for k in j]
            d=i['dockq'][list(j)]
            values.append(d)
            interfaces.append([g['input_id'],g['cluster'],g['category'],i['instance'],*i['reference_pair'],len(i['pose_idx']),*d,*[v for p in picked for v in (p['seed'],p['sample'])],float(scores[j[2]]),float(i['dockq'].max())])
        inputs.append((g['input_id'],g['cluster'],g['category'],np.mean(values,axis=0),len(values)))
    return inputs,interfaces


def run(root,cohort_path,out):
    cohort=json.loads(cohort_path.read_text());out.mkdir(parents=True,exist_ok=True)
    data,coverage=load(root,cohort);folds=assign_folds(data)
    fold_data=[[x for x in data if folds[x['cluster']]==k] for k in range(5)]
    assert all(fold_data)
    fold_rows=[];inner_rows=[];models=[];per_input=[];per_interface=[]
    for k,group in enumerate(fold_data):
        fold_rows.extend([[g['input_id'],g['cluster'],g['category'],k+1] for g in group])
    for outer in range(5):
        inner_folds=[k for k in range(5) if k!=outer]
        inner_scores={}
        for lam in LAMBDAS:
            pooled=[]
            for hold in inner_folds:
                train=[g for k in inner_folds if k!=hold for g in fold_data[k]]
                assert not ({g['cluster'] for g in train}&{g['cluster'] for g in fold_data[hold]+fold_data[outer]})
                model=fit(train,lam)
                r,_=evaluate(fold_data[hold],model);ds=[x[3][2] for x in r];pooled.extend(ds)
                inner_rows.append([outer+1,hold+1,lam,len(train),len(ds),float(np.mean(ds))])
            inner_scores[lam]=float(np.mean(pooled))
            inner_rows.append([outer+1,'pooled',lam,sum(len(fold_data[k]) for k in inner_folds),len(pooled),inner_scores[lam]])
        best=max(LAMBDAS,key=lambda lam:(inner_scores[lam],lam))
        train=[g for k in inner_folds for g in fold_data[k]]
        assert not ({g['cluster'] for g in train}&{g['cluster'] for g in fold_data[outer]})
        model=fit(train,best)
        models.append(dict(outer_fold=outer+1,train_inputs=len(train),heldout_inputs=len(fold_data[outer]),lambda_=best,inner_mean_top1_dockq=inner_scores[best],feature_names=FEATURE_NAMES,intercept=model['intercept'],means=model['mean'].tolist(),scales=model['scale'].tolist(),coefficients=model['beta'].tolist()))
        result, rows=evaluate(fold_data[outer],model)
        per_input.extend([[i,c,cat,outer+1,best,n,*v] for i,c,cat,v,n in result])
        per_interface.extend([[outer+1,best,*r] for r in rows])
        print('outer',outer+1,'n',len(result),'lambda',best,'mean scores',np.mean([x[3] for x in result],axis=0),flush=True)
    assert len(per_input)==len(data) and len({r[0] for r in per_input})==len(data)
    per_input.sort(key=lambda x:x[0]);a=np.array([r[-3:] for r in per_input],float)
    cluster_ids=sorted({r[1] for r in per_input});by_cluster=[np.array([j for j,r in enumerate(per_input) if r[1]==c],int) for c in cluster_ids]
    rng=np.random.default_rng(4242);boot=rng.integers(0,len(cluster_ids),size=(10000,len(cluster_ids)))
    # Resample clusters; retain every input of that cluster and equal input weighting.
    cluster_sum=np.array([a[z].sum(0) for z in by_cluster]);cluster_n=np.array([len(z) for z in by_cluster]);samples=cluster_sum[boot].sum(1)/cluster_n[boot].sum(1)[:,None]
    means=a.mean(0);diffs=[]
    for j in (0,1):
        diff=samples[:,2]-samples[:,j];lo,hi=np.quantile(diff,[.025,.975]);diffs.append([f'ridge_minus_{METHODS[j]}',means[2]-means[j],float(lo),float(hi)])
    write_csv(out/'fold_assignments.csv',['input_id','merged_cluster','category','outer_fold'],fold_rows)
    write_csv(out/'inner_cv.csv',['outer_fold','inner_holdout_fold','lambda','train_inputs','scored_inputs','mean_top1_dockq'],inner_rows)
    write_csv(out/'coverage.csv',['input_id','merged_cluster','reference','reference_chain1','reference_chain2','original_poses','eligible_poses','undefined_poses'],coverage)
    write_csv(out/'per_input.csv',['input_id','merged_cluster','category','outer_fold','lambda','scored_interfaces',*METHODS],per_input)
    write_csv(out/'per_interface.csv',['outer_fold','lambda','input_id','merged_cluster','category','reference','reference_chain1','reference_chain2','eligible_poses',*METHODS,*[f'{m}_{k}' for m in METHODS for k in ('seed','sample')],'ridge_selected_predicted_percentile','eligible_oracle_dockq'],per_interface)
    write_csv(out/'means.csv',['method','mean_top1_dockq'],zip(METHODS,means))
    write_csv(out/'paired_differences.csv',['comparison','mean_change','ci_low','ci_high'],diffs)
    (out/'models.json').write_text(json.dumps(models,indent=2,allow_nan=False)+'\n')
    (out/'cohort.json').write_text(json.dumps(cohort,indent=2)+'\n')
    (out/'summary.json').write_text(json.dumps(dict(inputs=len(data),clusters=len(cluster_ids),scored_interfaces=len(per_interface),undefined_rows=sum(r[-1] for r in coverage),eligible_rows=sum(r[-2] for r in coverage),skipped_interfaces=sum(r[-2]==0 for r in coverage),means=dict(zip(METHODS,means)),paired_differences=diffs,fold_counts=[len(x) for x in fold_data],selected_lambdas=[m['lambda_'] for m in models],categories=dict(Counter(g['category'] for g in data))),indent=2,allow_nan=False)+'\n')
    print('means',dict(zip(METHODS,means)),'paired differences',diffs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('cohort',type=Path);p.add_argument('out',type=Path);a=p.parse_args();run(a.root,a.cohort,a.out)
