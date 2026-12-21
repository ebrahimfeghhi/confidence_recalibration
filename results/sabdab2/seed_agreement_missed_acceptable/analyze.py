"""Compare sibling-pose agreement in three selected seeds on shipped iPTM misses."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLD = .23
CASES = ('top_iptm', 'best_dockq', 'top_iptm_acceptable')
KEY = ('split', 'input_id', 'instance', 'ref_chain1', 'ref_chain2')
GRID = [(s,p) for s in range(500000,500015) for p in range(30)]


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def seed_agreement(matrix, flags, seed_indices):
    a=matrix[np.ix_(seed_indices,seed_indices)].astype(np.float64)
    upper=np.triu_indices(len(seed_indices),1)
    v=(a[upper]+a.T[upper])*.5
    assert len(v)==435 and np.isfinite(v).all() and v.min()>=0 and v.max()<=1.00001
    f=flags[seed_indices]
    defined=~(f[upper[0]] | f[upper[1]])
    return (float(v.mean()),float(v[defined].mean()) if defined.any() else np.nan,int(f.sum()),int(defined.sum()))


def run_input(task):
    root,entry=task;ident=entry['input_id'];split=entry['split']
    with gzip.open(root/'plans'/f'{ident}.json.gz','rt') as f:plan=json.load(f)
    digest=plan.pop('source_hash')
    assert digest==entry['source_hash']==hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    assert plan['split']==split and len(plan['poses'])==450 and len(plan['interfaces'])==entry['interfaces']
    assert [(p['seed'],p['sample']) for p in plan['poses']]==GRID
    source=root/split/f'{ident}.npz';rows=[];n_possible=0;n_ship_success=0;qualifying=[]
    with np.load(source,allow_pickle=False) as z:
        assert str(z['source_hash'])==digest and str(z['input_id'])==ident
        assert z['interfaces'].tolist()==[i['key'] for i in plan['interfaces']]
        seeds=z['seed_ids'];samples=z['sample_ids'];assert list(zip(seeds,samples))==GRID
        flags=z['no_contact_reference'];pairs=z['model_chain_pairs'];native=z['native_dockq'];iptm=z['shipped_iptm']
        assert flags.shape==(len(plan['interfaces']),450) and pairs.shape==(len(plan['interfaces']),450,2)
        for j,i in enumerate(plan['interfaces']):
            d=np.asarray(i['native_dockq'],float);q=np.asarray(i['shipped_iptm'],float)
            assert len(d)==len(q)==450 and np.isfinite(d).all() and np.isfinite(q).all() and (d>=0).all() and (d<=1).all() and (q>=0).all() and (q<=1).all()
            assert pairs[j].tolist()==i['model_pairs'] and np.array_equal(iptm[j],q) and np.max(np.abs(native[j]-d))<=1e-6
            if not (d>THRESHOLD).any():continue
            n_possible+=1;top=int(np.argmax(q))
            if d[top]>THRESHOLD:n_ship_success+=1;continue
            best=int(np.argmax(d));acceptable=np.flatnonzero(d>THRESHOLD);best_acceptable=int(acceptable[np.argmax(q[acceptable])]);qualifying.append((j,i,d,q,[top,best,best_acceptable]))
        if qualifying:
            matrix=z['dockq'];assert matrix.shape==(len(plan['interfaces']),450,450) and np.isfinite(matrix).all()
            for j,i,d,q,indices in qualifying:
                assert np.all(matrix[j][flags[j],:]==0)
                row=dict(zip(KEY,[split,ident,*i['key']]))
                row['acceptable_poses']=int((d>THRESHOLD).sum());row['seed_best_dockq_same_as_top_iptm']=int(seeds[indices[1]]==seeds[indices[0]]);row['seed_top_iptm_acceptable_same_as_top_iptm']=int(seeds[indices[2]]==seeds[indices[0]]);row['acceptable_two_same_seed']=int(seeds[indices[1]]==seeds[indices[2]]);row['acceptable_two_same_pose']=int(indices[1]==indices[2])
                for case,p in zip(CASES,indices):
                    si=np.flatnonzero(seeds==seeds[p]);assert len(si)==30 and list(samples[si])==list(range(30))
                    mean,defined,nflag,ndef=seed_agreement(matrix[j],flags[j],si)
                    for name,val in zip(('original_seed','original_sample','dockq','iptm','seed_mean_agreement','seed_mean_agreement_defined_only','seed_no_contact_poses','seed_defined_pairs'),(int(seeds[p]),int(samples[p]),float(d[p]),float(q[p]),mean,defined,nflag,ndef)):
                        row[case+'_'+name]=val
                assert row['top_iptm_dockq']<=THRESHOLD and row['best_dockq_dockq']>THRESHOLD and row['top_iptm_acceptable_dockq']>THRESHOLD
                rows.append(row)
    assert n_possible==n_ship_success+len(rows)
    return rows,dict(split=split,input_id=ident,interfaces=len(plan['interfaces']),oracle_acceptable=n_possible,shipped_success=n_ship_success,shipped_miss=len(rows),plan_sha256=digest)


def paired_summary(d):
    rows=[];rng=np.random.default_rng(423)
    for split,part in d.groupby('split',sort=False):
        for convention in ('seed_mean_agreement','seed_mean_agreement_defined_only'):
            cols=[c+'_'+convention for c in CASES]
            # Identical interface cohort for the three values, including overlapping seeds.
            p=part.dropna(subset=cols)
            inputs=p.groupby('input_id')[cols].mean()
            for weight,table in [('interface_equal',p[cols]),('input_equal',inputs)]:
                a=table.to_numpy();base=a[:,0]
                for j,case in enumerate(CASES):
                    delta=a[:,j]-base
                    # Bootstrap independent model inputs, carrying all their interfaces together.
                    groups=p.groupby('input_id')[cols].agg(['sum','count'])
                    group_diff=groups[(cols[j],'sum')]-groups[(cols[0],'sum')]
                    num=groups[(cols[0],'count')].to_numpy();diff=group_diff.to_numpy()
                    if weight=='input_equal':diff=diff/num;num=np.ones_like(num)
                    boot=[]
                    for start in range(0,10000,500):
                        idx=rng.integers(0,len(num),size=(500,len(num)));boot.extend(diff[idx].sum(1)/num[idx].sum(1))
                    lo,hi=np.quantile(boot,[.025,.975])
                    rows.append(dict(split=split,convention=convention,weighting=weight,interfaces=len(p),inputs=len(inputs),case=case,mean_agreement=float(a[:,j].mean()),median_agreement=float(np.median(a[:,j])),paired_difference_vs_top_iptm=float(delta.mean()),ci_low=float(lo),ci_high=float(hi),wins=int((delta>1e-12).sum()),ties=int((np.abs(delta)<=1e-12).sum()),losses=int((delta< -1e-12).sum())))
    return pd.DataFrame(rows)


def main(root,out,workers):
    out.mkdir(parents=True,exist_ok=True)
    index=json.loads((root/'plan_index.json').read_text());entries=index['inputs'];assert len(entries)==2499 and {e['split'] for e in entries}=={'train','val'}
    summary=json.loads((root/'summary.json').read_text());assert summary['completed_inputs']==2499 and not summary['failures']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results=[];coverage=[]
        for n,(r,c) in enumerate(pool.map(run_input,((root,e) for e in entries),chunksize=4),1):
            results.extend(r);coverage.append(c)
            if n%250==0:print('verified inputs',n,'miss interfaces',len(results),flush=True)
    d=pd.DataFrame(results).sort_values(list(KEY));c=pd.DataFrame(coverage).sort_values(['split','input_id'])
    assert not d.duplicated(list(KEY)).any() and not c.duplicated(['split','input_id']).any()
    for split in ('train','val'):
        selected=c[c.split==split];assert len(selected)==summary['coverage'][split]['inputs'] and selected.interfaces.sum()==summary['coverage'][split]['interfaces'] and selected.shipped_miss.sum()==int((d.split==split).sum())
    s=paired_summary(d);d.to_csv(out/'per_interface.csv',index=False,float_format='%.17g');c.to_csv(out/'input_coverage.csv',index=False);s.to_csv(out/'summary.csv',index=False,float_format='%.17g')
    overlaps=d.groupby('split')[[k for k in d if 'same_' in k]].sum().reset_index();overlaps.to_csv(out/'overlap_counts.csv',index=False)
    (out/'source.json').write_text(json.dumps(dict(plan_index_sha256=sha(root/'plan_index.json'),snapshot_sha256=sha(root/'scores_snapshot.csv.gz'),snapshot=index['snapshot'],coverage=index['coverage'],threshold=THRESHOLD,seed_ids=list(range(500000,500015)),poses_per_seed=30),indent=2)+'\n')
    print(c.groupby('split')[['interfaces','oracle_acceptable','shipped_success','shipped_miss']].sum().to_string(),flush=True)
    print(s[s.convention=='seed_mean_agreement'].to_string(index=False),flush=True)
    print(overlaps.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('cache',type=Path);p.add_argument('output',type=Path);p.add_argument('--workers',type=int,default=6);a=p.parse_args();assert 1<=a.workers<=8;main(a.cache,a.output,a.workers)
