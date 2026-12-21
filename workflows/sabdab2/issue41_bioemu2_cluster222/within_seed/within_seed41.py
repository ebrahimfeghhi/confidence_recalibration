"""Within-seed ranking on the frozen completed #41 input snapshot."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import rankdata

METHODS=('random','iptm','bioemu2','oracle')
METRICS=('mean_selected_dockq','frac_gt023','frac_gt049','spearman','first_acceptable_rank')


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def avg(x,axis=0):
    a=np.asarray(x,float);c=np.isfinite(a).sum(axis=axis)
    return np.divide(np.nansum(a,axis=axis),c,out=np.full(np.shape(c),np.nan),where=c>0)


def rho(a,b):
    if len(a)<2 or np.ptp(a)==0 or np.ptp(b)==0:return np.nan
    return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])


def write_csv(path,cols,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)


def freeze(root,count):
    ready=[]
    for p in (root/'results').glob('*/complete.json'):
        v=json.loads(p.read_text());assert v['endpoint_count']==1350
        ready.append(dict(input_id=p.parent.name,completed_at=v['time'],endpoint_index_sha256=v['index_sha256']))
    assert len(ready)>=count
    ready=sorted(ready,key=lambda r:(r['completed_at'],r['input_id']))[:count]
    return dict(selection_sha256=sha(root/'selection.json'),inputs=ready,input_count=count)


def main(root,out,cohort):
    out.mkdir(parents=True,exist_ok=True);sel=json.loads((root/'selection.json').read_text());assert sha(root/'selection.json')==cohort['selection_sha256']
    frozen={v['input_id']:v for v in cohort['inputs']};assert len(frozen)==cohort['input_count']
    input_rows,seed_rows,interface_rows,inputs=[],[],[],[]
    totals=dict(inputs=len(frozen),interfaces=0,pose_interface_rows=0,undefined=0,seed_groups=0,empty_seed_groups=0,correlation_undefined=0,acceptable_seed_groups=0)
    for g in sel['groups']:
        ident=g['input_id']
        if ident not in frozen:continue
        p=root/'results'/ident/'endpoints.sqlite';assert sha(p)==frozen[ident]['endpoint_index_sha256']
        with sqlite3.connect(f'file:{p}?mode=ro',uri=True) as db:rows=db.execute('SELECT pose_index,replica,irmsd_json FROM endpoints ORDER BY pose_index,replica').fetchall()
        assert [(p,r) for p,r,_ in rows]==[(p,r) for p in range(450) for r in range(3)]
        ir=np.asarray([json.loads(v) for _,_,v in rows],float).reshape(450,3,len(g['interfaces']));means=ir.mean(1);valid=np.isfinite(ir).all(1);per=[]
        for j,i in enumerate(g['interfaces']):
            d=np.asarray(i['dockq']);a=np.asarray(i['iptm']);b=-means[:,j];v=valid[:,j];ss=[]
            totals['interfaces']+=1;totals['pose_interface_rows']+=450;totals['undefined']+=int((~v).sum())
            for k in range(15):
                mask=v & (np.arange(450)//30==k);idx=np.flatnonzero(mask);x=d[mask];q=a[mask];z=b[mask];totals['seed_groups']+=1
                seed=g['poses'][30*k]['seed'];assert all(g['poses'][h]['seed']==seed for h in range(30*k,30*(k+1)))
                base=[ident,g['merged_group'],i['instance'],*i['reference_pair'],seed,len(x)]
                if not len(x):
                    totals['empty_seed_groups']+=1
                    for m in METHODS:seed_rows.append([*base,m,'',*[np.nan]*5])
                    continue
                ip=np.argsort(-q,kind='stable');bi=np.argsort(-z,kind='stable');r0=x.mean();r1=x[ip[0]];r2=x[bi[0]];r3=x.max();p0=rho(q,x);p1=rho(z,x)
                if not np.isfinite(p0) or not np.isfinite(p1):p0=p1=np.nan;totals['correlation_undefined']+=1
                first0=first1=np.nan
                if (x>.23).any():first0=np.flatnonzero(x[ip]>.23)[0]+1;first1=np.flatnonzero(x[bi]>.23)[0]+1;totals['acceptable_seed_groups']+=1
                vals=[[r0,(x>.23).mean(),(x>.49).mean(),np.nan,np.nan],[r1,r1>.23,r1>.49,p0,first0],[r2,r2>.23,r2>.49,p1,first1],[r3,r3>.23,r3>.49,np.nan,np.nan]]
                ss.append(vals)
                samples=['',g['poses'][int(idx[ip[0]])]['sample'],g['poses'][int(idx[bi[0]])]['sample'],g['poses'][int(idx[np.argmax(x)])]['sample']]
                for method,sample,m in zip(METHODS,samples,vals):seed_rows.append([*base,method,sample,*m])
            if ss:
                m=avg(ss);per.append(m)
                for method,v0 in zip(METHODS,m):interface_rows.append([ident,g['merged_group'],i['instance'],*i['reference_pair'],len(ss),method,*v0])
        if per:
            m=avg(per);inputs.append(m)
            for method,v in zip(METHODS,m):input_rows.append([ident,g['merged_group'],len(per),method,*v])
    a=np.array(inputs);assert len(a)==len(frozen);m=avg(a)
    rng=np.random.default_rng(42);delta=a[:,2]-a[:,1];samples=rng.integers(0,len(a),size=(10000,len(a)));limits=np.nanquantile(avg(delta[samples],axis=1),[.025,.975],axis=0)
    write_csv(out/'summary.csv',['method',*METRICS],[(method,*v) for method,v in zip(METHODS,m)])
    write_csv(out/'paired_differences.csv',['metric','bioemu2_minus_iptm','ci_low','ci_high'],zip(METRICS,avg(delta),*limits))
    write_csv(out/'per_seed.csv',['input_id','merged_cluster','reference','ref_chain1','ref_chain2','seed','eligible_poses','method','selected_sample',*METRICS],seed_rows)
    write_csv(out/'per_interface.csv',['input_id','merged_cluster','reference','ref_chain1','ref_chain2','eligible_seed_groups','method',*METRICS],interface_rows)
    write_csv(out/'per_input.csv',['input_id','merged_cluster','eligible_interfaces','method',*METRICS],input_rows)
    (out/'cohort.json').write_text(json.dumps(cohort,indent=2)+'\n');(out/'coverage.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(totals);print(m);print('paired',avg(delta),limits)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('out',type=Path);p.add_argument('--count',type=int,default=94);p.add_argument('--cohort',type=Path);args=p.parse_args();cohort=json.loads(args.cohort.read_text()) if args.cohort else freeze(args.root,args.count);main(args.root,args.out,cohort)
