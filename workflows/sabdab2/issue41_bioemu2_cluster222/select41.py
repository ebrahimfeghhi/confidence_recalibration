"""Freeze maximum within-interface DockQ variation representatives of the 222 #38 Train groups."""
from pathlib import Path
import gzip
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HOME=Path.home();F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight';D=F/'training_ready/issue41-bioemu2-cluster222'
INDEX=F/'training_ready/issue38-uniform-family/train_index.csv';AUDIT=INDEX.with_name('split_audit.json')
SNAP=HOME/'bioemu2-issue24/cohort25-private/train15_scores.csv.gz';SNAP_META=SNAP.with_name('snapshot.json')
INVENTORY=F/'train_pose15/inventory_train_val.json';KEY=['input_id','instance','ref_chain1','ref_chain2'];GRID=[(s,i) for s in range(500000,500015) for i in range(30)]


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic(path,obj):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def seed(input_id,seed_id,sample,rep):return int.from_bytes(hashlib.sha256(f'issue41-v1|{input_id}|{seed_id}|{sample}|{rep}'.encode()).digest()[:6],'big')


def select():
    D.mkdir(exist_ok=True);audit=json.loads(AUDIT.read_text());meta=json.loads(SNAP_META.read_text());base_index=F/'training_ready/issue36-full-geometry/interface_index.csv';assignments=F/'training_ready/issue34-full-features/fold_assignments.csv';assert sha(base_index)==audit['frozen_train_index_sha256'] and sha(assignments)==audit['frozen_group_assignments_sha256'] and sha(INVENTORY)==meta['inventory_sha256']
    with gzip.open(SNAP,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==audit['train_snapshot_sha256']==meta['snapshot_sha256_uncompressed_csv']
    index=pd.read_csv(INDEX,usecols=KEY+['merged_group'],dtype=str,keep_default_na=False);assert len(index)==6784 and index.input_id.nunique()==2135 and index.merged_group.nunique()==222 and not index.duplicated(KEY).any()
    assert (index.groupby('input_id').merged_group.nunique()==1).all()
    reconstructed=pd.read_csv(base_index,usecols=KEY,dtype=str,keep_default_na=False).merge(pd.read_csv(assignments,usecols=['input_id','merged_group'],dtype=str,keep_default_na=False),on='input_id',validate='many_to_one');assert reconstructed[KEY+['merged_group']].equals(index[KEY+['merged_group']])
    inv=json.loads(INVENTORY.read_text());cols=KEY+['split','seed','sample_id','model_chain1','model_chain2','dockq','iptm','status','mapping_method','pose_archive','pose_member'];raw=pd.read_csv(SNAP,usecols=cols,keep_default_na=False,dtype={k:str for k in KEY+['model_chain1','model_chain2']});assert len(raw)==meta['train_rows'] and set(raw.split)=={'train'} and set(raw.seed)==set(range(500000,500015))
    scored=raw[raw.status=='scored'].copy();scored['dockq']=pd.to_numeric(scored.dockq,errors='raise');scored['iptm']=pd.to_numeric(scored.iptm,errors='raise');assert scored.dockq.between(0,1).all() and scored.iptm.between(0,1).all()
    assert not scored.duplicated(KEY+['seed','sample_id']).any()
    gr=scored.groupby(KEY,sort=False);counts=gr.size();assert len(counts)==len(index) and (counts==450).all() and len(scored)==6784*450
    per=gr.dockq.std(ddof=0).rename('dockq_sd').reset_index().merge(index,on=KEY,how='outer',indicator=True,validate='one_to_one');assert (per['_merge']=='both').all(),per[per['_merge']!='both'].head(15).to_dict('records');per=per.drop(columns='_merge');assert len(per)==len(index)
    per.to_csv(D/'interface_variation.csv',index=False,float_format='%.17g')
    candidates=per.groupby(['merged_group','input_id'],as_index=False).agg(mean_interface_dockq_sd=('dockq_sd','mean'),scored_interfaces=('dockq_sd','size'))
    candidates['tokens']=candidates.input_id.map(lambda x:inv['inputs'][x]['tokens']);candidates['standard_residues']=candidates.input_id.map(lambda x:inv['inputs'][x]['standard_residues'])
    candidates=candidates.sort_values(['merged_group','mean_interface_dockq_sd','input_id'],ascending=[True,False,True]);candidates['chosen']=~candidates.duplicated('merged_group');assert int(candidates.chosen.sum())==222;candidates.to_csv(D/'candidate_scores.csv',index=False,float_format='%.17g')
    chosen=candidates[candidates.chosen].copy();inputs=chosen.input_id.to_list();assert len(set(inputs))==222 and all(inv['split_by_input'][x]=='train' for x in inputs)
    selected_raw=raw[raw.input_id.isin(inputs)].copy();selected_scored=scored[scored.input_id.isin(inputs)].copy();groups=[];unique_seeds=set();unscored_counts=selected_raw[selected_raw.status!='scored'].status.value_counts().to_dict()
    for winner in chosen.itertuples(index=False):
        ident=winner.input_id;plan=inv['inputs'][ident];d=selected_scored[selected_scored.input_id==ident];all_rows=selected_raw[selected_raw.input_id==ident];assert len(d)==winner.scored_interfaces*450
        interfaces=[];poses={}
        for k,q in d.groupby(['instance','ref_chain1','ref_chain2'],sort=True):
            q=q.sort_values(['seed','sample_id']);assert list(zip(q.seed,q.sample_id))==GRID
            instance,r1,r2=map(str,k);allowed=plan['allowed_chains'][instance];assert (r1,r2) in {tuple(sorted(x)) for x in inv['native'][instance]}
            assert all(a!=b and a in allowed[r1] and b in allowed[r2] for a,b in zip(q.model_chain1,q.model_chain2))
            interfaces.append(dict(instance=instance,reference_pair=[r1,r2],dockq_sd=float(np.std(q.dockq,ddof=0)),model_pairs=q[['model_chain1','model_chain2']].values.tolist(),dockq=q.dockq.tolist(),iptm=q.iptm.tolist(),mapping_method=q.mapping_method.tolist()))
            for row in q.itertuples(index=False):
                key=(int(row.seed),int(row.sample_id));value=(row.pose_archive,row.pose_member)
                assert key not in poses or poses[key]==value;poses[key]=value
        assert list(sorted(poses))==GRID
        unscored=all_rows[all_rows.status!='scored'];assert not unscored.empty or len(all_rows)==len(d)
        p=[dict(seed=s,sample=i,archive=poses[s,i][0],member=poses[s,i][1],replica_seeds=[seed(ident,s,i,r) for r in range(3)]) for s,i in GRID]
        for v in p:
            for q in v['replica_seeds']:assert q not in unique_seeds;unique_seeds.add(q)
        groups.append(dict(input_id=ident,merged_group=winner.merged_group,mean_interface_dockq_sd=float(winner.mean_interface_dockq_sd),tokens=int(plan['tokens']),standard_residues=bool(plan['standard_residues']),equivalent_chains=bool(plan['equivalent_chains']),job=plan['job'],interfaces=interfaces,unscored_rows={str(k):int(v) for k,v in unscored.status.value_counts().items()},poses=p))
    assert len(unique_seeds)==299700 and len(groups)==222
    frozen=dict(source_snapshot_sha256=audit['train_snapshot_sha256'],source_index_sha256=sha(INDEX),inventory_sha256=sha(INVENTORY),candidate_scores_sha256=sha(D/'candidate_scores.csv'),interface_variation_sha256=sha(D/'interface_variation.csv'),selection='population SD per scored interface, equal-interface arithmetic mean per input, max per merged Train group, exact ties ascending input_id',groups=groups,original_poses=99900,predictions=299700,replicas=3,lag_ns=1000,propagation_steps=1,denoising_steps=200,passes=4,unscored_snapshot_status={str(k):int(v) for k,v in raw[raw.status!='scored'].status.value_counts().items()},selected_unscored_status={str(k):int(v) for k,v in unscored_counts.items()})
    atomic(D/'selection.json',frozen);(D/'selection.sha256').write_text(sha(D/'selection.json')+'\n');print(json.dumps(dict(groups=len(groups),inputs=len(inputs),poses=99900,predictions=299700,tokens_min=int(chosen.tokens.min()),tokens_max=int(chosen.tokens.max()),tokens_mean=float(chosen.tokens.mean()),nonstandard=int((~chosen.standard_residues).sum()),selected_interfaces=int(chosen.scored_interfaces.sum()),selected_unscored_status=frozen['selected_unscored_status'],all_unscored_status=frozen['unscored_snapshot_status'])),flush=True)


if __name__=='__main__':select()
