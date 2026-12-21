"""Freeze 3 Train ranking failures, plus 10 random contacted poses per interface."""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import subprocess as sp
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HOME=Path.home();F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight';D=F/'training_ready/bioemu2-three-interface-probe';PREV=F/'training_ready/bioemu2-native-pilot33'
sys.path.insert(0,str(PREV));from prepare33 import parse_cif,sha,atomic,read_idx,field,conditioning
NATIVE=F/'training_ready/bioemu2-native-benchmark32/source/cpp/featurise/bioemu2-featurise'
BACKEND=PREV/'optimized/source/cf-bioemu2';WEIGHTS=F/'training_ready/bioemu2-native-benchmark31/weights/af3am-bioemu2'
RNG_SEED=20261220;LAG=1000


def seed(cid,label,r):return int.from_bytes(hashlib.sha256(f'bioemu2-three-interface-v1|{cid}|{label}|{LAG}|{r}'.encode()).digest()[:6],'big')


def interface_mask(coords,pair):
    chains=[[k for k in coords if k[0]==c] for c in pair];selected=set()
    for own,other in (chains,chains[::-1]):
        xyz=np.array([coords[k] for k in own]);partner=np.array([coords[k] for k in other]);near=cKDTree(partner).query(xyz,k=1)[0]<8
        selected.update((k[0],k[1],'CA') for k,v in zip(own,near) if v)
    return sorted(selected)


def extract(row,path):
    archive=F/str(row.pose_archive);raw=sp.check_output(['tar','--zstd','-xOf',str(archive),str(row.pose_member)],timeout=60);path.write_bytes(raw)
    keys,names,xyz=parse_cif(raw);coords=dict(zip(keys,xyz));pair=[str(row.model_chain1),str(row.model_chain2)];mask=interface_mask(coords,pair)
    return dict(keys=keys,names=names,coords=coords,mask=mask,pair=pair,sha=sha(path))


def run():
    D.mkdir(exist_ok=True);(D/'inputs').mkdir(exist_ok=True)
    initial=pd.read_csv(D/'selected_interfaces.csv');assert len(initial)==3
    source=F/'train_pose15/sabdab2_train_val_master.csv';cols=['split','input_id','instance','seed','sample_id','ref_chain1','ref_chain2','model_chain1','model_chain2','dockq','iptm','status','mapping_method','pose_archive','pose_member'];chunks=[]
    for part in pd.read_csv(source,usecols=cols,chunksize=250000):chunks.append(part[(part.split=='train')&(part.input_id.isin(initial.input_id))&(part.seed>=500000)&(part.seed<500018)])
    rows=pd.concat(chunks,ignore_index=True);inv=json.loads((F/'train_pose15/inventory_train_val.json').read_text());rng=np.random.default_rng(RNG_SEED);groups=[]
    for selected in initial.itertuples(index=False):
        cid=selected.instance;dest=D/'inputs'/cid;dest.mkdir(exist_ok=True)
        part=rows[(rows.instance==cid)&(rows.input_id==selected.input_id)&(rows.ref_chain1==selected.ref_chain1)&(rows.ref_chain2==selected.ref_chain2)&(rows.status=='scored')].sort_values(['seed','sample_id']).reset_index(drop=True)
        assert len(part)==540 and not part.duplicated(['seed','sample_id']).any() and (part.groupby('seed').size()==30).all()
        best_i=int(part.iptm.idxmax());best_d=int(part.dockq.idxmax());assert best_i!=best_d
        assert tuple(part.loc[best_i,['seed','sample_id']])==(selected.seed,selected.sample_id) and tuple(part.loc[best_d,['seed','sample_id']])==(selected.oracle_seed,selected.oracle_sample_id)
        schedule=[('iptm_top',best_i),('dockq_oracle',best_d)];pool=np.array([i for i in range(len(part)) if i not in (best_i,best_d)]);permuted=rng.permutation(pool);exclusions=[];poses={};parsed={}
        for label,i in schedule:
            row=part.iloc[i];p=extract(row,dest/f'{label}.cif');assert len(p['mask'])>=3;parsed[label]=p;poses[label]=row.to_dict()
        for i in permuted:
            label=f'random{len(poses)-1:02d}';row=part.iloc[i];p=extract(row,dest/f'{label}.cif')
            if len(p['mask'])<3:
                exclusions.append(dict(seed=int(row.seed),sample_id=int(row.sample_id),reason='fewer_than_three_interface_CA'));continue
            parsed[label]=p;poses[label]=row.to_dict()
            if len(poses)==12:break
        assert len(poses)==12
        model=inv['inputs'][selected.input_id];job_src=Path(model['job']);job_entries=json.loads(job_src.read_text())[0]['sequences'];seqs=[]
        for entry in job_entries:
            a=entry['proteinChain'];ids=a['id'] if isinstance(a['id'],list) else [a['id']];msa=Path(a['unpairedMsaPath']).read_text()
            for c in ids:seqs.append(dict(protein=dict(id=c,sequence=a['sequence'],unpairedMsa=msa,pairedMsa='',templates=[])))
        job=dest/'job.json';atomic(job,dict(name=cid,modelSeeds=[1],sequences=seqs,dialect='alphafold3',version=2));base=dest/'base_features'
        if not (base/'model.idx').exists():
            with (dest/'featurise.log').open('wb') as log:sp.run([str(NATIVE),str(base),f'--job={job}',f'--propagate-from={dest}/iptm_top.cif',f'--ccd={HOME}/common/components.cif','--samples=1',f'--lag-ns={LAG}','--propagation-steps=1','--mode=equilibrium'],stdout=log,stderr=sp.STDOUT,timeout=150,check=True)
        idx=read_idx(base);assert float(idx['meta/dt'][2])==LAG*1000 and int(idx['meta/propagation_steps'][2])==1
        atoms=json.loads((base/'confidence.template.json').read_text())['atoms'];keys=[(a[1],int(a[2]),a[4]) for a in atoms];lookup={k:i for i,k in enumerate(keys)};assert len(keys)==len(lookup);starts=[]
        for label,p in parsed.items():
            assert set(keys)<=set(p['coords']) and all(k[2]=='OXT' for k in set(p['coords'])-set(keys))
            starts.append(np.asarray([p['coords'][k] for k in keys],dtype=np.float32));poses[label].update(mask_indices=[lookup[k] for k in p['mask']],source_sha256=p['sha'],model_pair=p['pair']);assert len(poses[label]['mask_indices'])>=3
        padded=int(idx['meta/atoms'][2]);x0,cond=conditioning(starts[0],padded);raw=(base/'model.bin').read_bytes();assert np.array_equal(field(raw,idx,'x0'),x0.ravel());np.testing.assert_allclose(field(raw,idx,'coords_cond'),cond.ravel(),atol=2e-5,rtol=0)
        np.save(dest/'starts.npy',np.stack(starts),allow_pickle=False)
        g=dict(complex_id=cid,input_id=selected.input_id,reference_pair=[selected.ref_chain1,selected.ref_chain2],tokens=int(model['tokens']),atoms=len(keys),padded_atoms=padded,pose_order=list(poses),poses=poses,random_exclusions=exclusions,starts_sha256=sha(dest/'starts.npy'),base_feature_sha256={q.name:sha(q) for q in base.iterdir() if q.is_file()},candidate_count=540)
        atomic(dest/'ready.json',g);groups.append(g);print(cid,'poses',len(poses),'random exclusions',len(exclusions),flush=True)
    rngs=[seed(g['complex_id'],l,r) for g in groups for l in g['pose_order'] for r in range(3)];assert len(rngs)==len(set(rngs))==108
    m=dict(groups=groups,lag_ns=LAG,replicas=3,denoising_steps=200,passes=4,random_seed=RNG_SEED,predictions=108,native_binary_sha256=sha(BACKEND),weights_sha256=sha(WEIGHTS/'bioemu2.int8.bin.zst'))
    atomic(D/'manifest.json',m);(D/'manifest.sha256').write_text(sha(D/'manifest.json')+'\n');print('READY',len(groups),'interfaces, 36 poses, 108 predictions',flush=True)


if __name__=='__main__':run()
