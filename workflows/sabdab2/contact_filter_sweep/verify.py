"""Independent boundary, ranking and real-coordinate validations."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from count_contacts import load_plan, parse_pose, unique_contacts, atomic_json
from analyze import interface_rows


def synthetic():
    # Repeated atom contacts count each residue pair once; exactly 8 Å is absent.
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.]])
    z=np.array([[8.,0.,0.],[7.99,0.,0.],[0.,1.,0.],[0.,100.,0.]])
    r=np.array([0,0,1]);s=np.array([0,1,2,2]);a=(x,r,cKDTree(x));b=(z,s,cKDTree(z))
    ij=np.where(cdist(x,z)<8);expected=len(set(zip(r[ij[0]],s[ij[1]])))
    assert unique_contacts(a,b)==unique_contacts(b,a)==expected
    assert unique_contacts((x[:1],r[:1],cKDTree(x[:1])),(z[:1],s[:1],cKDTree(z[:1])))==0
    d=np.array([.10,.23,.49,.8]+[0.]*446);i=np.array([.9,.9,.8,.7]+[.1]*446);c=np.array([0,2,1,5]+[0]*446)
    seeds=np.repeat(np.arange(500000,500015),30);samples=np.tile(np.arange(30),15)
    rows,w=interface_rows(d,i,c,seeds,samples);r={x['method']:x for x in rows}
    assert w==0 and r['m0']['best_1']==.1 and r['m1']['best_1']==.23 and r['m1']['best_5']==.8 and r['m5']['best_1']==.8 and r['contacts']['best_1']==.8
    empty,_=interface_rows(d,i,np.zeros(450,dtype=int),seeds,samples)
    assert empty[1]['best_15']==0 and empty[1]['survivors']==0


def verify(fold,plan_root,cache,manifest,out):
    synthetic()
    index=json.loads((plan_root/'plan_index.json').read_text());entries={e['input_id']:e for e in index['inputs'] if e['split']=='train'}
    old=json.loads(manifest.read_text());observations=[]
    for round_ in old['rounds']:
        for g in ('A','B'):
            option=round_[g];entry=entries[option['input_id']];plan=load_plan(plan_root,entry)
            with np.load(cache/'counts'/f'{entry["input_id"]}.npz',allow_pickle=False) as data:
                i=data['interfaces'].tolist().index([option['reference_instance'],*sorted(option['reference_pair'])])
                for label in ('acceptable','incorrect'):
                    pose=option[label];j=next(j for j,p in enumerate(plan['poses']) if (p['seed'],p['sample'])==(pose['seed'],pose['sample_id']))
                    assert plan['poses'][j]['archive']==pose['pose_archive'] and plan['poses'][j]['member']==pose['pose_member']
                    assert sorted(plan['interfaces'][i]['model_pairs'][j])==sorted(option['model_pair'])
                    count=int(data['counts'][i,j]);assert (count>0)==(len(pose['contact_ca_mask'])>0)
                    observations.append({'round_id':round_['round_id'],'group':g,'label':label,'input_id':entry['input_id'],'chain_pair':option['model_pair'],'count':count,'pose':pose})
    zeros=[o for o in observations if not o['count']];assert len(zeros)==5
    rng=random.Random(20261227);checked=[]
    for row in zeros+rng.sample([o for o in observations if o['count']],10):
        pose=row['pose'];src=fold/pose['pose_archive']
        with src.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==pose['archive_sha256']
        raw=subprocess.check_output(['tar','--zstd','-xOf',str(src),pose['pose_member']],timeout=60)
        assert hashlib.sha256(raw).hexdigest()==pose['coordinate_sha256']
        pair=row['chain_pair'];chains=parse_pose(raw,set(pair));a,b=(chains[c] for c in pair)
        # Independent squared-distance calculation in small chunks.
        pairs=set()
        for start in range(0,len(a[0]),256):
            ii,jj=np.where(cdist(a[0][start:start+256],b[0],metric='sqeuclidean')<64)
            pairs.update(zip(a[1][ii+start].tolist(),b[1][jj].tolist()))
        assert len(pairs)==row['count']
        checked.append({k:v for k,v in row.items() if k!='pose'})
    result={'synthetic_checks':'passed','bioemu25_pose_mask_zero_status_matches':len(observations),'zero_contact_poses':len(zeros),'independent_brute_force_coordinate_checks':checked,'mismatches':0}
    atomic_json(out/'verification.json',result);print(json.dumps({k:v if k!='independent_brute_force_coordinate_checks' else len(v) for k,v in result.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=Path);p.add_argument('plan_root',type=Path);p.add_argument('cache',type=Path);p.add_argument('manifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args();verify(a.fold,a.plan_root,a.cache,a.manifest,a.out)
