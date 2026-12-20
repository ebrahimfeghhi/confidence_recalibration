"""Frozen #25 cohort adapter and native BioEmu2 coordinate/feature preparation."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

HOME=Path.home();REPO=HOME/'confidence_recalibration'
F=REPO/'extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue40-adaptive-bioemu2'
COHORT=HOME/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_cohort'
HIST=HOME/'bioemu2-issue24/cohort25-run'
PILOT=HOME/'bioemu2-issue24/review/workflows/sabdab2/bioemu2_pilot'
NATIVE=F/'training_ready/bioemu2-native-benchmark32'
WEIGHTS=F/'training_ready/bioemu2-native-benchmark31/weights/af3am-bioemu2'
PREV=F/'training_ready/bioemu2-native-pilot33'
sys.path.insert(0,str(PREV))
from prepare33 import sha,atomic,parse_cif,read_idx,field,conditioning,run_featuriser
LAGS=(10,70,250,500,1000,5000);LABELS=('acceptable','incorrect')
START=1797782601 # overwritten by deadline.json before preparation

def own_mask(coords,pair):
    a,b=pair
    keys=[[k for k in coords if k[0]==c] for c in pair]
    x=[np.array([coords[k] for k in v]) for v in keys]
    out=[]
    for i in (0,1):
        near=cKDTree(x[1-i]).query(x[i],k=1)[0]<8.
        out.extend((keys[i][j][0],keys[i][j][1],'CA') for j in np.flatnonzero(near))
    return sorted(set(out))

def rng_seed(ident,mode,lag,rep,label):
    msg=f'issue40-v1|{ident}|{mode}|{lag}|{rep}|{label}'.encode()
    return int.from_bytes(hashlib.sha256(msg).digest()[:6],'big')

def extract_pose(p,path):
    if 'coordinate_path' in p:
        src=Path(p['coordinate_path']);assert sha(src)==p['coordinate_sha256'];raw=src.read_bytes()
    else:
        archive=F/p['pose_archive'];assert sha(archive)==p['archive_sha256']
        raw=sp.check_output(['tar','--zstd','-xOf',str(archive),p['pose_member']],timeout=120)
        assert hashlib.sha256(raw).hexdigest()==p['coordinate_sha256']
    path.write_bytes(raw)
    keys,names,arr=parse_cif(raw);return keys,names,arr

def stage(e):
    start=time.monotonic();ident=e['pair_id'];dest=D/'inputs'/ident;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'ready.json').exists():return json.loads((dest/'ready.json').read_text())
    job=Path(e['job']);assert sha(job)==e['job_sha256']
    seqs=[]
    for item in json.loads(job.read_text())[0]['sequences']:
        entity=item['proteinChain'];ids=entity['id'] if isinstance(entity['id'],list) else [entity['id']]
        for c in ids:
            source=Path(entity['unpairedMsaPath'])
            expected=e['msa_unpaired'][c];assert sha(source)==expected['sha256'],(c,source)
            seq=entity['sequence'];assert hashlib.sha256(seq.encode()).hexdigest()==e['sequence_hash'][c]
            seqs.append(dict(protein=dict(id=c,sequence=seq,unpairedMsa=source.read_text(),pairedMsa='',templates=[])))
    assert sum(len(x['protein']['sequence']) for x in seqs)==e['tokens']
    native_job=dest/'job.json'
    atomic(native_job,dict(name=ident,modelSeeds=[e['poses']['acceptable']['seed']],sequences=seqs,dialect='alphafold3',version=2))
    originals={}
    for label in LABELS:
        p=e['poses'][label];k,n,xyz=extract_pose(p,dest/f'{label}.cif');coords=dict(zip(k,xyz))
        mask=own_mask(coords,e['model_pair'])
        if p.get('contact_ca_mask') is not None:assert mask==sorted(map(tuple,p['contact_ca_mask'])),(ident,label,len(mask),len(p['contact_ca_mask']))
        else:assert len(mask)==p['contact_ca_count']
        assert len(mask)>=3
        originals[label]=(k,n,xyz,coords,mask)
    base=dest/'base_features'
    if not (base/'model.idx').exists():run_featuriser(native_job,dest/'acceptable.cif',base)
    idx=read_idx(base);raw=(base/'model.bin').read_bytes()
    assert [float(idx[k][2]) for k in ('meta/dt','meta/is_dynamics_conditioned','meta/propagation_steps','meta/mode')]==[70000,1,1,1]
    atoms=json.loads((base/'confidence.template.json').read_text())['atoms'];keys=[(a[1],int(a[2]),a[4]) for a in atoms]
    assert len(keys)==e['atoms'] and len(keys)==len(set(keys)) and [a[0] for a in atoms]==list(range(len(keys)))
    padded=int(idx['meta/atoms'][2]);lookup={k:i for i,k in enumerate(keys)};starts=[];mask_ids={}
    for label in LABELS:
        orig,n,xyz,coords,mask=originals[label]
        assert set(keys)<=set(orig) and all(k[2]=='OXT' for k in set(orig)-set(keys)),(ident,label)
        start_xyz=np.array([coords[k] for k in keys],np.float32);assert np.isfinite(start_xyz).all()
        starts.append(start_xyz);mask_ids[label]=[lookup[k] for k in mask]
        assert len(mask_ids[label])==len(mask)
    x0,cond=conditioning(starts[0],padded)
    assert np.array_equal(field(raw,idx,'x0'),x0.ravel())
    np.testing.assert_allclose(field(raw,idx,'coords_cond'),cond.ravel(),atol=2e-5,rtol=0)
    np.save(dest/'starts.npy',np.stack(starts),allow_pickle=False)
    rec=dict(**e,mask_indices=mask_ids,padded_atoms=padded,starts_sha256=sha(dest/'starts.npy'),
             base_feature_sha256={p.name:sha(p) for p in base.iterdir() if p.is_file()},seconds=time.monotonic()-start)
    atomic(dest/'ready.json',rec);print(f'{ident}: {e["tokens"]} tokens, masks {list(map(len,mask_ids.values()))}, {rec["seconds"]:.2f}s',flush=True)
    return rec

def pilot_entry():
    p=json.loads((PILOT/'input_verification.json').read_text())
    v=json.loads((HIST/'pilot-pose-specific-verified.json').read_text())
    poses={}
    for label,src in zip(LABELS,('good','bad')):
        a=p['poses'][src];s=a['scores']['light']
        poses[label]=dict(seed=int(a['seed']),sample_id=int(a['sample']),dockq=float(s['dockq']),iptm=float(s['iptm']),
                          coordinate_path=a['coordinate_path'],coordinate_sha256=a['coordinate_sha256'],
                          contact_ca_count=v['pose_specific_CA_counts'][src])
    return dict(pair_id='pilot',round_id=0,group='rescue',original_group='A',input_id=p['input_id'],instance=p['instance'],
                model_pair=p['primary_model_chain_pair'],reference_pair=p['primary_reference_chain_pair'],antigen_chain=p['model_chain_by_role']['antigen'],
                job=p['job_path'],job_sha256=p['job_sha256'],tokens=sum(p['sequence_lengths'].values()),atoms=p['bioemu_topology_atoms'],
                msa_unpaired={c:m['unpaired'] for c,m in p['msa'].items()},sequence_hash=p['sequence_sha256'],poses=poses)

def prepare():
    D.mkdir(parents=True,exist_ok=True);(D/'inputs').mkdir(exist_ok=True)
    mf=COHORT/'cohort_manifest.json';m=json.loads(mf.read_text())
    roles={(r['instance'],r['reference_label_chain']):r['role'] for r in csv.DictReader((F/'msa_only_jobs/chain_roles.csv').open())}
    groups=[];exclusions=[]
    for round_ in m['rounds']:
        for g in ('A','B'):
            o=round_[g];rid=round_['round_id'];pid=f'r{rid:02d}-{g}'
            if not o['incorrect']['contact_ca_mask']:
                exclusions.append(dict(pair_id=pid,round_id=rid,group=g,input_id=o['input_id'],reason='incorrect_pose_zero_initial_8A_contacts'));continue
            role=[roles[o['reference_instance'],c] for c in o['reference_pair']]
            assert role.count('antigen')==1 and o['gap_milli']>=300
            poses={l:o[l] for l in LABELS}
            groups.append(dict(pair_id=pid,round_id=rid,group='rescue' if g=='A' else 'retention',original_group=g,input_id=o['input_id'],
             instance=o['reference_instance'],model_pair=o['model_pair'],reference_pair=o['reference_pair'],
             antigen_chain=o['model_pair'][role.index('antigen')],job=str(REPO/o['job']),job_sha256=o['job_sha256'],tokens=o['tokens'],
             atoms=o['bioemu_atoms'],msa_unpaired=o['msa_unpaired'],sequence_hash=o['model_chain_sequence_sha256'],poses=poses))
    groups.append(pilot_entry())
    assert Counter(x['group'] for x in groups)=={'rescue':49,'retention':47}
    assert len(groups)==len({x['input_id'] for x in groups})==96
    for g in groups:
        assert g['poses']['acceptable']['dockq']-g['poses']['incorrect']['dockq']>=.30-1e-10
        assert (g['poses']['acceptable']['iptm']<g['poses']['incorrect']['iptm'])==(g['group']=='rescue')
    seedlist=[rng_seed(g['pair_id'],mode,lag,r,l) for g in groups for mode,n in [('direct',10),('seq',3)] for lag in LAGS for r in range(n) for l in LABELS]
    assert len(seedlist)==len(set(seedlist))
    rng={'algorithm':'SHA-256 first 48 bits, issue40-v1|pair_id|mode|lag_ns|replica|pose_type; native per-step seed = base*7919 + step','count':len(seedlist),'sha256':hashlib.sha256(np.asarray(seedlist,dtype='<u8').tobytes()).hexdigest()}
    atomic(D/'cohort.json',dict(source_sha256=sha(mf),groups=groups,exclusions=exclusions,rng=rng))
    print('Frozen cohorts: rescue 49 incl. pilot; retention 47; exclusions 5',flush=True)
    # Stage smaller pilot first, then larger contexts first in bounded parallel preparation.
    pilot=stage(groups[-1]);pd=D/'inputs'/'pilot'
    lagproof=[]
    for lag in (3.5,5000):
        tmp=D/f'lagproof-{lag}'
        if not (tmp/'model.idx').exists():
            sp.run([str(NATIVE/'source/cpp/featurise/bioemu2-featurise'),str(tmp),f'--job={pd}/job.json',f'--propagate-from={pd}/acceptable.cif',f'--ccd={HOME}/common/components.cif','--samples=1',f'--lag-ns={lag}','--propagation-steps=1','--mode=equilibrium'],check=True,stdout=sp.DEVNULL,stderr=sp.STDOUT,timeout=150)
        actual=float(read_idx(tmp)['meta/dt'][2]);assert actual==lag*1000
        lagproof.append(dict(lag_ns=lag,actual_dt_ps=actual))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(stage,sorted(groups[:-1],key=lambda g:-g['tokens'])))
    rows.append(pilot);lookup={g['pair_id']:g for g in rows};ordered=[lookup[g['pair_id']] for g in groups]
    atomic(D/'manifest.json',dict(groups=ordered,exclusions=exclusions,source_sha256=sha(mf),rng=rng,lagproof=lagproof,
              native_binary_sha256=sha(NATIVE/'source/cf-bioemu2'),weight_sha256=sha(WEIGHTS/'bioemu2.int8.bin.zst'),steps=200,passes=4,direct_lags_ns=LAGS,direct_replicas=10,seq_steps=20,seq_replicas=3))
    (D/'manifest.sha256').write_text(sha(D/'manifest.json')+'\n')
    print('READY',len(ordered),'pairs',flush=True)

if __name__=='__main__':prepare()
