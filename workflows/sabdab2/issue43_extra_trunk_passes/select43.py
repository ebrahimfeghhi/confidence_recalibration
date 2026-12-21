"""Freeze the low/high agreement seed pairs for #43, including original archive provenance."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse,gzip,hashlib,json,sys,collections
import numpy as np

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
A=F/'training_ready/pose-to-pose-dockq-15seeds';B=F/'training_ready/issue41-bioemu2-cluster222';D=F/'training_ready/issue43-extra-trunk-passes'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def select(task):
    g,mode=task
    ident=g['input_id'];path=A/'train'/f'{ident}.npz'
    with gzip.open(A/'plans'/f'{ident}.json.gz','rt') as f:plan=json.load(f)
    digest=plan.pop('source_hash');assert digest==hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest() and plan['split']=='train'
    with np.load(path,allow_pickle=False) as z:
        assert str(z['source_hash'])==digest
        m=z['dockq'];seeds=z['seed_ids'];samples=z['sample_ids'];interfaces=z['interfaces'].tolist();archive_hashes=json.loads(str(z['archive_sha256_json']));pairs=z['model_chain_pairs'];d=z['native_dockq'];q=z['shipped_iptm'];no_contact=z['no_contact_reference']
    assert list(zip(seeds,samples))==[(s,i) for s in range(500000,500015) for i in range(30)]
    index={tuple(k):j for j,k in enumerate(interfaces)};assert len(index)==len(g['interfaces'])
    for i in g['interfaces']:
        j=index[(i['instance'],*i['reference_pair'])];assert np.array_equal(pairs[j],i['model_pairs']) and np.allclose(d[j],i['dockq'],atol=1e-6,rtol=0) and np.allclose(q[j],i['iptm'],atol=2e-15,rtol=0)
    assert m.shape==(len(interfaces),450,450) and np.isfinite(m).all()
    upper=np.triu_indices(30,1);by_seed=[];per_interface=[]
    for k in range(15):
        sl=slice(k*30,(k+1)*30);a=m[:,sl,sl].astype(float);vals=(a[:,upper[0],upper[1]]+a[:,upper[1],upper[0]])*.5;assert np.isfinite(vals).all()
        v=vals.mean(1);per_interface.append(v.tolist());by_seed.append(float(v.mean()))
    kinds=[]
    for k in range(15):
        p=plan['poses'][k*30:(k+1)*30]
        assert len({v['archive'] for v in p})==1
        kinds.append('original_cached' if '/cache/' in p[0]['archive'] else ('archived_import' if any(v['member'].startswith('archived_') for v in p) else 'pose_only_generated'))
    eligible=[k for k in range(15) if mode=='all' or (mode=='cuda' and kinds[k]!='archived_import') or (mode=='cached' and kinds[k]=='original_cached')];assert len(eligible)>=5
    if mode=='cached':assert eligible==list(range(5))
    low=min(eligible,key=lambda k:(by_seed[k],k));high=max(eligible,key=lambda k:(by_seed[k],k));assert low!=high
    records=[]
    for label,k in [('low',low),('high',high)]:
        poses=plan['poses'][k*30:(k+1)*30];assert all(p['seed']==500000+k for p in poses) and all(p=={'seed':v['seed'],'sample':v['sample'],'archive':v['archive'],'member':v['member']} for p,v in zip(poses,g['poses'][k*30:(k+1)*30]));archive=F/poses[0]['archive'];assert all(p['archive']==poses[0]['archive'] for p in poses)
        assert sha(archive)==archive_hashes[poses[0]['archive']]
        kind=kinds[k]
        v={};meta=archive.parent/'verified.json'
        if kind=='original_cached':v=json.loads(meta.read_text());assert v['passes']==10 and v['seed']==500000+k and v['pose_archive_sha256']==archive_hashes[poses[0]['archive']]
        records.append(dict(label=label,seed=500000+k,baseline_agreement=by_seed[k],baseline_per_interface=per_interface[k],archive=poses[0]['archive'],archive_sha256=archive_hashes[poses[0]['archive']],archive_kind=kind,original_metadata=v,original_poses=poses,baseline_native_dockq=d[:,k*30:(k+1)*30].astype(float).tolist(),baseline_iptm=q[:,k*30:(k+1)*30].astype(float).tolist(),baseline_no_contact=no_contact[:,k*30:(k+1)*30].tolist()))
    return dict(input_id=ident,merged_group=g['merged_group'],tokens=g['tokens'],job=g['job'],standard_residues=g['standard_residues'],interfaces=interfaces,all_seed_agreement=by_seed,all_seed_archive_kinds=kinds,eligible_seed_ids=[500000+k for k in eligible],flat=by_seed[low]==by_seed[high],chosen=records,plan_sha256=digest)


def main(mode):
    D.mkdir(exist_ok=True);s=B/'selection.json';assert sha(s)==(B/'selection.sha256').read_text().strip();g=json.loads(s.read_text())['groups'];assert len(g)==222
    with ProcessPoolExecutor(max_workers=6) as p:rows=list(p.map(select,((gg,mode) for gg in g),chunksize=2))
    assert len({r['input_id'] for r in rows})==222
    kinds=collections.Counter(c['archive_kind'] for r in rows for c in r['chosen']);print('kinds',kinds,'flat',sum(r['flat'] for r in rows),'tokens',min(r['tokens'] for r in rows),max(r['tokens'] for r in rows))
    v=dict(eligible_seed_mode=mode,selection41_sha256=sha(s),agreement_plan_index_sha256=sha(A/'plan_index.json'),inputs=rows,seed_pairs=222,selected_seeds=444,poses=13320);p=D/({'all':'selection.json','cuda':'selection_cuda.json','cached':'selection_cached.json'}[mode]);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');p.with_suffix('.sha256').write_text(sha(p)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group();m.add_argument('--cuda-only',action='store_true');m.add_argument('--cached-only',action='store_true');a=p.parse_args();main('cached' if a.cached_only else 'cuda' if a.cuda_only else 'all')
