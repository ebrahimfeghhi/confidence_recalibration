"""CPU preflight: exact 450-pose coordinate mapping, frozen per-interface masks and native features."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from select41 import D,F,HOME,GRID,sha,atomic

PREV=F/'training_ready/bioemu2-native-pilot33';BANK=F/'training_ready/issue34-full-features/shards';GEOMETRY=F/'training_ready/issue36-full-geometry/shards'
sys.path.insert(0,str(PREV));from prepare33 import parse_cif,archive_records,read_idx,field,conditioning
NATIVE=F/'training_ready/bioemu2-native-benchmark32/source/cpp/featurise/bioemu2-featurise';BACKEND=PREV/'optimized/source/cf-bioemu2';WEIGHTS=F/'training_ready/bioemu2-native-benchmark31/weights/af3am-bioemu2'
CG=Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice')
RESERVE=100_000_000_000


def quota_headroom():
    row=next(l.split() for l in sp.check_output(['quota','-w'],text=True).splitlines() if '/dev/' in l)
    return (int(row[3])-int(row[1].rstrip('*')))*1024


def resources(previous):
    now=time.monotonic();ram=int((CG/'memory.current').read_text());cpu=int((CG/'cpu.stat').read_text().splitlines()[0].split()[1]);avail=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:'));host=np.asarray([int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:9]])
    cores=0.;free=float(os.cpu_count())
    if previous:
        dt=now-previous[0];cores=(cpu-previous[1])/1e6/dt;delta=host-previous[2];free-=(delta.sum()-delta[3]-delta[4])/os.sysconf('SC_CLK_TCK')/dt
    assert ram<190e9 and avail>200e9 and cores<64 and free>50,(ram,avail,cores,free)
    assert quota_headroom()>RESERVE
    return (now,cpu,host),dict(account_ram_bytes=ram,host_available_bytes=avail,account_cores=cores,host_free_cores=free,quota_headroom_bytes=quota_headroom())


def release_cache(path):
    if hasattr(os,'posix_fadvise'):
        with path.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)


def msa_query(text):
    lines=text.splitlines();assert lines and lines[0].startswith('>');seq=[]
    for line in lines[1:]:
        if line.startswith('>'):break
        seq.append(line.strip())
    return ''.join(c for c in ''.join(seq) if not c.islower() and c not in '.-')


def interface_mask(xyz,raw_chain,raw_ca,pair):
    a,b=pair;aa=raw_chain[a];bb=raw_chain[b];x=xyz[aa];y=xyz[bb]
    close_a=cKDTree(y).query(x,k=1)[0]<8.;close_b=cKDTree(x).query(y,k=1)[0]<8.
    return np.unique(np.concatenate([raw_ca[aa[close_a]],raw_ca[bb[close_b]]])).astype(np.int32)


def stage(group):
    ident=group['input_id'];target=D/'inputs'/ident
    if (target/'ready.json').exists():return json.loads((target/'ready.json').read_text())
    tmp=D/'inputs'/f'.{ident}.{os.getpid()}.part';tmp.mkdir(exist_ok=False);began=time.monotonic()
    try:
        interfaces=group['interfaces'];pose_plan=group['poses'];assert len(pose_plan)==450
        with np.load(BANK/f'{ident}.npz',allow_pickle=False) as n:
            checksums=json.loads(str(n['archive_sha256_json']))
        with np.load(GEOMETRY/ident/'metadata.npz',allow_pickle=False) as n:
            assert list(zip(n['seed_ids'],n['sample_ids']))==GRID
            index={tuple(k):i for i,k in enumerate(n['interfaces'].tolist())}
            assert len(index)==len(interfaces)
            for interface in interfaces:
                key=(interface['instance'],*interface['reference_pair']);i=index[key]
                assert np.array_equal(n['model_pairs'][i],interface['model_pairs']) and np.allclose(n['native_dockq'][i],interface['dockq'],atol=1e-12,rtol=0) and np.allclose(n['shipped_iptm'][i],interface['iptm'],atol=1e-12,rtol=0)
        archives=defaultdict(dict)
        for i,p in enumerate(pose_plan):assert (p['seed'],p['sample'])==GRID[i];archives[p['archive']][p['member']]=i
        assert len(archives)==15 and all(len(v)==30 for v in archives.values()) and set(archives)==set(checksums)
        source_job=Path(group['job']);seqs=[];msa_proof={}
        for entry in json.loads(source_job.read_text())[0]['sequences']:
            q=entry['proteinChain'];ids=q['id'] if isinstance(q['id'],list) else [q['id']];msa_path=Path(q['unpairedMsaPath']);msa=msa_path.read_text();assert msa_query(msa)==q['sequence'],(ident,msa_path)
            for c in ids:
                seqs.append(dict(protein=dict(id=c,sequence=q['sequence'],unpairedMsa=msa,pairedMsa='',templates=[])));msa_proof[c]=dict(sequence_sha256=hashlib.sha256(q['sequence'].encode()).hexdigest(),msa_sha256=sha(msa_path),source=str(msa_path))
        assert sum(len(x['protein']['sequence']) for x in seqs)==group['tokens']
        job=tmp/'job.json';atomic(job,dict(name=ident,modelSeeds=[1],sequences=seqs,dialect='alphafold3',version=2));features=tmp/'base_features'
        pairs_per_pose=[[tuple(x['model_pairs'][i]) for x in interfaces] for i in range(450)];masks=[None]*450;source_hashes=[None]*450;starts=None;native_keys=None;raw_keys=None;raw_names=None;permutation=None;raw_chain=None;raw_ca=None;seen=set();extras=set()
        for rel,members in archives.items():
            path=F/rel;assert sha(path)==checksums[rel],(ident,rel,'archive checksum changed')
            for i,raw in archive_records(path,members):
                assert i not in seen;seen.add(i);source_hashes[i]=hashlib.sha256(raw).hexdigest();keys,names,xyz=parse_cif(raw)
                if native_keys is None:
                    assert i==0,(ident,i)
                    start=tmp/'first.cif';start.write_bytes(raw)
                    with (tmp/'featurise.log').open('wb') as log:sp.run([str(NATIVE),str(features),f'--job={job}',f'--propagate-from={start}',f'--ccd={HOME}/common/components.cif','--samples=1','--lag-ns=1000','--propagation-steps=1','--mode=equilibrium'],stdout=log,stderr=sp.STDOUT,check=True,timeout=180)
                    idx=read_idx(features);assert float(idx['meta/dt'][2])==1e6 and int(idx['meta/propagation_steps'][2])==1 and int(idx['meta/is_dynamics_conditioned'][2])==1
                    atoms=json.loads((features/'confidence.template.json').read_text())['atoms'];native_keys=[(a[1],int(a[2]),a[4]) for a in atoms];native_names=[a[3] for a in atoms];assert len(native_keys)==len(set(native_keys))
                    native_lookup={k:j for j,k in enumerate(native_keys)};padded=int(idx['meta/atoms'][2]);starts=np.lib.format.open_memmap(tmp/'starts.npy',mode='w+',dtype='<f4',shape=(450,len(native_keys),3))
                if keys!=raw_keys:
                    lookup={k:j for j,k in enumerate(keys)};missing=set(native_keys)-set(keys);extra=set(keys)-set(native_keys)
                    assert not missing,(ident,i,'missing native atoms',sorted(missing)[:20]);assert all(k[2]=='OXT' or (k[2]=='CG' and names[lookup[k]]=='UNK') for k in extra),(ident,i,'extra atoms',sorted(extra)[:20]);extras|=extra
                    permutation=np.array([lookup[k] for k in native_keys]);assert [names[j] for j in permutation]==native_names,(ident,i,'residue name mismatch')
                    raw_chain={c:np.array([j for j,k in enumerate(keys) if k[0]==c]) for c in {k[0] for k in keys}}
                    raw_ca=np.array([native_lookup[(k[0],k[1],'CA')] for k in keys],dtype=np.int32);raw_keys=keys;raw_names=names
                else:assert names==raw_names,(ident,i,'residue identity changed')
                x=xyz[permutation].astype(np.float32);starts[i]=x
                if i==0:
                    x0,cond=conditioning(x,padded);binary=(features/'model.bin').read_bytes();assert np.array_equal(field(binary,idx,'x0'),x0.ravel());np.testing.assert_allclose(field(binary,idx,'coords_cond'),cond.ravel(),atol=2e-5,rtol=0)
                computed={pair:interface_mask(xyz,raw_chain,raw_ca,pair) for pair in set(pairs_per_pose[i])};masks[i]=[computed[pair] for pair in pairs_per_pose[i]]
            release_cache(path)
        assert seen==set(range(450)) and starts is not None;starts.flush();del starts
        counts=np.asarray([[len(x) for x in r] for r in masks],dtype=np.int32);offsets=np.r_[0,np.cumsum(counts.ravel(),dtype=np.int64)];flat=np.concatenate([x for r in masks for x in r]).astype(np.int32) if offsets[-1] else np.empty(0,np.int32)
        np.save(tmp/'mask_offsets.npy',offsets,allow_pickle=False);np.save(tmp/'mask_indices.npy',flat,allow_pickle=False);np.save(tmp/'mask_counts.npy',counts,allow_pickle=False)
        atomic(tmp/'source_pose_hashes.json',source_hashes)
        n_atoms=len(native_keys);record=dict(input_id=ident,merged_group=group['merged_group'],tokens=group['tokens'],atoms=n_atoms,padded_atoms=padded,interfaces=len(interfaces),original_poses=450,endpoints=1350,empty_masks=int((counts==0).sum()),too_small_masks=int(((counts>0)&(counts<3)).sum()),standard_residues=group['standard_residues'],extra_terminal_atoms=[list(k) for k in sorted(extras) if k[2]=='OXT'],extra_unknown_residue_atoms=[list(k) for k in sorted(extras) if k[2]=='CG'],msa_proof=msa_proof,archive_sha256=checksums,features_sha256={p.name:sha(p) for p in features.iterdir() if p.is_file()},starts_sha256=sha(tmp/'starts.npy'),mask_offsets_sha256=sha(tmp/'mask_offsets.npy'),mask_indices_sha256=sha(tmp/'mask_indices.npy'),mask_counts_sha256=sha(tmp/'mask_counts.npy'),source_pose_hashes_sha256=sha(tmp/'source_pose_hashes.json'),result_coordinate_bytes=450*3*n_atoms*3*4,seconds=time.monotonic()-began)
        atomic(tmp/'ready.json',record);assert not target.exists();tmp.rename(target);print(ident,group['tokens'],n_atoms,'undefined',record['empty_masks']+record['too_small_masks'],f'{record["seconds"]:.1f}s',flush=True);return record
    except BaseException:
        # Preserve diagnostic log but reclaim only this uncommitted, self-generated preflight directory.
        if (tmp/'featurise.log').exists():shutil.copy2(tmp/'featurise.log',D/'inputs'/f'{ident}.failed-featurise.log')
        shutil.rmtree(tmp,ignore_errors=True);raise


def main():
    selection_path=D/'selection.json';assert sha(selection_path)==(D/'selection.sha256').read_text().strip();selection=json.loads(selection_path.read_text());groups=selection['groups'];assert len(groups)==222
    (D/'inputs').mkdir(exist_ok=True);start=time.time();rough=sum(g['tokens']*12*3*4*450*4 for g in groups);assert quota_headroom()>RESERVE+rough*1.5,(quota_headroom(),rough)
    # Start flagged unknown-residue inputs and largest structures first; no representative is substituted.
    ordered=sorted(groups,key=lambda g:(g['standard_residues'],-g['tokens']))
    ready=[];errors=[];prev=None
    with ProcessPoolExecutor(max_workers=12) as pool:
        futures={pool.submit(stage,g):g['input_id'] for g in ordered}
        while futures:
            done,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
            prev,stats=resources(prev)
            for f in done:
                ident=futures.pop(f)
                try:ready.append(f.result())
                except Exception as e:errors.append(dict(input_id=ident,error=repr(e)))
            atomic(D/'preflight_progress.json',dict(ready=len(ready),expected=222,errors=errors,elapsed_seconds=time.time()-start,**stats));print('Preflight',len(ready),'/222; errors',len(errors),flush=True)
    if errors:raise RuntimeError(f'Preflight failures: {errors}')
    assert len(ready)==222
    coordinate_bytes=sum(r['result_coordinate_bytes'] for r in ready);input_bytes=sum(p.stat().st_size for p in (D/'inputs').rglob('*') if p.is_file());overhead=10_000_000_000+sum(r['interfaces']*450*3*8 for r in ready);required=coordinate_bytes+overhead;assert quota_headroom()>RESERVE+required,(quota_headroom(),required)
    v=json.loads((PREV/'run/optimization_validation/validation.json').read_text());assert v['accepted'] and sha(BACKEND)==v['optimized_binary_sha256']
    # Estimate per-propagation time using measured direct records at nearby token sizes.
    manifest=dict(selection_sha256=sha(selection_path),inputs=sorted(ready,key=lambda r:r['input_id']),original_poses=99900,predictions=299700,lag_ns=1000,replicas=3,propagation_steps=1,denoising_steps=200,passes=4,native_binary_sha256=sha(BACKEND),weights_sha256=sha(WEIGHTS/'bioemu2.int8.bin.zst'),result_coordinate_bytes=coordinate_bytes,input_bytes=input_bytes,projected_overhead_bytes=overhead,required_free_bytes=required,quota_headroom_bytes=quota_headroom(),reserve_bytes=RESERVE,empty_interface_masks=sum(r['empty_masks'] for r in ready),too_small_masks=sum(r['too_small_masks'] for r in ready),preflight_seconds=time.time()-start)
    atomic(D/'manifest.json',manifest);(D/'manifest.sha256').write_text(sha(D/'manifest.json')+'\n');print('READY',json.dumps({k:v for k,v in manifest.items() if k!='inputs'}),flush=True)


if __name__=='__main__':main()
