"""Extract only the selected original AutoHMD simulations and calculate shared-mask iRMSD."""
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path,PurePosixPath
import csv
import gzip
import hashlib
import json
import re
import shutil
import subprocess as sp
import sys
import tarfile
import tempfile
import time

import mdtraj as md
import numpy as np

from Bio.SeqUtils import seq1
from download_trajectories import free_quota,RESERVE
from prepare_inputs import sha,atomic,LABELS,CHAINS

ARCHIVES={'high-quality':'high_quality_packed_traj.tar.xz','incorrect':'incorrect_packed_traj.tar.xz'}
ALIASES={'ASH':'ASP','GLH':'GLU','HID':'HIS','HIE':'HIS','HIP':'HIS','HSD':'HIS','HSE':'HIS','HSP':'HIS','CYX':'CYS','CYM':'CYS','LYN':'LYS'}
CAPS={'ACE','NME','NHE','NH2'}


def safe_name(member):
    path=PurePosixPath(member.name);assert not path.is_absolute() and '..' not in path.parts
    return path.name


def extract_archive(root,label,manifest):
    original=root/'trajectory_archives'/ARCHIVES[label]
    assert original.with_name(original.name+'.verified.json').exists()
    expected={Path(g['poses'][label]['source']['member']).stem+'_hMD_replicates.tar.xz':g['complex_id'] for g in manifest['complexes']}
    dest=root/'autohmd_trajectories'/label;dest.mkdir(parents=True,exist_ok=True);found={}
    with tarfile.open(original,'r|xz') as archive:
        for member in archive:
            name=safe_name(member)
            if not member.isfile() or name not in expected:continue
            path=dest/name;source=archive.extractfile(member);digest=hashlib.sha256();assert name not in found
            if path.exists() and path.stat().st_size==member.size:
                for chunk in iter(lambda:source.read(8*1024**2),b''):digest.update(chunk)
                assert sha(path)==digest.hexdigest(),path
            else:
                assert free_quota()>=RESERVE+member.size,'Quota reserve prevents extracting archive'
                tmp=path.with_suffix('.part')
                with tmp.open('wb') as out:
                    for chunk in iter(lambda:source.read(8*1024**2),b''):out.write(chunk);digest.update(chunk)
                assert tmp.stat().st_size==member.size;tmp.replace(path)
            found[name]=dict(complex_id=expected[name],label=label,path=str(path.relative_to(root)),sha256=digest.hexdigest(),member=member.name,bytes=member.size)
    assert set(found)==set(expected),(label,set(expected)-set(found));atomic(dest/'archive_manifest.json',found)
    return list(found.values())


def map_topology(comp,top,root,label):
    source=root/'inputs'/comp['complex_id'];raw=json.loads((source/'residue_map.json').read_text());residues=list(top.residues);by_chain={c:[x for x in raw if x['chain']==c] for c in CHAINS};possible=[]
    assert len(raw)==len(residues),(comp['complex_id'],len(raw),len(residues))
    for order in permutations(CHAINS):
        ordered=[r for c in order for r in by_chain[c]]
        if all(t.name in CAPS or ALIASES.get(t.name,t.name)==r['resname'] for t,r in zip(residues,ordered)):
            possible.append((order,ordered))
    assert len(possible)==1,(comp['complex_id'],label,'ambiguous or mismatched prepared topology',len(possible));order,ordered=possible[0]
    ca={}
    for r,t in zip(ordered,residues):
        found=[a.index for a in t.atoms if a.name=='CA']
        if t.name in CAPS:assert not found
        else:assert len(found)==1,(comp['complex_id'],label,r,t.name)
        if found:ca[r['chain'],r['ordinal']]=found[0]
    template=json.loads((source/'base_features/confidence.template.json').read_text())['atoms'];primary=comp['mask_indices'][label]['all_atom'];model=[];dropped=[]
    for idx in primary:
        a=template[idx];key=(a[1],int(a[2]));assert a[4]=='CA'
        if key in ca:model.append((ca[key],idx))
        else:dropped.append(list(key))
    assert len(model)>=3;model.sort();md_idx,model_idx=map(list,zip(*model));reference=np.load(source/'starts.npy',allow_pickle=False)[LABELS.index(label),model_idx].astype(float)
    return dict(amber_chain_order=list(order),amber_atoms=md_idx,model_atoms=model_idx,dropped_original_ca=dropped,reference=reference,source_mask_count=len(primary))


def batch_rmsd(xyz,reference):
    y=xyz.astype(float);y-=y.mean(axis=1,keepdims=True);x=reference-reference.mean(0)
    u,_,vt=np.linalg.svd(np.einsum('tni,nj->tij',y,x));correction=np.repeat(np.eye(3)[None],len(y),axis=0);correction[:,2,2]=np.linalg.det(u@vt);r=u@correction@vt
    return np.sqrt(np.mean(np.sum((y@r-x)**2,axis=-1),axis=-1))


def process_pose(job):
    root,comp,entry=job;cid=comp['complex_id'];label=entry['label'];dest=root/'autohmd_scores'/cid/label;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
    archive=root/entry['path'];assert sha(archive)==entry['sha256'];temp_root=root/'autohmd_temp';temp_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp_root,prefix=cid+'-') as tmp:
        tmp=Path(tmp);files={}
        with tarfile.open(archive,'r|xz') as tar:
            for member in tar:
                name=safe_name(member)
                if not member.isfile() or not name.endswith(('.nc','.prmtop')):continue
                match=re.search(r'(?:^|_)rep([012])(?:_|\.)',name);assert match,name
                r=int(match[1]);ext=Path(name).suffix;key=(r,ext);assert key not in files
                assert free_quota()>=RESERVE+member.size,'Quota reserve prevents temporary extraction'
                path=tmp/f'rep{r}{ext}'
                with tar.extractfile(member) as source,path.open('wb') as output:shutil.copyfileobj(source,output,8*1024**2)
                assert path.stat().st_size==member.size;files[key]=path
        assert set(files)==set((r,ext) for r in range(3) for ext in ('.nc','.prmtop')),(cid,label,files)
        mapping=None;rows=[]
        for r in range(3):
            top=md.load_prmtop(str(files[r,'.prmtop']));m=map_topology(comp,top,root,label)
            if mapping is None:mapping=m
            else:assert m['model_atoms']==mapping['model_atoms'] and m['amber_atoms']==mapping['amber_atoms']
            scores=[]
            for traj in md.iterload(str(files[r,'.nc']),top=top,chunk=256,atom_indices=np.asarray(m['amber_atoms'],dtype=int)):
                scores.extend(batch_rmsd(traj.xyz*10.,m['reference']).tolist())
            assert len(scores)==5600 and np.isfinite(scores).all(),(cid,label,r,len(scores))
            for index,score in enumerate(scores,1):
                row=dict(method='autohmd_full',mask='shared_autohmd',complex_id=cid,label=label,replica=r,time_ns=index/80,irmsd=score);rows.append(row)
                if index%80==0:rows.append(dict(row,method='autohmd_1ns'))
        assert mapping is not None
        p=dest/'frames.csv.gz';tmp_file=p.with_suffix('.tmp')
        with gzip.open(tmp_file,'wt',newline='') as output:
            writer=csv.DictWriter(output,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        tmp_file.replace(p)
        mapping.pop('reference');rec=dict(complex_id=cid,label=label,trajectory_source=entry,frames_per_replica=5600,mapping=mapping,scalar_scores_sha256=sha(p),reference='original Zenodo starting PDB',ns_per_frame=.0125)
        atomic(dest/'complete.json',rec);print(cid,label,len(mapping['model_atoms']),'shared CA residues',flush=True);return rec


def combine(root,manifest):
    complete=[]
    for comp in manifest['complexes']:
        for label in LABELS:
            path=root/'autohmd_scores'/comp['complex_id']/label/'complete.json'
            if path.exists():complete.append(json.loads(path.read_text()))
    atomic(root/'autohmd_extraction_status.json',dict(complete=len(complete),expected=60))
    if len(complete)!=60:return False
    out=root/'autohmd_irmsd_frames.csv.gz';part=out.with_suffix('.tmp');masks={}
    with gzip.open(part,'wt') as target:
        for i,r in enumerate(complete):
            p=root/'autohmd_scores'/r['complex_id']/r['label']/'frames.csv.gz';assert sha(p)==r['scalar_scores_sha256'];masks.setdefault(r['complex_id'],{})[r['label']]=r['mapping']['model_atoms']
            with gzip.open(p,'rt') as source:
                header=source.readline()
                if i==0:target.write(header)
                shutil.copyfileobj(source,target)
    part.replace(out);atomic(root/'autohmd_shared_masks.json',masks);return True


def main(root):
    manifest=json.loads((root/'manifest.json').read_text());by={g['complex_id']:g for g in manifest['complexes']}
    for label in LABELS:
        outer=root/'trajectory_archives'/ARCHIVES[label];verified=outer.with_name(outer.name+'.verified.json')
        while not verified.exists():
            state=sp.run(['systemctl','--user','is-active','--quiet','autohmd-bioemu2-trajectory-download.service']).returncode
            if state!=0:raise RuntimeError(f'Download stopped before verification: {outer}')
            time.sleep(30)
        archive_manifest=root/'autohmd_trajectories'/label/'archive_manifest.json'
        entries=list(json.loads(archive_manifest.read_text()).values()) if archive_manifest.exists() else extract_archive(root,label,manifest)
        with ProcessPoolExecutor(max_workers=2) as pool:
            for result in pool.map(process_pose,[(root,by[e['complex_id']],e) for e in entries]):
                combine(root,manifest)
    assert combine(root,manifest)
    sp.run([str(HOME/'Protenix/.venv/bin/python'),str(root/'analyze.py'),str(root),str(root/'autohmd_analysis')],check=True)
    if (root/'run-direct/handoff.json').exists() and json.loads((root/'run-direct/handoff.json').read_text()).get('status')=='complete':
        sp.run([str(HOME/'Protenix/.venv/bin/python'),str(root/'analyze_direct.py'),str(root),str(root/'direct_analysis')],check=True)


if __name__=='__main__':main(Path(sys.argv[1]))
