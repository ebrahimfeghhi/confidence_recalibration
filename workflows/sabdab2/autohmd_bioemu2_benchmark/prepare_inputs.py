"""CPU-only frozen input preparation for the original AutoHMD benchmark poses."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import subprocess as sp
import sys

from Bio.SeqUtils import seq1
import numpy as np
from scipy.spatial import cKDTree

HOME=Path.home()
F=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready'
NATIVE=F/'bioemu2-native-benchmark32/source/cpp/featurise/bioemu2-featurise'
BACKEND=F/'issue40-adaptive-bioemu2/seq_backend/source/cf-bioemu2'
WEIGHTS=F/'bioemu2-native-benchmark31/weights/af3am-bioemu2'
LABELS=('high-quality','incorrect')
CHAINS=('H','L','B')


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def atomic(path,value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def read_pdb(path):
    chains={c:{} for c in CHAINS};TER=set()
    for line in path.read_text().splitlines():
        if line.startswith('TER'):
            TER.add(line[21]);continue
        if not line.startswith(('ATOM  ','HETATM')):continue
        assert line.startswith('ATOM  ') and line[16]==' ',(path,line)
        c=line[21];resid=line[22:27];name=line[17:20].strip();atom=line[12:16].strip();element=line[76:78].strip().upper()
        assert c in CHAINS and element and seq1(name) in 'ACDEFGHIKLMNPQRSTVWY'
        entry=chains[c].setdefault(resid,dict(name=name,atoms={}))
        assert entry['name']==name and atom not in entry['atoms'],(path,c,resid,atom)
        point=np.array([float(line[j:j+8]) for j in (30,38,46)],dtype=np.float64)
        assert np.isfinite(point).all()
        entry['atoms'][atom]=(element,point,line)
    assert all(chains.values()) and TER==set(CHAINS)
    coords={};all_atoms=[];residue_map=[];breaks=[];cap_positions=set()
    for c,rs in chains.items():
        n=len(rs);previous=None
        for ordinal,(resid,entry) in enumerate(rs.items(),1):
            atoms=entry['atoms'];assert all(k in atoms for k in ('N','CA','C','O'))
            residue_map.append(dict(chain=c,ordinal=ordinal,original_id=resid.strip(),resname=entry['name']))
            if c=='B' and ordinal==1:cap_positions.add((c,ordinal))
            if ordinal==n:cap_positions.add((c,ordinal))
            if previous:
                last_id,last=previous;d=float(np.linalg.norm(last['atoms']['C'][1]-atoms['N'][1]));gap=int(resid[:4])-int(last_id[:4])>1
                if d>2.2 or gap:breaks.append(dict(chain=c,previous=ordinal-1,next=ordinal,distance_angstrom=d,numbering_gap=gap))
                # AutoHMD inserts TER at integer residue-number gaps, and caps fragment terminals.
                if gap:
                    cap_positions.add((c,ordinal-1))
                    if c=='B':cap_positions.add((c,ordinal))
            previous=(resid,entry)
            for atom,(element,xyz,line) in atoms.items():
                all_atoms.append((c,ordinal,element,xyz))
                if element not in ('H','D'):
                    coords[c,ordinal,atom]=(entry['name'],element,xyz,line)
    seqs={c:''.join(seq1(r['name']) for r in rs.values()) for c,rs in chains.items()}
    return seqs,coords,all_atoms,residue_map,breaks,cap_positions


def mask(all_atoms,heavy_only=False):
    groups=[]
    for antigen in (False,True):
        x=[(c,ordinal,xyz) for c,ordinal,el,xyz in all_atoms if (c=='B')==antigen and (not heavy_only or el not in ('H','D'))]
        groups.append(x)
    selected=set()
    for own,other in (groups,groups[::-1]):
        xyz=np.array([r[2] for r in own]);partner=np.array([r[2] for r in other])
        near=cKDTree(partner).query(xyz,k=1)[0]<8.0
        selected.update((c,ordinal,'CA') for (c,ordinal,_),keep in zip(own,near) if keep)
    return sorted(selected)


def write_pdb(path,coords):
    serial=0;lines=[]
    for chain in CHAINS:
        last=None
        for (c,ordinal,atom),(name,element,xyz,line) in coords.items():
            if c!=chain:continue
            serial+=1;last=(ordinal,name)
            # Preserve atom names and the original 3-decimal coordinates verbatim.
            lines.append(f'ATOM  {serial:5d} {line[12:16]} {name:>3s} {c}{ordinal:4d}    {line[30:54]}  1.00  0.00          {element:>2s}')
        assert last is not None
        serial+=1;lines.append(f'TER   {serial:5d}      {last[1]:>3s} {chain}{last[0]:4d}')
    path.write_text('\n'.join(lines)+'\nEND\n')


def idx_read(path):return {r[1]:r for line in path.read_text().splitlines() if len(r:=line.split())>=3}


def field(raw,idx,name):
    off,n=map(int,idx[name][2:]);return np.frombuffer(raw,dtype='<f4',count=n,offset=off*4)


def stage(args):
    root,cid,sources,msas=args;dest=root/'inputs'/cid;dest.mkdir(parents=True,exist_ok=True)
    ready=dest/'ready.json'
    if ready.exists():return json.loads(ready.read_text())
    originals={}
    for label in LABELS:
        p=sources[label];path=root/p['path'];assert sha(path)==p['sha256']
        originals[label]=read_pdb(path)
        write_pdb(dest/f'{label}.pdb',originals[label][1])
    seqs=originals[LABELS[0]][0];assert seqs==originals[LABELS[1]][0]
    assert originals[LABELS[0]][3]==originals[LABELS[1]][3]
    seq_entries=[];msa_records={}
    for chain in CHAINS:
        query=seqs[chain];key=hashlib.sha256(query.encode()).hexdigest();m=msas[key];path=root/m['path'];assert sha(path)==m['sha256'] and m['query']==query
        seq_entries.append(dict(protein=dict(id=chain,sequence=query,unpairedMsa=path.read_text(),pairedMsa='',templates=[])))
        msa_records[chain]=dict(query_sha256=key,msa_sha256=m['sha256'],rows=m['rows'],method=m['method'])
    job=dest/'job.json';atomic(job,dict(name=cid,modelSeeds=[1],sequences=seq_entries,dialect='alphafold3',version=2))
    base=dest/'base_features'
    if not (base/'model.idx').exists():
        with (dest/'featurise.log').open('wb') as log:
            sp.run([str(NATIVE),str(base),f'--job={job}',f'--propagate-from={dest}/{LABELS[0]}.pdb',f'--ccd={HOME}/common/components.cif','--samples=1','--lag-ns=1','--propagation-steps=70','--mode=equilibrium'],stdout=log,stderr=sp.STDOUT,timeout=150,check=True)
    idx=idx_read(base/'model.idx');assert float(idx['meta/dt'][2])==1000 and int(idx['meta/propagation_steps'][2])==70 and int(idx['meta/is_dynamics_conditioned'][2])==1
    atoms=json.loads((base/'confidence.template.json').read_text())['atoms'];keys=[(a[1],int(a[2]),a[4]) for a in atoms]
    assert len(keys)==len(set(keys)) and [a[0] for a in atoms]==list(range(len(keys)))
    lookup={k:i for i,k in enumerate(keys)};starts=[];masks={};details={}
    for label in LABELS:
        _,coords,all_atoms,_map,breaks,caps=originals[label]
        missing=set(keys)-set(coords);extra=set(coords)-set(keys)
        assert not missing,(cid,label,sorted(missing))
        assert all(key[2]=='OXT' for key in extra),(cid,label,sorted(extra))
        for a,k in zip(atoms,keys):assert coords[k][0]==a[3],(cid,label,k,coords[k][0],a[3])
        xyz=np.array([coords[k][2] for k in keys],dtype=np.float32);starts.append(xyz)
        primary=mask(all_atoms);heavy=mask(all_atoms,True);uncapped=[k for k in primary if k[:2] not in caps]
        assert min(map(len,(primary,heavy,uncapped)))>=3,(cid,label,len(primary),len(heavy),len(uncapped))
        masks[label]={name:[lookup[k] for k in keys_] for name,keys_ in [('all_atom',primary),('heavy_atom',heavy),('cap_excluded',uncapped)]}
        details[label]=dict(source=sources[label],normalized_pdb_sha256=sha(dest/f'{label}.pdb'),mask_counts={k:len(v) for k,v in masks[label].items()},extra_atoms=[list(k) for k in sorted(extra)],backbone_gaps=breaks,cap_targets=[list(k) for k in sorted(caps)])
    padded=int(idx['meta/atoms'][2]);x0=np.zeros((padded,3),dtype='<f4');x0[:len(keys)]=starts[0];raw=(base/'model.bin').read_bytes()
    assert np.array_equal(field(raw,idx,'x0'),x0.ravel()),cid
    cond=np.zeros_like(x0);xyz=starts[0].astype(np.float64);cond[:len(keys)]=xyz-xyz.mean(0)
    np.testing.assert_allclose(field(raw,idx,'coords_cond'),cond.ravel(),atol=2e-5,rtol=0)
    np.save(dest/'starts.npy',np.stack(starts),allow_pickle=False)
    atomic(dest/'residue_map.json',originals[LABELS[0]][3])
    rec=dict(complex_id=cid,labels=list(LABELS),chains_by_role={'antibody':['H','L'],'antigen':['B']},tokens=sum(map(len,seqs.values())),atoms=len(keys),padded_atoms=padded,sequences=seqs,msas=msa_records,mask_indices=masks,poses=details,starts_sha256=sha(dest/'starts.npy'),residue_map_sha256=sha(dest/'residue_map.json'),base_feature_sha256={x.name:sha(x) for x in base.iterdir() if x.is_file()})
    atomic(ready,rec);print(cid,rec['tokens'],{l:details[l]['mask_counts'] for l in LABELS},flush=True)
    return rec


def run(root):
    source_manifest=root/'source_manifest.json';sources=json.loads(source_manifest.read_text())['poses'];msas=json.loads((root/'msa_manifest.json').read_text());seqs=json.loads((root/'complex_sequences.json').read_text());by=defaultdict(dict)
    for p in sources:
        if p['primary_benchmark']:by[p['complex_id']][p['label']]=p
    assert len(by)==30 and all(set(x)==set(LABELS) for x in by.values())
    jobs=[];pending=[]
    for cid,poses in sorted(by.items()):
        missing=[c for c,q in seqs[cid].items() if hashlib.sha256(q.encode()).hexdigest() not in msas]
        if missing:pending.append(dict(complex_id=cid,missing_chains=missing));continue
        jobs.append((root,cid,poses,msas))
    errors=[];rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[(cid,pool.submit(stage,job)) for job in jobs for cid in [job[1]]]
        for cid,f in futures:
            try:rows.append(f.result())
            except Exception as e:errors.append(dict(complex_id=cid,error=repr(e)))
    status=dict(ready=len(rows),expected=30,pending=pending,errors=errors)
    atomic(root/'preflight_status.json',status);print(json.dumps(status),flush=True)
    if len(rows)==30 and not errors:
        seeds=[seed(g['complex_id'],label,r) for g in rows for label in LABELS for r in range(3)]
        assert len(seeds)==len(set(seeds))==180
        frozen=dict(complexes=sorted(rows,key=lambda g:g['complex_id']),source_manifest_sha256=sha(source_manifest),msa_manifest_sha256=sha(root/'msa_manifest.json'),native_binary_sha256=sha(BACKEND),weights_sha256=sha(WEIGHTS/'bioemu2.int8.bin.zst'),replicas=3,lag_ns=1,propagation_steps=70,denoising_steps=200,passes=4,rng_seeds=seeds)
        atomic(root/'manifest.json',frozen);(root/'manifest.sha256').write_text(sha(root/'manifest.json')+'\n')


def seed(cid,label,rep):return int.from_bytes(hashlib.sha256(f'autohmd-bioemu2-v1|{cid}|{label}|{rep}'.encode()).digest()[:6],'big')


if __name__=='__main__':run(Path(sys.argv[1]))
