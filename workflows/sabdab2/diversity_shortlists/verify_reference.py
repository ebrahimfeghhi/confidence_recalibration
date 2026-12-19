"""Validate cached directional pose DockQ against the independent OST implementation."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

import gemmi
import numpy as np

OST_PY=Path.home()/'miniconda3/envs/foldbench/bin/python'


def pair_pdb(source, chains, policy, output):
    structure=gemmi.read_structure(str(source));structure.setup_entities()
    result=gemmi.Structure();model=gemmi.Model('1')
    for label,chain in zip(('A','B'),chains,strict=True):
        new=gemmi.Chain(label)
        selected=[res for old in structure[0] for res in old if res.subchain==chain]
        if not selected:raise RuntimeError('Requested mapped label_asym_id absent')
        for i,res in enumerate(selected,1):
            r=res.clone();r.seqid=gemmi.SeqId(i,' ')
            if policy=='omit_terminal_OXT':
                for atom in list(r):
                    if atom.name=='OXT':r.remove_atom(atom.name,atom.altloc,atom.element)
            new.add_residue(r)
        model.add_chain(new)
    result.add_model(model);result.write_pdb(str(output))


def verify(fold,root,out):
    index=json.loads((root/'plan_index.json').read_text());entries=[e for e in index['inputs'] if e['split']=='train'];rng=random.Random(20261228)
    cases=[];found_mapping=False;found_undefined=False
    for e in rng.sample(entries,len(entries)):
        with np.load(root/'train'/f'{e["input_id"]}.npz',allow_pickle=False) as z:
            for i,iface in enumerate(z['interfaces']):
                matrix=z['dockq'][i];flags=z['no_contact_reference'][i];pairs=z['model_chain_pairs'][i];valid=np.flatnonzero(~flags)
                if len(valid)<2:continue
                if len(cases)<10:
                    a,b=rng.sample(valid.tolist(),2);cases.append((e,i,a,b,'random'))
                if not found_mapping:
                    a=valid[0];changed=[b for b in valid if not np.array_equal(pairs[a],pairs[b])]
                    if changed:cases.append((e,i,int(a),int(changed[0]),'equivalent-copy remapping'));found_mapping=True
                if not found_undefined and flags.any():cases.append((e,i,int(np.flatnonzero(flags)[0]),int(valid[0]),'undefined reference'));found_undefined=True
                if len(cases)>=10 and not any(c[-1]=='near threshold' for c in cases):
                    m=matrix.astype(np.float64);s=(m+m.T)/2;mask=(~flags)[:,None]&(~flags)[None,:]&np.triu(np.ones(s.shape,bool),1);delta=np.where(mask,np.abs(s-.23),np.inf);a,b=np.unravel_index(np.argmin(delta),s.shape);cases.append((e,i,int(a),int(b),'near threshold'))
                if len(cases)>=12 and found_mapping and found_undefined:break
        if len(cases)>=12 and found_mapping and found_undefined:break
    assert found_mapping and found_undefined
    with tempfile.TemporaryDirectory(prefix='dockq-reference-',dir=out) as temporary:
        temp=Path(temporary);spec=[]
        for case,(e,iface,a,b,reason) in enumerate(cases):
            ident=e['input_id'];plan=json.load(gzip.open(root/'plans'/f'{ident}.json.gz','rt'))
            with np.load(root/'train'/f'{ident}.npz',allow_pickle=False) as z:
                matrix=z['dockq'][iface];flags=z['no_contact_reference'][iface];pairs=z['model_chain_pairs'][iface];policy=str(z['atom_policy'][iface]);hashes=json.loads(str(z['archive_sha256_json']))
                paths=[]
                for p in (a,b):
                    pose=plan['poses'][p];archive=fold/pose['archive']
                    with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==hashes[pose['archive']]
                    raw=subprocess.check_output(['tar','--zstd','-xOf',str(archive),pose['member']],timeout=90)
                    cif=temp/f'{case}-{p}.cif';cif.write_bytes(raw);pdb=temp/f'{case}-{p}.pdb';pair_pdb(cif, pairs[p],policy,pdb);paths.append(str(pdb))
                spec.append({'input_id':ident,'interface':z['interfaces'][iface].tolist(),'pose_indices':[a,b],'seed_sample':[[int(z['seed_ids'][p]),int(z['sample_ids'][p])] for p in (a,b)],'model_pairs':[pairs[p].tolist() for p in (a,b)],'atom_policy':policy,'reason':reason,'reference_flags':[bool(flags[a]),bool(flags[b])],'cached':[float(matrix[a,b]),float(matrix[b,a])],'paths':paths})
        source=temp/'validation_spec.json';source.write_text(json.dumps(spec));dest=temp/'ost_results.json'
        code='''import json,sys
from ost import io
from ost.mol.alg.dockq import DockQ
cases=json.load(open(sys.argv[1]));out=[]
for c in cases:
    a,b=[io.LoadPDB(p) for p in c['paths']]
    directions=[DockQ(b,a,'A','B','A','B'),DockQ(a,b,'A','B','A','B')]
    out.append(directions)
json.dump(out,open(sys.argv[2],'w'))'''
        env={**os.environ,'LD_LIBRARY_PATH':str(OST_PY.parent.parent/'lib'),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''}
        subprocess.run([str(OST_PY),'-c',code,str(source),str(dest)],env=env,check=True,timeout=180)
        result=json.loads(dest.read_text());errors=[]
        for c,ost in zip(spec,result,strict=True):
            c.pop('paths');c['ost']=ost
            for j in range(2):
                assert (ost[j]['nnat']==0)==c['reference_flags'][j]
                if c['reference_flags'][j]:assert c['cached'][j]==0;continue
                err=abs(c['cached'][j]-ost[j]['DockQ']);errors.append(err)
                if err>.002:raise RuntimeError(f'OST directional disagreement {err}: {c}')
        audit={'pairs':len(spec),'defined_directions':len(errors),'undefined_directions':2*len(spec)-len(errors),'max_absolute_difference_ost_rounded':max(errors),'tolerance':.002,'cases':spec,'reference':'OST mol.alg.dockq.DockQ, explicit corresponding chain order and residue numbers, atom policy identical; OST reports rounded 3-decimal values. Undefined directions are flagged by zero reference contacts.'}
        (out/'reference_validation.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='cases'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold',type=Path);p.add_argument('root',type=Path);p.add_argument('out',type=Path);a=p.parse_args();verify(a.fold,a.root,a.out)
