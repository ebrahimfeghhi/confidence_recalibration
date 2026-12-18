"""Verify matched candidates with local CPU BioEmu2 APIs and exact archive members."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import string
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

from match_rounds import match
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'bioemu2_pilot'))
from verify_cpu import local_only, topology_keys
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

DELETE_INSERTIONS=str.maketrans('','',string.ascii_lowercase+'.')


def digest_file(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def msa_record(path,seq,repo):
    raw=path.read_bytes();rows=[];current=[]
    for line in raw.decode().splitlines():
        if line.startswith('>'):
            if current:rows.append(''.join(current));current=[]
        elif line.strip():current.append(line.strip())
    if current:rows.append(''.join(current))
    if not rows:raise ValueError('Empty local A3M')
    aligned=[row.translate(DELETE_INSERTIONS) for row in rows]
    if aligned[0].replace('-','').upper()!=seq.upper() or any(len(row)!=len(seq) for row in aligned):
        raise ValueError('Local A3M query or aligned length mismatch')
    return {'path':str(path.relative_to(repo)),'sha256':hashlib.sha256(raw).hexdigest(),
            'rows_including_query':len(rows),'bytes':len(raw)}


def read_coordinates(path):
    """Parse only identity and XYZ; confidence/B-factor columns are irrelevant."""
    cif=MMCIF2Dict(str(path));prefix='_atom_site.'
    fields=['label_atom_id','label_comp_id','auth_asym_id','auth_seq_id','label_alt_id',
            'pdbx_PDB_ins_code','Cartn_x','Cartn_y','Cartn_z','group_PDB','pdbx_PDB_model_num']
    arrays=[cif[prefix+name] for name in fields]
    if len({len(a) for a in arrays})!=1:raise ValueError('Inconsistent CIF atom field lengths')
    coords={};names={};raw_numbers={};seqs={}
    for atom,res,chain,number,alt,ins,x,y,z,kind,model in zip(*arrays):
        if kind!='ATOM' or model!='1' or alt not in ('.','?') or ins not in ('.','?'):
            raise ValueError('Unexpected heteroatom, additional model, insertion or alternate location')
        number=int(number);nums=raw_numbers.setdefault(chain,[])
        if not nums or nums[-1]!=number:
            if number in nums or (nums and number<=nums[-1]):raise ValueError('Nonmonotonic residue numbering')
            nums.append(number);seqs.setdefault(chain,[]).append(seq1(res))
        ordinal=len(nums);reskey=(chain,ordinal);key=(*reskey,atom)
        if key in coords or (reskey in names and names[reskey]!=res):raise ValueError('Duplicate atom or inconsistent residue')
        xyz=np.asarray([float(x),float(y),float(z)],dtype=np.float64)
        if not np.isfinite(xyz).all():raise ValueError('Nonfinite coordinates')
        coords[key]=xyz;names[reskey]=res
    return coords,names,{c:''.join(s) for c,s in seqs.items()},raw_numbers


def mask(coords,pair):
    a,b=pair
    keys_a=[k for k in coords if k[0]==a];keys_b=[k for k in coords if k[0]==b]
    if not keys_a or not keys_b:raise ValueError('Mapped chain absent in original coordinates')
    xyz_a=np.array([coords[k] for k in keys_a]);xyz_b=np.array([coords[k] for k in keys_b])
    near_a=cKDTree(xyz_b).query(xyz_a,k=1)[0]<8
    near_b=cKDTree(xyz_a).query(xyz_b,k=1)[0]<8
    ca={(*k[:2],'CA') for k,near in zip(keys_a,near_a) if near}|{(*k[:2],'CA') for k,near in zip(keys_b,near_b) if near}
    if any(k not in coords for k in ca):raise ValueError('Contact residue lacks CA')
    return sorted(ca)


def check_pair(bioemu,option,fold_root,private):
    repo=fold_root.parents[2]
    job=repo/option['job']
    if digest_file(job)!=option['job_sha256']:raise ValueError('Job checksum changed')
    data=json.loads(job.read_text())[0]
    chains={}
    for row in data['sequences']:
        p=row['proteinChain'];ids=p['id'];ids=[ids] if isinstance(ids,str) else ids
        for chain in ids:
            if chain in chains:raise ValueError('Duplicate chain ID')
            chains[chain]=p
    sequences={c:p['sequence'] for c,p in chains.items()}
    if sum(map(len,sequences.values()))!=option['tokens']:raise ValueError('Token count mismatch')
    sig=hashlib.sha256('|'.join(sorted(sequences.values())).encode()).hexdigest()
    if sig!=option['complex_signature']:raise ValueError('Sequence signature mismatch')
    entities=defaultdict(list)
    for chain,seq in sequences.items():entities[seq].append(chain)
    system=bioemu.System(entities=[bioemu.Protein(asym_ids=ids,sequence=seq) for seq,ids in entities.items()])
    keys,names=topology_keys(system.topology);expected=set(keys)
    allowed_extra={(c,len(seq),'OXT') for c,seq in sequences.items()}
    paths={c:Path(p['unpairedMsaPath']) for c,p in chains.items()}
    msa={c:msa_record(path,sequences[c],repo) for c,path in paths.items()}
    assert bioemu.load_a3m_msa(system,paths) is not None
    result={**option,'model_chain_lengths':{c:len(s) for c,s in sorted(sequences.items())},
            'model_chain_sequence_sha256':{c:hashlib.sha256(s.encode()).hexdigest() for c,s in sorted(sequences.items())},
            'bioemu_atoms':len(keys),'msa_unpaired':msa,'local_msa_api':'passed','coordinate_checks':'passed'}
    masks={};archives={}
    with tempfile.TemporaryDirectory(prefix='check-',dir=private) as td:
        for label in ('acceptable','incorrect'):
            pose=option[label];archive=fold_root/pose['pose_archive']
            if not archive.is_file() or Path(pose['pose_member']).is_absolute() or '..' in Path(pose['pose_member']).parts:
                raise ValueError('Missing archive or invalid archive member')
            if archive not in archives:archives[archive]=digest_file(archive)
            content=subprocess.check_output(['tar','--zstd','-xOf',str(archive),pose['pose_member']],timeout=120)
            path=Path(td)/f'{label}.cif';path.write_bytes(content)
            coords,resnames,observed,numbering=read_coordinates(path)
            if observed!=sequences or resnames!=names:raise ValueError('Original coordinate chain sequence or residue name mismatch')
            missing=sorted(expected-coords.keys());extra=sorted(coords.keys()-expected)
            if missing:raise ValueError(f'{len(missing)} required atoms missing: {missing[:8]}')
            if set(extra)-allowed_extra:raise ValueError(f'Unexpected extra atoms: {extra[:8]}')
            mapped=bioemu.map_cif_atom_order(system,path)
            ref=np.array([coords[k] for k in keys]);actual=mapped.xyz[0].astype(float)*10
            err=float(np.max(np.abs(ref-actual)))
            if not np.isfinite(actual).all() or err>=0.0005:raise ValueError('Original relative chain placement changed during CPU mapping')
            contacts=mask(coords,option['model_pair']);masks[label]=contacts
            result[label]={**pose,'archive_sha256':archives[archive],'coordinate_sha256':hashlib.sha256(content).hexdigest(),
                           'original_atoms':len(coords),'required_atoms_missing':0,'extra_terminal_atoms':extra,
                           'max_mapping_error_angstrom':err,
                           'numbering':{c:{'first':nums[0],'last':nums[-1],'contiguous_1_based':nums==list(range(1,len(nums)+1))} for c,nums in sorted(numbering.items())},
                           'contact_ca_count':len(contacts),'contact_ca_mask':[list(k) for k in contacts]}
    # Use identical residue identities in both trajectories, including detached poses.
    # Keep original pose-specific masks as a diagnostic. No contact-based selection.
    common_union=sorted(set(masks['acceptable'])|set(masks['incorrect']))
    result['primary_mask_ready']=len(common_union)>=3 and all(any(k[0]==c for k in common_union) for c in option['model_pair'])
    result['pose_specific_masks_ready']=all(len(m)>=3 for m in masks.values())
    result['common_union_mask_count']=len(common_union)
    result['common_union_ca_mask']=[list(k) for k in common_union]
    result['common_intersection_mask_count']=len(set(masks['acceptable'])&set(masks['incorrect']))
    return result


def main(fold_root,private,output):
    torch,bioemu=local_only()
    source=json.loads((private/'candidates.json').read_text());options=source['candidate_options'];seed=source['seed']
    cache_path=private/'verified-options.json';fail_path=private/'preparation-failures.json'
    cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
    failures=json.loads(fail_path.read_text()) if fail_path.exists() else []
    excluded={(x['complex_signature'],x['group']) for x in failures}
    def key(sig,group):return f'{sig}:{group}'
    iteration=0
    while True:
        iteration+=1;rounds,match_info=match(options,excluded,seed);failed=False
        for a,b in rounds:
            for option in (a,b):
                identifier=key(option['complex_signature'],option['group'])
                if identifier in cache:continue
                try:
                    before=time.monotonic();result=check_pair(bioemu,option,fold_root,private)
                    result['cpu_check_seconds']=time.monotonic()-before;cache[identifier]=result
                    cache_path.write_text(json.dumps(cache,separators=(',',':'))+'\n')
                    print(f"Verified {len(cache)} options: {option['group']} {option['input_id']}, {option['tokens']} tokens, masks {result['acceptable']['contact_ca_count']}/{result['incorrect']['contact_ca_count']}",flush=True)
                except (Exception,AssertionError) as exc:
                    # Avoid putting raw sequences or absolute machine paths in committed failure messages.
                    reason=f'{type(exc).__name__}: {str(exc).splitlines()[0][:250]}' if str(exc) else type(exc).__name__
                    reason=reason.replace(str(fold_root.parents[2]),'<repository>').replace(str(private),'<private>')
                    failures.append({'complex_signature':option['complex_signature'],'group':option['group'],
                                     'input_id':option['input_id'],'reference_instance':option['reference_instance'],'reason':reason})
                    fail_path.write_text(json.dumps(failures,indent=2)+'\n')
                    excluded.add((option['complex_signature'],option['group']));failed=True
                    print(f"Preparation exception: {option['input_id']} {option['group']}: {reason}",flush=True)
        if not failed:break
    result=[]
    for i,(a,b) in enumerate(rounds,1):
        av=cache[key(a['complex_signature'],'A')];bv=cache[key(b['complex_signature'],'B')]
        result.append({'round_id':i,'A':av,'B':bv,'gap_A':av['gap_milli']/1000,'gap_B':bv['gap_milli']/1000,
                       'absolute_gap_difference':abs(av['gap_milli']-bv['gap_milli'])/1000})
    all_pairs=[p for r in result for p in (r['A'],r['B'])]
    assert len({p['complex_signature'] for p in all_pairs})==2*len(result)
    assert len({p['input_id'] for p in all_pairs})==2*len(result)
    for p in all_pairs:
        assert p['acceptable']['dockq']>=.23>p['incorrect']['dockq'] and p['gap_milli']>=300
        assert (p['acceptable']['iptm']<p['incorrect']['iptm']) if p['group']=='A' else (p['acceptable']['iptm']>p['incorrect']['iptm'])
    def gap_summary(label):
        x=np.array([r[label]['gap_milli'] for r in result])/1000
        return dict(zip(('min','q1','median','q3','max'),map(float,np.quantile(x,[0,.25,.5,.75,1]))),mean=float(x.mean())) if len(x) else {}
    diff=np.array([r['absolute_gap_difference'] for r in result]);source_summary={k:v for k,v in source.items() if k!='candidate_options'}
    stats={'selection_audit':source_summary,'matching':match_info,'matching_iterations':iteration,'preparation_exceptions':failures,
           'round_count':len(result),'complex_count':len(all_pairs),'pose_count':2*len(all_pairs),
           'A_gap_summary':gap_summary('A'),'B_gap_summary':gap_summary('B'),
           'median_absolute_round_gap_difference':float(np.median(diff)) if len(diff) else None,
           'maximum_absolute_round_gap_difference':float(diff.max()) if len(diff) else None,
           'primary_mask_unready':[{k:p[k] for k in ('input_id','group','reference_instance')} for p in all_pairs if not p['primary_mask_ready']],
           'pose_specific_masks_unready':[{k:p[k] for k in ('input_id','group','reference_instance')} for p in all_pairs if not p['pose_specific_masks_ready']],
           'cpu_verified_option_count':len(cache),'cpu_torch':torch.__version__,
           'max_coordinate_error_angstrom':max(p[l]['max_mapping_error_angstrom'] for p in all_pairs for l in ('acceptable','incorrect')) if all_pairs else None}
    output.mkdir(exist_ok=True)
    (output/'cohort_manifest.json').write_text(json.dumps({'selection_seed':seed,'rounds':result},separators=(',',':'))+'\n')
    (output/'cohort_checks.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(json.dumps({k:v for k,v in stats.items() if k!='selection_audit'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('fold_root',type=Path);parser.add_argument('private',type=Path);parser.add_argument('output',type=Path);args=parser.parse_args();main(args.fold_root,args.private,args.output)
