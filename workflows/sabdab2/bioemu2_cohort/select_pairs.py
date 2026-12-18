"""CPU-only balanced cohort selection from the immutable Train score snapshot."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd

SELECTION_SEED=2026121825
GROUPS=('A','B')
TARGET=50
CANONICAL=set('ACDEFGHIKLMNPQRSTVWY')
METHODS={'ost_global','unique_sequence','max_total_dockq'}
PILOT='msa_d550a2c2087f3d6f42b97205'
PILOT_PDB='pdb_00001jhl_'


@dataclass(frozen=True, slots=True)
class Pose:
    instance: str
    seed: int
    sample: int
    ref: tuple
    model: tuple
    dq_milli: int
    iptm: float
    method: str
    archive: str
    member: str


def parse_job(path):
    data=json.loads(path.read_text())
    if len(data)!=1:raise ValueError('Multiple jobs in input manifest')
    chains={}
    for entry in data[0]['sequences']:
        if set(entry)!={'proteinChain'}:raise ValueError('Nonprotein input')
        protein=entry['proteinChain']
        ids=protein['id']
        if isinstance(ids,str):ids=[ids]
        if len(ids)!=int(protein.get('count',1)):raise ValueError('Chain multiplicity mismatch')
        for chain in ids:
            if chain in chains:raise ValueError('Duplicate model chain')
            chains[chain]=protein
    return chains


def signature(chains):
    seqs=sorted(protein['sequence'] for protein in chains.values())
    return hashlib.sha256('|'.join(seqs).encode()).hexdigest()


def catalog(inventory,fold_root):
    repo=fold_root.parents[2]
    entries={}; exclusions={}; signatures={}
    pilot_sig=signature(parse_job(Path(inventory['inputs'][PILOT]['job'])))
    for key,entry in sorted(inventory['inputs'].items()):
        if inventory['split_by_input'][key]!='train':continue
        try:
            path=Path(entry['job']);chains=parse_job(path);sig=signature(chains);signatures[key]=sig
            if key==PILOT or sig==pilot_sig or any(x.startswith(PILOT_PDB) for x in entry['instances']):
                raise ValueError('original pilot or duplicate representation')
            if any(not p['sequence'] or set(p['sequence'])-CANONICAL for p in chains.values()) or not entry['standard_residues']:
                raise ValueError('nonstandard protein residues')
            if sum(len(p['sequence']) for p in chains.values())!=entry['tokens']:
                raise ValueError('sequence length differs from input token count')
            for protein in chains.values():
                path_msa=Path(protein.get('unpairedMsaPath',''))
                if not path_msa.is_file() or path_msa.stat().st_size==0:raise ValueError('missing local unpaired MSA')
                path_msa.relative_to(repo)
            entries[key]={'signature':sig,'tokens':entry['tokens'],'job':str(path.relative_to(repo)),
                          'job_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                          'input_sha256':entry['input_sha256'],'chains':sorted(chains)}
        except (ValueError,KeyError,OSError) as exc:exclusions[key]=str(exc)
    return entries,exclusions,signatures


def valid_poses(input_rows,allowed,stats):
    """Require consistent one-to-one maps across all scored interfaces of each pose/reference."""
    per_pose=defaultdict(list)
    for row in input_rows.itertuples(index=False):
        if row.status!='scored':stats['non_scored_rows']+=1;continue
        stats['scored_rows']+=1
        rk=(row.instance,int(row.seed),int(row.sample_id))
        per_pose[rk].append(row)
    verified=[]
    for (instance,seed,sample),rows in per_pose.items():
        ref_to_model={}; model_to_ref={}; ref_pairs=set(); clean=[]; bad_map=False
        for row in rows:
            ref=(row.ref_chain1,row.ref_chain2);model=(row.model_chain1,row.model_chain2)
            # Normalize reference direction while preserving corresponding model direction.
            if ref[0]>ref[1]:ref=ref[::-1];model=model[::-1]
            if (not all(ref+model) or ref[0]==ref[1] or model[0]==model[1] or ref in ref_pairs
                    or instance not in allowed or any(m not in allowed[instance].get(r,[]) for r,m in zip(ref,model))):
                bad_map=True;break
            ref_pairs.add(ref)
            for r,m in zip(ref,model):
                if (r in ref_to_model and ref_to_model[r]!=m) or (m in model_to_ref and model_to_ref[m]!=r):bad_map=True
                ref_to_model[r]=m;model_to_ref[m]=r
            if bad_map:break
            if row.mapping_method not in METHODS:
                stats['missing_or_unrecognized_mapping_method_rows']+=1;continue
            try:
                d=Decimal(row.dockq)*1000;ip=float(row.iptm)
                if not d.is_finite() or d!=int(d) or not 0<=d<=1000 or not np.isfinite(ip) or not 0<=ip<=1:raise ValueError()
                if not row.pose_archive or not row.pose_member:raise ValueError()
            except (ValueError,ArithmeticError):stats['invalid_score_or_archive_key_rows']+=1;continue
            clean.append(Pose(instance,seed,sample,ref,model,int(d),ip,row.mapping_method,row.pose_archive,row.pose_member))
        if bad_map:
            stats['ambiguous_pose_reference_groups']+=1;stats['ambiguous_mapping_rows']+=len(rows)
            continue
        verified.extend(clean)
    stats['verified_score_rows']+=len(verified)
    return verified


def candidate_for_input(input_id,entry,rows,allowed,stats):
    """Sample uniformly from the labeled interface/pair space after all strict filters."""
    poses=valid_poses(rows,allowed,stats)
    by_mapping=defaultdict(list);by_interface=defaultdict(list)
    for pose in poses:
        by_mapping[(pose.instance,pose.ref,pose.model)].append(pose)
        by_interface[(pose.instance,pose.ref)].append(pose)
    # Keep only compact pair counts and use a second pass to draw one pair.
    blocks=[];counts={g:0 for g in GROUPS}
    for key,group in sorted(by_mapping.items()):
        good=sorted([p for p in group if p.dq_milli>=230],key=lambda p:(p.seed,p.sample))
        bad=sorted([p for p in group if p.dq_milli<230],key=lambda p:(p.seed,p.sample))
        if not good or not bad:continue
        gd=np.array([p.dq_milli for p in good]);bd=np.array([p.dq_milli for p in bad])
        gi=np.array([p.iptm for p in good]);bi=np.array([p.iptm for p in bad])
        gap=gd[:,None]-bd[None,:]>=300
        stats['cross_threshold_pairs_meeting_gap']+=int(gap.sum())
        ties=gi[:,None]==bi[None,:];stats['exact_iptm_ties_meeting_gap']+=int((gap&ties).sum())
        masks={'A':gap&(gi[:,None]<bi[None,:]),'B':gap&(gi[:,None]>bi[None,:])}
        for label,m in masks.items():
            n=int(m.sum())
            if n:blocks.append((label,key,good,bad,m,n));counts[label]+=n
    # We sample a deterministic candidate for each input/group. Duplicate sequence inputs are
    # combined below with counts as weights so the aggregate sample is uniform over pairs.
    result={}
    for label,n in counts.items():
        if not n:continue
        rng=random.Random(f'{SELECTION_SEED}:input:{input_id}:{label}')
        index=rng.randrange(n)
        for category,key,good,bad,mask,size in blocks:
            if category!=label:continue
            if index>=size:index-=size;continue
            i,j=np.unravel_index(np.flatnonzero(mask)[index],mask.shape)
            accept,incorrect=good[int(i)],bad[int(j)]
            pool=by_interface[(accept.instance,accept.ref)]
            iptm_rank={p:i+1 for i,p in enumerate(sorted(pool,key=lambda p:(-p.iptm,p.seed,p.sample)))}
            dockq_rank={p:i+1 for i,p in enumerate(sorted(pool,key=lambda p:(-p.dq_milli,p.seed,p.sample)))}
            def record(p):
                return {'seed':p.seed,'sample_id':p.sample,'dockq':p.dq_milli/1000,'iptm':p.iptm,
                        'iptm_rank':iptm_rank[p],'dockq_rank':dockq_rank[p],
                        'mapping_method':p.method,'pose_archive':p.archive,'pose_member':p.member}
            result[label]={'group':label,'input_id':input_id,'complex_signature':entry['signature'],
                           'input_sha256':entry['input_sha256'],'tokens':entry['tokens'],'job':entry['job'],
                           'job_sha256':entry['job_sha256'],'reference_instance':accept.instance,
                           'reference_pair':list(accept.ref),'model_pair':list(accept.model),
                           'rank_pool_size':len(pool),'gap_milli':accept.dq_milli-incorrect.dq_milli,
                           'acceptable':record(accept),'incorrect':record(incorrect),'input_qualifying_pairs':n}
            break
    return result


def enumerate_candidates(fold_root,snapshot,output):
    inv_path=fold_root/'train_pose15/inventory_train_val.json';inventory=json.loads(inv_path.read_text())
    meta=json.loads((snapshot.parent/'snapshot.json').read_text())
    assert hashlib.sha256(inv_path.read_bytes()).hexdigest()==meta['inventory_sha256']
    entries,exclusions,signatures=catalog(inventory,fold_root)
    frame=pd.read_csv(snapshot,keep_default_na=False,dtype={'dockq':str,'iptm':str,'ref_chain1':str,'ref_chain2':str,'model_chain1':str,'model_chain2':str},compression='gzip')
    assert len(frame)==meta['train_rows'] and set(frame['split'])=={'train'} and frame['seed'].between(500000,500014).all()
    assert set(frame.input_id)==set(signatures)
    stats=Counter();options=defaultdict(lambda:defaultdict(list));signature_inputs=defaultdict(list)
    for input_id,entry in entries.items():signature_inputs[entry['signature']].append(input_id)
    for index,(input_id,rows) in enumerate(frame.groupby('input_id',sort=True)):
        if input_id not in entries:stats['excluded_input_score_rows']+=len(rows);continue
        result=candidate_for_input(input_id,entries[input_id],rows,inventory['inputs'][input_id]['allowed_chains'],stats)
        for label,p in result.items():options[p['complex_signature']][label].append(p)
        if (index+1)%250==0:print(f'Audited {index+1} input score groups',flush=True)
    all_candidates={};classes=Counter()
    for sig,ids in sorted(signature_inputs.items()):
        choices=options.get(sig,{})
        classes['both' if len(choices)==2 else next(iter(choices))+'_only' if choices else 'neither']+=1
        all_candidates[sig]={}
        for label,items in sorted(choices.items()):
            items=sorted(items,key=lambda p:p['input_id']);total=sum(x['input_qualifying_pairs'] for x in items)
            rank=random.Random(f'{SELECTION_SEED}:signature:{sig}:{label}').randrange(total)
            for p in items:
                if rank<p['input_qualifying_pairs']:
                    all_candidates[sig][label]={**p,'complex_qualifying_pairs':total};break
                rank-=p['input_qualifying_pairs']
    info={'seed':SELECTION_SEED,'train_inputs':len(signatures),'distinct_sequence_signatures':len(set(signatures.values())),
          'eligible_preparation_inputs':len(entries),'eligible_preparation_complexes':len(signature_inputs),
          'input_exclusions':exclusions,'input_exclusion_counts':dict(Counter(exclusions.values())),
          'eligibility':dict(classes),'row_and_pair_audit':dict(stats),
          'duplicate_signature_input_count':sum(len(ids)-1 for ids in signature_inputs.values()),
          'candidate_options':all_candidates}
    output.write_text(json.dumps(info,separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in info.items() if k not in ('candidate_options','input_exclusions')},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fold_root',type=Path);p.add_argument('snapshot',type=Path);p.add_argument('output',type=Path);a=p.parse_args();enumerate_candidates(a.fold_root,a.snapshot,a.output)
