"""Explicitly authorized, per-round BioEmu2 worker. No launch occurs on import."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from verify_cohort import read_coordinates
from round_results import barrier_record
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'bioemu2_pilot'))
from metrics import fitted_rmsd
from run_pilot import offline
from verify_cpu import topology_keys

HERE=Path(__file__).resolve().parent
ROOT=Path.home()/'bioemu2-issue24'
REPO=Path.home()/'confidence_recalibration'
FOLD=REPO/'extra_training/SAbDab2_v0.3.0/fold_preflight'
OUTPUT=ROOT/'cohort25-run'
APPROVAL='932de799ec079d3aa31da040e22f73b056c7fb98'


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def path_for(round_id,group,pose):return OUTPUT/'poses'/f'r{round_id:02d}-{group}-{pose}.json'


def error_record(round_id,group,pose,option,error,attempt=1):
    return {'round_id':round_id,'group':group,'pose_type':pose,'input_id':option['input_id'],
            'status':'failed','error':str(error).splitlines()[0][:250], 'attempt':attempt,
            'missing_post_start_frames':70,'seed':2026122500+2*round_id+(group=='B')}


def validate_gate():
    if os.environ.get('BIOEMU2_COHORT25_APPROVED')!=APPROVAL or not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise RuntimeError('Explicit cohort approval and assigned GPU are required')
    if os.environ.get('HF_HUB_OFFLINE')!='1':raise RuntimeError('Offline mode is required')
    manifest=HERE/'cohort_manifest.json'
    if sha(manifest)!=os.environ.get('BIOEMU2_COHORT_MANIFEST_SHA256'):raise RuntimeError('Manifest changed after handoff')


def prepare(bioemu,option):
    job=REPO/option['job'];assert sha(job)==option['job_sha256']
    chains={}
    for entity in json.loads(job.read_text())[0]['sequences']:
        entry=entity['proteinChain'];ids=entry['id'];ids=[ids] if isinstance(ids,str) else ids
        for c in ids:
            assert c not in chains;chains[c]=entry
    seqs={c:p['sequence'] for c,p in chains.items()};assert sum(map(len,seqs.values()))==option['tokens']
    for c,s in seqs.items():assert hashlib.sha256(s.encode()).hexdigest()==option['model_chain_sequence_sha256'][c]
    entities=defaultdict(list)
    for c,s in seqs.items():entities[s].append(c)
    system=bioemu.System(entities=[bioemu.Protein(asym_ids=ids,sequence=seq) for seq,ids in entities.items()])
    keys,names=topology_keys(system.topology);assert len(keys)==option['bioemu_atoms']
    paths={c:REPO/r['path'] for c,r in option['msa_unpaired'].items()}
    for c,p in paths.items():assert sha(p)==option['msa_unpaired'][c]['sha256']
    msa=bioemu.load_a3m_msa(system,paths)
    return system,msa,keys,names,seqs


def original(bioemu,system,keys,names,seqs,option,label,temporary):
    pose=option[label];archive=FOLD/pose['pose_archive'];assert sha(archive)==pose['archive_sha256']
    content=subprocess.check_output(['tar','--zstd','-xOf',str(archive),pose['pose_member']],timeout=120)
    assert hashlib.sha256(content).hexdigest()==pose['coordinate_sha256']
    cif=temporary/f'{label}.cif';cif.write_bytes(content)
    coords,resnames,observed,_=read_coordinates(cif)
    assert observed==seqs and resnames==names and set(coords)-set(keys)=={tuple(k) for k in pose['extra_terminal_atoms']}
    tr=bioemu.map_cif_atom_order(system,cif);ref=np.array([coords[k] for k in keys])
    error=float(np.max(np.abs(tr.xyz[0].astype(float)*10-ref)))
    assert error<0.0005 and np.isfinite(tr.xyz).all()
    return tr,error


def summarize_trace(values):
    post=np.asarray(values[1:]);return {'mean':float(post.mean()),'sd':float(post.std(ddof=0)),'max':float(post.max())}


def worker(round_id,group,labels,attempt,memory_saving):
    validate_gate()
    round_=json.loads((HERE/'cohort_manifest.json').read_text())['rounds'][round_id-1];assert round_['round_id']==round_id
    option=round_[group]
    if not option['incorrect']['contact_ca_mask']:
        for label in labels:
            path=path_for(round_id,group,label)
            if not path.exists():atomic(path,{'round_id':round_id,'group':group,'pose_type':label,'input_id':option['input_id'],'status':'excluded_no_contact','reason':'incorrect pose has zero initial interface contacts within 8 Å','attempt':attempt})
        print(f'Round {round_id:02d} {group}: excluded before GPU initialization (incorrect pose has no initial contacts)',flush=True)
        return
    offline()
    import torch
    import bioemu2
    from bioemu2.propagation import simulate_trajectory_with_embeddings
    from bioemu2.physicality import check_allatom_physicality,PhysicalityFilterMode,_select_expected_extra_bonds
    from bioemu2.sampling import expected_extra_bonds_from_system
    assert torch.version.cuda and torch.cuda.device_count()==1
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.9,74_000_000_000/total),device=0)
    seed=2026122500+2*round_id+(group=='B');start=time.monotonic()
    pending=[l for l in labels if not path_for(round_id,group,l).exists()]
    if not pending:return
    try:
        system,msa,keys,names,seqs=prepare(bioemu2,option)
        checkpoint=(OUTPUT/'memory-saving-checkpoint/checkpoint.ckpt' if memory_saving else ROOT/'checkpoints/bioemu2-preview/checkpoint.ckpt')
        model=bioemu2.load_model(checkpoint_path=checkpoint,device='cuda',precision='bf16-mixed',matmul_precision='high')
        assert model.supports_propagation;torch.cuda.synchronize();loaded=time.monotonic()
        embedding=model.embed(system,msa=msa,mode='equilibrium',contacts=None);torch.cuda.synchronize();embedded=time.monotonic()
        sampler=bioemu2.EDMSampler(num_steps=200,step_scale=1.0,noise_scale=1.0)
        lookup={k:i for i,k in enumerate(keys)}
        with tempfile.TemporaryDirectory(prefix=f'r{round_id:02d}-{group}-',dir=OUTPUT/'tmp') as temp:
            for label in pending:
                prefix=OUTPUT/'poses'/f'r{round_id:02d}-{group}-{label}'
                print(f'Round {round_id:02d} {group} {label}, {option["tokens"]} tokens: starting 70 steps',flush=True)
                try:
                    x0,initial_error=original(bioemu2,system,keys,names,seqs,option,label,Path(temp))
                    before=time.monotonic()
                    traces=simulate_trajectory_with_embeddings(system,embedding,x0=x0,lag_time_ns=1.0,
                        num_trajectory_steps=70,model=model,batch_size=1,sampler=sampler,seed=seed)
                    torch.cuda.synchronize();elapsed=time.monotonic()-before
                    assert len(traces)==1;tr=traces[0]
                    assert len(tr)==71 and topology_keys(tr.topology)[0]==keys
                    assert np.isfinite(tr.xyz).all() and np.allclose(tr.time,np.arange(71)*1000,atol=.001)
                    t0=float(np.max(np.abs(tr.xyz[0]-x0.xyz[0]))*10);assert t0<.0005
                    protein_idx=tr.topology.select('protein');protein=tr.atom_slice(protein_idx);protein.topology.create_standard_bonds()
                    extra=_select_expected_extra_bonds(expected_extra_bonds_from_system(system,tr.topology),protein_idx,tr.n_atoms)
                    valid,stats,reasons=check_allatom_physicality(protein,mode=PhysicalityFilterMode.HIGH_QUALITY,expected_extra_bonds=extra)
                    own=[lookup[tuple(k)] for k in option[label]['contact_ca_mask']]
                    masks={'pose_specific':own} if len(own)>=3 else {}
                    values={name:[fitted_rmsd(frame[indices].astype(float)*10,x0.xyz[0,indices].astype(float)*10) for frame in tr.xyz] for name,indices in masks.items()}
                    result={'round_id':round_id,'group':group,'pose_type':label,'input_id':option['input_id'],'status':'complete',
                            'seed':seed,'attempt':attempt,'kernel_variant':'memory_saving' if memory_saving else 'default','tokens':option['tokens'],'n_atoms':tr.n_atoms,'steps':70,'lag_ns':1.0,
                            'original_mapping_max_error_angstrom':initial_error,'t0_max_error_angstrom':t0,
                            'time_ns':(tr.time/1000).tolist(),'missing_post_start_frames':0,
                            'physicality_passed':valid.tolist(),'physicality_reasons':reasons,
                            'physicality_counts':{k:np.asarray(v).tolist() for k,v in stats.items()},
                            'irmsd':{k:summarize_trace(v) for k,v in values.items()},'irmsd_angstrom':values,
                            'mask_counts':{k:len(v) for k,v in masks.items()},
                            'propagation_seconds':elapsed,'model_load_seconds':loaded-start,'embedding_seconds':embedded-loaded,
                            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
                    raw=prefix.with_suffix('.npz');tmp=raw.with_suffix('.tmp')
                    with tmp.open('wb') as stream:np.savez_compressed(stream,xyz_nm=tr.xyz,time_ps=tr.time)
                    tmp.replace(raw);atomic(prefix.with_suffix('.json'),barrier_record(result))
                    score=result['irmsd'].get('pose_specific')
                    text=f"{score['mean']:.4f} Å" if score else 'undefined (insufficient initial contacts)'
                    print(f'Round {round_id:02d} {group} {label}: {elapsed:.1f}s, pose-specific mean {text}, valid {valid.sum()}/71',flush=True)
                    del tr,traces,protein,x0
                except Exception as exc:
                    # Keep the other pose eligible for processing; each terminal outcome is durable.
                    print(f'Pose failed: {type(exc).__name__}: {exc}',flush=True)
                    atomic(prefix.with_suffix('.json'),error_record(round_id,group,label,option,f'{type(exc).__name__}: {exc}',attempt))
                    if isinstance(exc,torch.cuda.OutOfMemoryError):torch.cuda.empty_cache()
    except Exception as exc:
        print(f'Complex setup failed: {type(exc).__name__}: {exc}',flush=True)
        for label in pending:
            path=path_for(round_id,group,label)
            if not path.exists():atomic(path,error_record(round_id,group,label,option,f'{type(exc).__name__}: {exc}',attempt))
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round-id',type=int,required=True);p.add_argument('--group',choices=['A','B'],required=True);p.add_argument('--poses',nargs='+',choices=['acceptable','incorrect'],required=True);p.add_argument('--attempt',type=int,default=1);p.add_argument('--memory-saving',action='store_true');a=p.parse_args();worker(a.round_id,a.group,a.poses,a.attempt,a.memory_saving)
