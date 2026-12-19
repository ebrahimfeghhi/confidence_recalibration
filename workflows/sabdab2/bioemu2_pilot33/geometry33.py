"""CPU-only #25-compatible geometry and pose-specific final interface displacement."""
import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
import sys
import time

import numpy as np

HOME=Path.home()
D=HOME/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/bioemu2-native-pilot33'
HELPER=HOME/'bioemu2-issue24/cohort25-review/workflows/sabdab2/bioemu2_pilot'
sys.path.insert(0,str(HELPER))
from metrics import fitted_rmsd


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)


def topology(group):
    import bioemu2
    from bioemu2.sampling import expected_extra_bonds_from_system
    from bioemu2.physicality import _select_expected_extra_bonds
    src=D/'inputs'/group['input_id'];job=json.loads((src/'job.json').read_text());entities=defaultdict(list)
    for seq in job['sequences']:
        p=seq['protein'];entities[p['sequence']].append(p['id'])
    system=bioemu2.System(entities=[bioemu2.Protein(asym_ids=ids,sequence=seq) for seq,ids in entities.items()]);top=system.topology
    native=json.loads((src/'base_features/confidence.template.json').read_text())['atoms'];native_lookup={(a[1],a[2],a[4]):i for i,a in enumerate(native)}
    keys=[]
    for chain in top.chains:
        for ordinal,res in enumerate(chain.residues,1):
            keys.extend((chain.chain_id,ordinal,atom.name) for atom in res.atoms)
    assert len(keys)==len(set(keys))==len(native_lookup) and set(keys)==set(native_lookup)
    indices=np.array([native_lookup[k] for k in keys]);protein_idx=top.select('protein');assert len(protein_idx)==len(keys)
    extra=_select_expected_extra_bonds(expected_extra_bonds_from_system(system,top),protein_idx,len(keys))
    top.create_standard_bonds()
    return top,indices,extra


def analyze_group(group):
    import mdtraj
    from bioemu2.physicality import check_allatom_physicality,PhysicalityFilterMode
    ident=group['input_id'];src=D/'inputs'/ident;dest=D/'endpoints'/ident
    out=D/'analysis/geometry'/f'{ident}.json';start_time=time.monotonic()
    if out.exists():return json.loads(out.read_text())['summary']
    assert sha(src/'start_xyz_angstrom.npy')==group['source_coordinate_array_sha256'];assert sha(src/'pose_ca_mask.npy')==group['mask_array_sha256'];starts=np.load(src/'start_xyz_angstrom.npy',mmap_mode='r');mask=np.load(src/'pose_ca_mask.npy',mmap_mode='r');ca=np.asarray(group['ca_indices']);top,order,extra=topology(group);rows=[];batch=[];pending=[]
    def finish_batch():
        if not batch:return
        xyz=np.asarray(batch,dtype=np.float32)[:,order,:]/10.;traj=mdtraj.Trajectory(xyz,top)
        valid,stats,reasons=check_allatom_physicality(traj,mode=PhysicalityFilterMode.HIGH_QUALITY,expected_extra_bonds=extra)
        for i,row in enumerate(pending):
            row.update(geometry_valid=bool(valid[i]),geometry_reason=reasons[i],geometry_counts={k:int(v[i]) for k,v in stats.items()})
        batch.clear();pending.clear()
    for i,p in enumerate(group['poses']):
        name=f's{p["seed"]}-p{p["sample"]:02d}';meta=dest/f'{name}.json';coords_file=dest/f'{name}.npy';row={'input_id':ident,'cohort_index':group['cohort_index'],'merged_group':group['merged_group'],'instance':group['instance'],'reference_pair':group['reference_pair'],'stratum':group['stratum'],'seed':p['seed'],'sample':p['sample'],'dockq':p['dockq'],'iptm':p['iptm'],'mask_ca_count':p['mask_ca_count'],'mask_defined':p['mask_defined'],'model_pair':p['model_pair'],'winner':(p['seed'],p['sample'])==(group['winner']['seed'],group['winner']['sample']),'endpoint_status':'not_completed','final_interface_displacement_angstrom':None,'geometry_valid':None,'geometry_reason':None}
        if meta.exists():
            info=json.loads(meta.read_text());assert info['status']=='complete' and info['input_id']==ident and info['seed']==p['seed'] and info['sample']==p['sample'] and info['rng_seed']==p['rng_seed'] and info['source_sha256']==p['source_sha256'] and sha(coords_file)==info['coordinates_sha256'];xyz=np.load(coords_file,allow_pickle=False);assert xyz.shape==starts[i].shape and np.isfinite(xyz).all();row['endpoint_status']='complete';row['cache']=info['cache'];row['native_wall_seconds']=info['native_wall_seconds'];row['gpu_card']=info['card'];row['native_sampler_memory_gb']=info['native_sampler_memory_gb'];idx=ca[mask[i]];assert len(idx)==p['mask_ca_count']
            if p['mask_defined']:row['final_interface_displacement_angstrom']=fitted_rmsd(xyz[idx],starts[i,idx])
            batch.append(xyz);pending.append(row)
            if len(batch)>=15:finish_batch()
        rows.append(row)
    finish_batch();summary={'input_id':ident,'complete':sum(r['endpoint_status']=='complete' for r in rows),'undefined_masks':sum(r['endpoint_status']=='complete' and not r['mask_defined'] for r in rows),'physicality_passed':sum(r['geometry_valid'] is True for r in rows),'physicality_flagged':sum(r['geometry_valid'] is False for r in rows),'cache_hits':sum(r.get('cache')=='hit' for r in rows),'cache_misses':sum(r.get('cache')=='miss' for r in rows),'analysis_seconds':time.monotonic()-start_time};atomic(out,{'summary':summary,'rows':rows});print(json.dumps(summary),flush=True);return summary


def main():
    state=json.loads((D/'run/handoff.json').read_text());assert state['restored'], 'Wait for folding restoration'
    (D/'analysis/geometry').mkdir(parents=True,exist_ok=True);manifest=json.loads((D/'manifest.json').read_text());assert sha(D/'manifest.json')==(D/'manifest.sha256').read_text().strip()
    with ProcessPoolExecutor(max_workers=8) as pool:
        summaries=list(pool.map(analyze_group,manifest['inputs']))
    atomic(D/'analysis/geometry_summary.json',{'groups':summaries,'completed':sum(x['complete'] for x in summaries),'undef_masks':sum(x['undefined_masks'] for x in summaries),'physicality_flagged':sum(x['physicality_flagged'] for x in summaries),'physicality_passed':sum(x['physicality_passed'] for x in summaries)})

if __name__=='__main__':main()
