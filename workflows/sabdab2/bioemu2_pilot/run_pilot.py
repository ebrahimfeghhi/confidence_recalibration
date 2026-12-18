"""Approved issue 24 GPU pilot. Execution requires the handoff supervisor's explicit gate."""
import argparse
import json
import os
from pathlib import Path
import socket
import time

import numpy as np

from metrics import fitted_rmsd
from verify_cpu import digest, read_pose, topology_keys

ROOT = Path.home() / 'bioemu2-issue24'
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'pilot-results'
SEEDS = [2026121801, 2026121802, 2026121803]


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def offline():
    def guard(function):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                raise RuntimeError('External network disabled during pilot')
            return function(sock, address)
        return connect
    socket.socket.connect = guard(socket.socket.connect)
    socket.socket.connect_ex = guard(socket.socket.connect_ex)
    def no_dns(*args, **kwargs):
        raise RuntimeError('DNS disabled during pilot')
    socket.getaddrinfo = no_dns


def mask_indices(topology, audit, pose):
    keys, _ = topology_keys(topology)
    lookup = {key: i for i, key in enumerate(keys)}
    entry = audit['poses'][pose]
    exact = {tuple(key) for key in entry['mask_model_atoms']}
    opposite = 'bad' if pose == 'good' else 'good'
    other = {tuple(key) for key in audit['poses'][opposite]['mask_model_atoms']}
    contacts = entry['original_interface_contacts']['8.0']
    caps = {tuple(k) for k in audit['caps_replacing_model_residues']}
    original = {(*r, 'CA') for r in map(tuple, contacts['contact_residues']) if r not in caps}
    light = {(*r, 'CA') for r in map(tuple, contacts['light_antigen_contact_residues'])}
    masks = {'autohmd_exact': exact, 'original_without_caps': original,
             'autohmd_mask_intersection': exact & other, 'original_light_antigen': light}
    return {name: [lookup[k] for k in sorted(mask)] for name, mask in masks.items()}


def run(mode, replica, approval):
    if not approval or os.environ.get('BIOEMU2_ISSUE24_APPROVED') != '21798cc767b0f2881b9fec556ae6b2ef6e1159cd':
        raise SystemExit('Requires explicit issue24 approval and supervisor')
    assert os.environ.get('HF_HUB_OFFLINE') == '1' and os.environ.get('CUDA_VISIBLE_DEVICES')
    offline()
    import torch
    import bioemu2
    from bioemu2.propagation import simulate_trajectory_with_embeddings
    from bioemu2.physicality import check_allatom_physicality, PhysicalityFilterMode, _select_expected_extra_bonds
    from bioemu2.sampling import expected_extra_bonds_from_system
    assert torch.version.cuda and torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.90, 74_000_000_000/total_memory), device=0)
    start = time.monotonic()
    manifest = json.loads((HERE/'input_verification.json').read_text())
    audit = json.loads((HERE/'autohmd_audit.json').read_text())
    job_path = Path(manifest['job_path'])
    assert digest(job_path.read_bytes()) == manifest['job_sha256']
    chains = {r['proteinChain']['id'][0]: r['proteinChain']['sequence'] for r in json.loads(job_path.read_text())[0]['sequences']}
    for c, sequence in chains.items():
        assert digest(sequence.encode()) == manifest['sequence_sha256'][c]
    system = bioemu2.System(entities=[bioemu2.Protein(asym_ids=[c],sequence=s) for c,s in chains.items()])
    topology = system.topology
    keys, _ = topology_keys(topology)
    assert len(keys) == manifest['bioemu_topology_atoms']
    paths = {}
    for c,m in manifest['msa'].items():
        p = Path(m['unpaired']['path'])
        assert digest(p.read_bytes()) == m['unpaired']['sha256']
        paths[c] = p
    msa = bioemu2.load_a3m_msa(system, paths)
    x0 = {}
    for pose, spec in manifest['poses'].items():
        path = Path(spec['coordinate_path'])
        assert digest(path.read_bytes()) == spec['coordinate_sha256']
        coords, _, _, _ = read_pose(path)
        assert set(coords)-set(keys) == {tuple(k) for k in spec['extra_atoms']}
        x0[pose] = bioemu2.map_cif_atom_order(system, path)
        ref = np.array([coords[k] for k in keys])
        assert np.max(np.abs(x0[pose].xyz[0].astype(float)*10-ref)) < 0.0005
    model = bioemu2.load_model(checkpoint_path=ROOT/'checkpoints/bioemu2-preview/checkpoint.ckpt', device='cuda',precision='bf16-mixed',matmul_precision='high')
    assert model.supports_propagation
    torch.cuda.synchronize()
    loaded = time.monotonic()
    embeddings = model.embed(system, msa=msa, mode='equilibrium', contacts=None)
    torch.cuda.synchronize()
    embedded = time.monotonic()
    sampler = bioemu2.EDMSampler(num_steps=200, step_scale=1., noise_scale=1.)
    stages = []
    nsteps = 1 if mode == 'smoke' else 70
    for pose in ('good','bad'):
        print(f'{mode} replica {replica} {pose}: starting {nsteps} sequential steps', flush=True)
        before = time.monotonic()
        trajectories = simulate_trajectory_with_embeddings(system, embeddings,
            x0=x0[pose], lag_time_ns=1.0, num_trajectory_steps=nsteps, model=model,
            batch_size=1, sampler=sampler, seed=SEEDS[replica])
        torch.cuda.synchronize()
        elapsed = time.monotonic()-before
        assert len(trajectories)==1
        tr = trajectories[0]
        assert len(tr)==nsteps+1 and tr.n_atoms==len(keys)
        assert topology_keys(tr.topology)[0]==keys
        assert np.isfinite(tr.xyz).all() and np.allclose(tr.time,np.arange(nsteps+1)*1000,atol=.001)
        start_delta = float(np.max(np.abs(tr.xyz[0]-x0[pose].xyz[0]))*10)
        assert start_delta < 0.0005
        protein_indices = tr.topology.select('protein')
        extra = _select_expected_extra_bonds(expected_extra_bonds_from_system(system,tr.topology), protein_indices, tr.n_atoms)
        protein = tr.atom_slice(protein_indices)
        protein.topology.create_standard_bonds()
        valid, stats, reasons = check_allatom_physicality(protein,mode=PhysicalityFilterMode.HIGH_QUALITY,expected_extra_bonds=extra)
        masks = mask_indices(tr.topology,audit,pose)
        rmsd = {name:[fitted_rmsd(frame[indices].astype(float)*10,x0[pose].xyz[0,indices].astype(float)*10) for frame in tr.xyz] for name,indices in masks.items()}
        summary = {'mode':mode,'pose':pose,'replica':replica,'seed':SEEDS[replica],'steps':nsteps,'lag_ns':1.,
                   'elapsed_propagation_seconds':elapsed,'t0_max_error_angstrom':start_delta,'n_atoms':tr.n_atoms,
                   'time_ns':(tr.time/1000).tolist(),'physicality_passed':valid.tolist(),'physicality_reasons':reasons,
                   'physicality_counts':{k:np.asarray(v).tolist() for k,v in stats.items()},
                   'mask_counts':{k:len(v) for k,v in masks.items()},'irmsd_angstrom':rmsd,
                   'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
        prefix = OUTPUT/f'{mode}-r{replica}-{pose}'
        np.savez_compressed(prefix.with_suffix('.npz'), xyz_nm=tr.xyz,time_ps=tr.time)
        atomic_json(prefix.with_suffix('.json'),summary)
        stages.append(summary)
        print(f'{mode} {pose}: {elapsed:.2f}s, validity {valid.sum()}/{len(valid)}, mean iRMSD {np.mean(rmsd["autohmd_exact"][1:]):.4f} Å',flush=True)
        del trajectories,tr,protein
    atomic_json(OUTPUT/f'{mode}-r{replica}-complete.json', {'mode':mode,'replica':replica,
        'gpu_name':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,
        'model_load_seconds':loaded-start,'embedding_seconds':embedded-loaded,'total_seconds':time.monotonic()-start,
        'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
        'both_endpoints_passed': all(all(s['physicality_passed'][1:]) for s in stages),
        'maximum_propagation_seconds':max(s['elapsed_propagation_seconds'] for s in stages),
        'last_propagation_seconds':stages[-1]['elapsed_propagation_seconds']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--approve-issue24',action='store_true')
    parser.add_argument('--mode',choices=['smoke','full'],required=True)
    parser.add_argument('--replica',type=int,choices=range(3),required=True)
    args=parser.parse_args()
    run(args.mode,args.replica,args.approve_issue24)
