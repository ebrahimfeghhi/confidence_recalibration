"""Read-only input/CPU API verification. No model loading or inference."""
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1

COMPARISON = Path.home() / 'autohmd-issue23' / 'comparison'
FOLDS = Path.home() / 'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def local_only():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('HF_HUB_OFFLINE') != '1':
        raise RuntimeError('Source activate_cpu.sh before verification')
    def guard_connect(function):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                raise RuntimeError('Network access forbidden during verification')
            return function(sock, address)
        return connect

    socket.socket.connect = guard_connect(socket.socket.connect)
    socket.socket.connect_ex = guard_connect(socket.socket.connect_ex)

    def no_dns(*args, **kwargs):
        raise RuntimeError('DNS access forbidden during verification')

    socket.getaddrinfo = no_dns
    import torch
    assert torch.version.cuda is None, 'CPU-only PyTorch required'

    def forbidden(*args, **kwargs):
        raise RuntimeError('GPU access forbidden during CPU verification')

    for name in ('is_available', 'device_count', 'get_device_properties', 'get_device_capability',
                 'get_device_name', 'current_device', 'get_arch_list', 'init', '_lazy_init'):
        setattr(torch.cuda, name, forbidden)
    find_spec = importlib.util.find_spec
    importlib.util.find_spec = lambda name, *args, **kwargs: (
        None if name == 'triton' else find_spec(name, *args, **kwargs))
    try:
        import bioemu2
    finally:
        importlib.util.find_spec = find_spec
    return torch, bioemu2


def read_pose(path):
    structure = MMCIFParser(QUIET=True).get_structure('pose', str(path))
    assert len(structure) == 1
    coords, names, sequences, numbering = {}, {}, {}, {}
    for chain in structure[0]:
        sequence, numbers = [], []
        for ordinal, residue in enumerate(chain, 1):
            assert residue.id[0] == ' ' and residue.id[2] == ' '
            sequence.append(seq1(residue.resname))
            numbers.append(residue.id[1])
            names[(chain.id, ordinal)] = residue.resname
            for atom in residue:
                key = (chain.id, ordinal, atom.name)
                assert key not in coords and not atom.is_disordered()
                assert np.isfinite(atom.coord).all()
                coords[key] = atom.coord.astype(np.float64)
        sequences[chain.id] = ''.join(sequence)
        numbering[chain.id] = numbers
    return coords, names, sequences, numbering


def topology_keys(topology):
    keys, names = [], {}
    for chain in topology.chains:
        for ordinal, residue in enumerate(chain.residues, 1):
            names[(chain.chain_id, ordinal)] = residue.name
            keys.extend((chain.chain_id, ordinal, atom.name) for atom in residue.atoms)
    assert len(set(keys)) == len(keys)
    return keys, names


def msa_info(path, sequence):
    content = path.read_bytes()
    rows = []
    for line in content.decode().splitlines():
        if line.startswith('>'):
            rows.append('')
        elif line.strip():
            rows[-1] += line.strip()
    aligned = [''.join(c for c in row if not c.islower() and c != '.') for row in rows]
    assert aligned[0].replace('-', '') == sequence
    assert all(len(row) == len(sequence) for row in aligned)
    return {'path': str(path), 'resolved_path': str(path.resolve()), 'sha256': digest(content),
            'bytes': len(content), 'rows_including_query': len(rows), 'query_matches': True}


def verify():
    torch, bioemu = local_only()
    from bioemu2.model import InferenceModel
    from bioemu2.propagation import simulate_trajectory_with_embeddings
    from bioemu2.physicality import check_allatom_physicality
    from importlib.metadata import version

    source = json.loads((COMPARISON / 'selection.json').read_text())
    assert (source['split'], source['instance'], source['primary_interface_role'], source['pool_size']) == (
        'train', 'pdb_00001jhl_H_L', 'light', 420)
    job_path = FOLDS / 'msa_only_jobs/protenix' / f"{source['input_id']}-final-updated.json"
    job = json.loads(job_path.read_text())[0]
    chains = {v['proteinChain']['id'][0]: v['proteinChain'] for v in job['sequences']}
    sequences = {key: value['sequence'] for key, value in chains.items()}
    assert list(chains) == ['A', 'B', 'C']
    system = bioemu.System(entities=[bioemu.Protein(asym_ids=[chain], sequence=seq)
                                     for chain, seq in sequences.items()])
    expected, expected_names = topology_keys(system.topology)
    msa_paths = {chain: Path(record['unpairedMsaPath']) for chain, record in chains.items()}
    msa_checks = {chain: {kind: msa_info(Path(record[key]), sequences[chain])
                          for kind, key in [('unpaired', 'unpairedMsaPath'), ('paired', 'pairedMsaPath')]}
                  for chain, record in chains.items()}
    msa = bioemu.load_a3m_msa(system, msa_paths)
    assert msa is not None
    result = {'cpu_torch': torch.__version__, 'bioemu2_version': version('bioemu2'),
              'selection_path': str(COMPARISON / 'selection.json'),
              'selection_sha256': digest((COMPARISON / 'selection.json').read_bytes()),
              'job_path': str(job_path), 'job_sha256': digest(job_path.read_bytes()),
              'input_id': source['input_id'], 'instance': source['instance'], 'pool_size': 420,
              'primary_interface_role': 'light', 'primary_reference_chain_pair': source['primary_reference_chain_pair'],
              'primary_model_chain_pair': source['primary_model_chain_pair'],
              'model_chain_by_role': source['model_chain_by_role'],
              'reference_chain_by_role': source['reference_chain_by_role'],
              'sequence_lengths': {c: len(s) for c, s in sequences.items()},
              'sequence_sha256': {c: digest(s.encode()) for c, s in sequences.items()},
              'bioemu_topology_atoms': len(expected), 'msa': msa_checks,
              'local_unpaired_msa_api': 'passed',
              'api_signatures': {f.__name__: str(inspect.signature(f)) for f in (
                  bioemu.map_cif_atom_order, bioemu.load_a3m_msa, InferenceModel.embed,
                  simulate_trajectory_with_embeddings, check_allatom_physicality, bioemu.EDMSampler)},
              'poses': {}}
    for label in ('good', 'bad'):
        pose = source[label]
        score = pose['scores']['light']
        assert (int(score['seed']), int(score['sample_id'])) == (pose['seed'], pose['sample'])
        assert [score['ref_chain1'], score['ref_chain2']] == source['primary_reference_chain_pair']
        assert [score['model_chain1'], score['model_chain2']] == source['primary_model_chain_pair']
        run = COMPARISON.with_name(f'comparison-{label}')
        meta = json.loads((run / 'pose.json').read_text())
        assert (meta['seed'], meta['sample_id']) == (pose['seed'], pose['sample'])
        assert meta['model_chain_by_role'] == source['model_chain_by_role']
        assert meta['reference_chain_by_role'] == source['reference_chain_by_role']
        assert all(row in meta['scores'] for row in pose['scores'].values())
        orig = COMPARISON / f'{label}.cif'
        content = orig.read_bytes()
        archive = FOLDS / score['pose_archive']
        archived = subprocess.check_output(['tar', '--zstd', '-xOf', str(archive), score['pose_member']])
        assert content == archived == (run / 'original_pose.cif').read_bytes()
        coords, names, observed, numbering = read_pose(orig)
        assert observed == sequences
        assert names == expected_names
        missing = sorted(set(expected) - coords.keys())
        extra = sorted(coords.keys() - set(expected))
        entry = {'seed': pose['seed'], 'sample': pose['sample'], 'scores': pose['scores'],
                 'iptm_rank': source[f'{label}_iptm_rank'], 'coordinate_path': str(orig),
                 'coordinate_sha256': digest(content), 'archive': str(archive),
                 'member': score['pose_member'], 'archive_member_and_autohmd_copy_match': True,
                 'autohmd_pose_json_sha256': digest((run / 'pose.json').read_bytes()),
                 'atoms': len(coords), 'missing_atoms': missing, 'extra_atoms': extra,
                 'residue_numbering': {c: {'first': nums[0], 'last': nums[-1],
                                          'contiguous_1_based': nums == list(range(1, len(nums)+1))}
                                       for c, nums in numbering.items()}}
        if missing:
            entry['conversion'] = 'blocked: target atoms absent; no repair applied'
        else:
            try:
                mapped = bioemu.map_cif_atom_order(system, orig)
                actual = mapped.xyz[0].astype(np.float64) * 10
                reference = np.array([coords[k] for k in expected])
                error = float(np.max(np.abs(actual - reference)))
                assert error < 0.0005, f'coordinate mismatch {error} Å'
                entry['conversion'] = 'passed in memory, unchanged Cartesian frame'
                entry['max_coordinate_error_angstrom'] = error
            except Exception as exc:
                entry['conversion'] = f'blocked: {type(exc).__name__}: {exc}'
        result['poses'][label] = entry
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    verify()
