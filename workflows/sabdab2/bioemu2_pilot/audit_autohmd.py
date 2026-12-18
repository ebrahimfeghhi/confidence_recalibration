"""Reaudit saved AutoHMD reference masks and time series on CPU, no simulation."""
import json
from pathlib import Path

import numpy as np

from metrics import fitted_rmsd, summarize_replicas
from scipy.spatial.distance import cdist
from verify_cpu import COMPARISON, digest, read_pose

MASK = ':1-129<:8.0&:130-245,246-353@CA|:130-245,246-353<:8.0&:1-129@CA'


def model_residue(index):
    if 1 <= index <= 129:
        return 'C', index
    if 130 <= index <= 245:
        return 'A', index - 129
    if 246 <= index <= 353:
        return 'B', index - 245
    raise ValueError(f'Unexpected prepared residue {index}')


def prepared_coordinates(path):
    with path.open() as file:
        next(file)
        count = int(next(file).split()[0])
        numbers = []
        while len(numbers) < 3 * count:
            line = next(file).rstrip('\n')
            numbers.extend(float(line[i:i+12]) for i in range(0, len(line), 12))
    return np.asarray(numbers[:3*count]).reshape(count, 3)


def coarse_summary(values, stride):
    result = summarize_replicas(values[:, stride - 1::stride])
    result['frames_per_replica'] = values.shape[1] // stride
    phase_maxima = np.array([values[:, offset::stride].max(axis=1).mean() for offset in range(stride)])
    result['replica_averaged_max_range_across_phase_offsets'] = [float(phase_maxima.min()), float(phase_maxima.max())]
    return result


def original_interface_contacts(coords, caps):
    """Predicted-pose interchain heavy-atom contacts (residue-pair count)."""
    ag = [key for key in coords if key[0] == 'C']
    ab = [key for key in coords if key[0] in ('A', 'B')]
    distances = cdist([coords[k] for k in ag], [coords[k] for k in ab])
    cap_keys = set(map(tuple, caps))
    output = {}
    for cutoff in (4., 5., 8.):
        rows, cols = np.where(distances < cutoff)
        pairs = {(ag[i][:2], ab[j][:2]) for i, j in zip(rows, cols)}
        affected = {pair for pair in pairs if any(res in cap_keys for res in pair)}
        output[str(cutoff)] = {'all_residue_pairs': len(pairs), 'pairs_involving_caps': len(affected),
                               'contact_residues': sorted({res for pair in pairs for res in pair}),
                               'light_antigen_contact_residues': sorted({res for pair in pairs if pair[1][0] == 'B' for res in pair})}
    output['min_distance_for_capped_residue_angstrom'] = {
        f'{chain}:{res}': float(distances[[k[:2] == (chain, res) for k in ag], :].min())
        if chain == 'C' else float(distances[:, [k[:2] == (chain, res) for k in ab]].min())
        for chain, res in caps}
    return output


def audit():
    result = {'mask_expression': MASK, 'reference': 'nowat_system.rst7 per pose',
              'alignment': 'cpptraj autoimage; unweighted fit and measurement on same selected CA atoms',
              'native_cadence_ns': 0.0125, 'native_frames_per_replica': 5600,
              'temperature_schedule_ns_K': [[30, 310], [12.5, 330], [12.5, 360], [15, 390]],
              'caps_replacing_model_residues': [['C', 1], ['C', 129], ['A', 116], ['B', 108]],
              'poses': {}}
    for label in ('good', 'bad'):
        base = COMPARISON.with_name(f'comparison-{label}')
        coords, names, _, _ = read_pose(COMPARISON / f'{label}.cif')
        mask_path = Path(__file__).with_name(f'autohmd-mask-{label}.txt')
        atoms, indices = [], []
        for line in mask_path.read_text().splitlines():
            fields = line.split()
            if not fields or not fields[0].isdigit():
                continue
            atom_index, atom_name, res_index, res_name = fields[:4]
            assert atom_name == 'CA'
            key = model_residue(int(res_index))
            normalized_name = {'CYX': 'CYS', 'HID': 'HIS', 'HIE': 'HIS', 'HIP': 'HIS', 'ASH': 'ASP'}.get(res_name, res_name)
            assert names[key] == normalized_name and (*key, 'CA') in coords
            atoms.append([*key, 'CA'])
            indices.append(int(atom_index) - 1)
        assert len(atoms) == {'good': 85, 'bad': 89}[label]
        assert len(set(map(tuple, atoms))) == len(atoms)
        assert not any(atom[:2] in result['caps_replacing_model_residues'] for atom in atoms)
        orig_ca = np.array([coords[tuple(atom)] for atom in atoms])
        reference_rmsd, traces, trace_hashes = [], [], []
        for i in range(3):
            replica = base / 'run' / f'replica{i}'
            prepared = prepared_coordinates(replica / 'nowat_system.rst7')
            reference_rmsd.append(fitted_rmsd(prepared[indices], orig_ca))
            analysis = replica / 'rep/analysis'
            script = (analysis / 'cpptraj_full.in').read_text()
            assert MASK in script and 'autoimage' in script and 'rmsd' in script and 'nowat_system.rst7' in script
            path = analysis / 'iRMSD_r0.dat'
            data = np.loadtxt(path)
            assert data.shape == (5600, 2) and np.array_equal(data[:, 0], np.arange(1, 5601))
            traces.append(data[:, 1])
            trace_hashes.append({'path': str(path), 'sha256': digest(path.read_bytes())})
        values = np.stack(traces)
        # The native summary uses the existing printed 4-decimal output, as do coarse grids.
        result['poses'][label] = {'mask_count': len(atoms), 'mask_model_atoms': atoms,
                                  'mask_log_sha256': digest(mask_path.read_bytes()),
                                  'original_interface_contacts': original_interface_contacts(coords, result['caps_replacing_model_residues']),
                                  'prepared_vs_original_ca_fitted_rmsd_angstrom': reference_rmsd,
                                  'trace_files': trace_hashes,
                                  'native': summarize_replicas(values),
                                  'coarse': {str(ns): coarse_summary(values, stride)
                                             for ns, stride in [(1, 80), (5, 400), (10, 800)]}}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    audit()
