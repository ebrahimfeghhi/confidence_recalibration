"""Checks shared by the paired generator and analysis. Standard library only."""
import csv
import hashlib
import json
from math import isfinite

def trajectory(path, pilot=False):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r['pass']) for r in rows] != list(range(1, 11)):
        raise ValueError('Expected ten ordered pass scores')
    values = [float(r['iptm']) for r in rows]
    refs = [float(r['reference']) for r in rows]
    if not all(0 <= v <= 1 for v in values):
        raise ValueError('Invalid score')
    winner = values.index(max(values)) + 1
    if pilot:
        if not all(0<=r<=1 and abs(v-r) <= 1e-6 for v,r in zip(values,refs)) or refs.index(max(refs))+1 != winner:
            raise ValueError('Fast and reference heads disagree')
    elif refs != [-1.] * 10:
        raise ValueError('Unexpected reference score')
    times = {}
    for key in ('trunk_s', 'score_s', 'copy_s'):
        parts = [float(r[key]) for r in rows]
        if not all(isfinite(t) and t >= 0 for t in parts):
            raise ValueError('Invalid timing')
        times[key] = sum(parts)
    return winner, times

def folders(winner, pilot=False):
    return ('',) if winner == 10 and not pilot else ('', 'best')

def pilot_depth(path):
    # The CUDA winner buffer holds the best of 1..9, even if 10 wins.
    trajectory(path, True)
    with path.open() as f:
        scores=[float(row['iptm']) for row in csv.DictReader(f)][:9]
    return scores.index(max(scores))+1

def reservations(cards, holders):
    if not cards or not holders or len(cards)!=3 or len(holders)!=3:
        raise ValueError('Provide three current GPU indices and corresponding holder PIDs')
    active=[pid for pid in holders if pid is not None]
    if len(set(cards))!=3 or len(set(active))!=len(active) or min(cards)<0 or any(pid<=0 for pid in active):
        raise ValueError('Invalid or repeated GPU indices or holder PIDs')
    return list(zip(cards,holders))

def check_replay(depth, rmsd, differences):
    if (not 1<=depth<10 or len(rmsd)!=5 or len(differences)!=5
            or not all(0<=x<=.002 for x in rmsd)
            or not all(0<=x<=1e-6 for x in differences)):
        raise ValueError(f'Earlier replay differs at pass {depth}: RMSD={rmsd}, iPTM errors={differences}')
    return dict(depth=depth,coordinate_rmsd=rmsd,iptm_abs_error=differences,passed=True)


def validate_schedule(rows):
    ids = set()
    counts = {}
    for r in rows:
        group = r['merged_group']
        counts[group] = counts.get(group,0)+1
        if counts[group] != int(r['round']) or r['input_id'] in ids:
            raise ValueError('Repeated input or nonconsecutive cluster rounds')
        ids.add(r['input_id'])
    if len(counts) != 304 or len(ids) != 2498:
        raise ValueError('Wrong cohort')

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def checked_scores(root, generation, best):
    """Reject an incomplete or stale score receipt, including a swapped arm."""
    receipt=json.loads((root/'complete.json').read_text())
    arm='best' if best else 'final'
    if (receipt['arm']!=arm or receipt['input_id']!=generation['input_id']
            or receipt['seed']!=generation['seed'] or receipt['round']!=generation['round']
            or receipt['build_sha256']!=generation['build_sha256']
            or receipt['index_sha256']!=generation['index_hash'][arm]
            or receipt['scores_sha256']!=sha256(root/'interface_scores.csv')):
        raise ValueError(f'Stale or mismatched scores: {root}')
    return receipt
