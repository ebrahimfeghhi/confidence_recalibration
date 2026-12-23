"""Checks shared by the paired generator and analysis. Standard library only."""
import csv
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
        if not all(abs(v-r) <= 1e-6 for v,r in zip(values,refs)) or refs.index(max(refs))+1 != winner:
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

def folders(winner):
    return ('',) if winner == 10 else ('', 'best')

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
