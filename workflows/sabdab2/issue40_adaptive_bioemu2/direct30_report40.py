"""Matched 5, 7.5 and 10 us direct endpoint replica-count analysis."""
from itertools import combinations
from math import comb
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report40 import load, one, across_subsets, summarize, bootstrap

LAGS = (5000, 7500, 10000)
COUNTS = (1, 3, 5, 10, 15, 20, 25, 30)
SUBSET_SEED = 20261220


def replica_subsets(n):
    if comb(30, n) <= 2000:
        return list(combinations(range(30), n))
    rng = np.random.default_rng(SUBSET_SEED+n)
    selected = set()
    while len(selected) < 2000:
        selected.add(tuple(sorted(map(int, rng.choice(30, n, replace=False)))))
    return sorted(selected)


def report(dest):
    groups, data, _ = load()
    dest.mkdir(parents=True, exist_ok=True)
    eligible = {}
    coverage = []
    for lag in LAGS:
        eligible[lag] = set()
        for pair, group in groups.items():
            count = sum(one(data, 'direct', pair, lag, r, pose, 'irmsd', 'final') is not None
                        for r in range(30) for pose in ('acceptable', 'incorrect'))
            coverage.append(dict(pair_id=pair, group=group['group'], lag_ns=lag, complete_pose_replicas=count, expected=60))
            if count == 60:
                eligible[lag].add(pair)
    common = set.intersection(*eligible.values())
    pd.DataFrame(coverage).to_csv(dest/'coverage.csv', index=False)
    subsets = {n: replica_subsets(n) for n in COUNTS}
    (dest/'replica_subsets.json').write_text(json.dumps(subsets)+'\n')
    rows, points, differences = [], [], []
    models = {}
    for lag in LAGS:
        for n, picks in subsets.items():
            outcomes, _ = across_subsets(data, groups, 'direct', lag, picks, 'irmsd', 'final', required=common)
            assert set(outcomes) == common
            models[lag, n] = outcomes
            point = summarize(outcomes, groups)
            null = {p: {'success': .5} for p in common}
            ci = bootstrap(outcomes, null, groups)
            row = dict(lag_ns=lag, replicas=n, subsets=len(picks), **point)
            for key in ('rescue', 'retention', 'balanced'):
                for bound in ('low', 'high'):
                    name = f'{key}_{bound}'
                    row[name] = ci[name]+.5 if name in ci else None
            rows.append(row)
            points.extend(dict(lag_ns=lag, replicas=n, pair_id=p, group=groups[p]['group'], round_id=groups[p]['round_id'], **v)
                          for p, v in outcomes.items())
            if lag != 5000:
                differences.append(dict(lag_ns=lag, reference_lag_ns=5000, replicas=n, **bootstrap(outcomes, models[5000,n], groups)))
    pd.DataFrame(rows).to_csv(dest/'metrics.csv', index=False)
    pd.DataFrame(points).to_csv(dest/'per_pair_outcomes.csv', index=False)
    pd.DataFrame(differences).to_csv(dest/'paired_bootstrap.csv', index=False)
    if common:
        df = pd.DataFrame(rows)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout='constrained', sharey=True)
        for ax, metric, ci, title in zip(axes, ('rescue_rate', 'retention_rate', 'balanced_accuracy'),
                                         ('rescue','retention','balanced'), ('Rescue', 'Retention', 'Balanced accuracy')):
            for lag,color in zip(LAGS, ('#0072B2','#D55E00','#009E73')):
                d = df[df.lag_ns == lag]
                ax.plot(d.replicas, d[metric]*100, marker='o', color=color, label=f'{lag/1000:g} μs')
                if d[ci+'_low'].notna().all():
                    ax.fill_between(d.replicas, d[ci+'_low']*100, d[ci+'_high']*100, color=color, alpha=.09)
            ax.set(title=title, xlabel='Independent direct replicas per pose', xticks=COUNTS, ylim=(0,100))
            ax.axhline(50, color='gray', ls='--', lw=.8); ax.grid(alpha=.15)
        axes[0].set_ylabel('Success (%)'); axes[-1].legend(frameon=False)
        fig.suptitle(f'Direct endpoint iRMSD · {len(common)}/96 matched pairs')
        fig.savefig(dest/'direct30_results.png',dpi=220); fig.savefig(dest/'direct30_results.pdf'); plt.close(fig)
    lines = ['# Long-lag direct endpoint study', '', f'{len(common)}/96 pairs have all 30 direct replicas for both poses at all three lags.',
             'Average each pose’s endpoint iRMSD across the same replica indices before ranking. For smaller replica counts, average success across the enumerated or deterministically sampled subsets. The same subsets are used at each duration and for both poses. Uncertainty resamples the original matched rounds, keeping the additional pilot fixed. This exploratory duration choice followed inspection of the initial direct results.', '',
             '| Duration | Replicas | Rescue | Retention | Balanced accuracy |', '|---:|---:|---:|---:|---:|']
    def pct(x):return f'{x:.2%}' if x is not None else 'NA'
    for row in rows:
        lines.append(f'| {row["lag_ns"]/1000:g} μs | {row["replicas"]} | {pct(row["rescue_rate"])} | {pct(row["retention_rate"])} | {pct(row["balanced_accuracy"])} |')
    lines += ['', '[Coverage](coverage.csv) · [Per-pair outcomes](per_pair_outcomes.csv) · [All metrics and intervals](metrics.csv) · [Paired bootstrap](paired_bootstrap.csv) · [Replica subsets](replica_subsets.json)']
    if common: lines.append('![Results](direct30_results.png)')
    (dest/'README.md').write_text('\n'.join(lines)+'\n')
    result = dict(matched_pairs=len(common),expected_pairs=len(groups),complete_pairs_by_lag={lag:len(ids) for lag,ids in eligible.items()},
                  missing_pairs=sorted(set(groups)-common),metrics=rows,subset_seed=SUBSET_SEED)
    tmp=dest/'summary.tmp'; tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n'); tmp.replace(dest/'summary.json')
    print(json.dumps(dict(matched_pairs=len(common),complete_pairs_by_lag=result['complete_pairs_by_lag'])),flush=True)


if __name__ == '__main__':
    report(Path(sys.argv[1]))
