"""Reproduce the fixed 82-pair long-lag direct endpoint figure."""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / 'cohort.json').read_text())
PAIRS = CONFIG['pair_ids']
LAGS = CONFIG['lags_ns']
POSES = ('acceptable', 'incorrect')


def export_scores(result_dir, destination):
    """Extract exact native direct endpoint scores for the frozen cohort."""
    columns = ('pair_id', 'group', 'round_id', 'lag_ns', 'replica', 'pose_type',
               'irmsd', 'steps', 'actual_dt_ps', 'seed', 'source_sha256', 'coords_sha256', 'native_binary_sha256')
    with gzip.open(destination, 'wt', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for pair, lag, replica, pose in itertools.product(PAIRS, LAGS, range(30), POSES):
            path = result_dir / 'direct' / pair / f'lag{lag:04d}' / f'r{replica:02d}-{pose}.json'
            rec = json.loads(path.read_text())
            assert rec['status'] == 'complete' and rec['mode'] == 'direct' and len(rec['frames']) == 1, path
            assert (rec['pair_id'], rec['lag_ns'], rec['replica'], rec['pose_type']) == (pair, lag, replica, pose), path
            row = {k: rec[k] for k in columns if k != 'irmsd'}
            row['irmsd'] = rec['frames'][0]['irmsd']
            writer.writerow(row)


def replica_subsets(n):
    if comb(30, n) <= CONFIG['subsets_cap']:
        return list(itertools.combinations(range(30), n))
    rng = np.random.default_rng(CONFIG['subset_seed'] + n)
    selected = set()
    while len(selected) < CONFIG['subsets_cap']:
        selected.add(tuple(sorted(map(int, rng.choice(30, n, replace=False)))))
    return sorted(selected)


def load_scores(path):
    raw = pd.read_csv(path, float_precision='round_trip')
    keys = ['pair_id', 'lag_ns', 'replica', 'pose_type']
    expected = set(itertools.product(PAIRS, LAGS, range(30), POSES))
    assert len(PAIRS) == len(set(PAIRS)) == 82 and len(raw) == len(expected)
    assert not raw.duplicated(keys).any() and set(map(tuple, raw[keys].to_numpy())) == expected
    assert np.isfinite(raw.irmsd).all() and (raw.steps == 1).all() and (raw.actual_dt_ps == raw.lag_ns * 1000).all()
    assert (raw.groupby('pair_id').group.nunique() == 1).all()
    assert (raw.groupby('pair_id').round_id.nunique() == 1).all()
    assert set(raw.group) == {'rescue', 'retention'}
    assert not raw.seed.duplicated().any()
    for row in raw.itertuples():
        key = f'issue40-v1|{row.pair_id}|direct|{row.lag_ns}|{row.replica}|{row.pose_type}'.encode()
        assert row.seed == int.from_bytes(hashlib.sha256(key).digest()[:6], 'big')
    return raw


def analyze(raw):
    rows = []
    all_subsets = {n: replica_subsets(n) for n in range(1, 31)}
    for lag in LAGS:
        scores = raw[raw.lag_ns == lag].pivot(index=['pair_id', 'group'], columns=['pose_type', 'replica'], values='irmsd')
        acceptable = scores['acceptable'].reindex(columns=range(30)).to_numpy()
        incorrect = scores['incorrect'].reindex(columns=range(30)).to_numpy()
        group = scores.index.get_level_values('group').to_numpy()
        for n, subsets in all_subsets.items():
            picks = np.asarray(subsets, dtype=int)
            a = acceptable[:, picks].mean(axis=2)
            b = incorrect[:, picks].mean(axis=2)
            wins = b-a > 1e-6
            ties = np.abs(b-a) <= 1e-6
            rescue = float(wins[group == 'rescue'].mean())
            retention = float(wins[group == 'retention'].mean())
            rows.append(dict(lag_ns=lag, replicas=n, subsets=len(subsets), rescue_rate=rescue,
                             retention_rate=retention, balanced_accuracy=(rescue+retention)/2,
                             rescue_n=int((group == 'rescue').sum()), retention_n=int((group == 'retention').sum()),
                             tie_rate=float(ties.mean())))
    return pd.DataFrame(rows).sort_values(['replicas', 'lag_ns']), all_subsets


def plot(rows, destination):
    fig, ax = plt.subplots(figsize=(8.8, 4.8), layout='constrained')
    for lag, color in zip(LAGS, ('#126DAB', '#D4762E', '#008D72')):
        s = rows[rows.lag_ns == lag]
        ax.plot(s.replicas, s.balanced_accuracy*100, marker='o', markersize=3.3, color=color, linewidth=2.2, label=f'{lag/1000:g} μs')
    ax.axhline(50, color='#777777', linestyle='--', linewidth=.9, label='Random chance')
    ax.set(xlim=(.5,30.7), ylim=(40,70), xticks=[1,5,10,15,20,25,30], yticks=[40,45,50,55,60,65,70],
           xlabel='Number of direct replicas averaged per pose', ylabel='Balanced accuracy')
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_title('Direct propagation · 82 matched pairs', loc='left', fontsize=15, fontweight='bold', pad=12)
    ax.grid(axis='y', alpha=.19)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper left', frameon=False, ncol=2, fontsize=10)
    fig.savefig(destination, dpi=220, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-results', type=Path, help='Optional Alderaan results directory to regenerate endpoint CSV')
    args = parser.parse_args()
    endpoint_csv = HERE / 'endpoint_irmsd.csv.gz'
    if args.raw_results:
        export_scores(args.raw_results, endpoint_csv)
    raw = load_scores(endpoint_csv)
    metrics, subsets = analyze(raw)
    metrics.to_csv(HERE / 'metrics.csv', index=False)
    with gzip.open(HERE / 'replica_subsets.json.gz', 'wt') as output:
        json.dump(subsets, output)
    plot(metrics, HERE / 'replica_accuracy.png')
    print(metrics[metrics.replicas.isin([1,5,10,20,30])].to_string(index=False))


if __name__ == '__main__':
    main()
