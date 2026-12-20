"""Report matched direct and sequential 5 us iRMSD outcomes on frozen pairs."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from report40 import load, pair_result, summarize, bootstrap


def report(n, dest):
    groups, data, _ = load()
    replicas = list(range(n))
    configurations = [('Direct endpoint', 'direct', 'final'),
                      ('Sequential final frame', 'seq', 'final'),
                      ('Sequential mean frames', 'seq', 'mean')]
    models = {}
    coverage = []
    for name, mode, summary in configurations:
        models[name] = {}
        for pair_id in groups:
            result = pair_result(data, mode, pair_id, 5000, replicas, 'irmsd', summary)
            if result is not None:
                keys = ('success', 'ties', 'acceptable', 'incorrect')
                models[name][pair_id] = dict(zip(keys, result))
        coverage.append(dict(method=name, complete_pairs=len(models[name]), expected_pairs=len(groups)))
    eligible = set.intersection(*(set(m) for m in models.values()))
    rows, points, differences = [], [], []
    for name, outcomes in models.items():
        matched = {p: outcomes[p] for p in sorted(eligible)}
        row = dict(method=name, replicas=n, **summarize(matched, groups))
        for group in ('rescue', 'retention'):
            row[group+'_wins'] = int(sum(v['success'] for p, v in matched.items() if groups[p]['group'] == group))
        rows.append(row)
        points.extend(dict(method=name, pair_id=p, group=groups[p]['group'], round_id=groups[p]['round_id'], **v)
                      for p, v in matched.items())
        if name != 'Direct endpoint':
            differences.append(dict(method=name, reference='Direct endpoint', **bootstrap(matched, models['Direct endpoint'], groups)))
    dest.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(dest/'metrics.csv', index=False)
    pd.DataFrame(points).to_csv(dest/'per_pair.csv', index=False)
    pd.DataFrame(coverage).to_csv(dest/'coverage.csv', index=False)
    pd.DataFrame(differences).to_csv(dest/'paired_bootstrap.csv', index=False)
    if eligible:
        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout='constrained', sharey=True)
        names = ['Direct\nendpoint', 'Sequential\nfinal frame', 'Sequential\nmean frames']
        for ax, key, label in zip(axes, ('rescue_rate', 'retention_rate', 'balanced_accuracy'), ('Rescue', 'Retention', 'Balanced accuracy')):
            values = [r[key] for r in rows]
            heights = [v*100 if v is not None else 0 for v in values]
            bars = ax.bar(range(3), heights, color=['#7D8894', '#4E88C2', '#D08039'], width=.68)
            for bar, v in zip(bars, values):
                if v is not None:
                    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1.4, f'{v:.1%}', ha='center', fontsize=9)
            ax.set(title=label, xticks=range(3), xticklabels=names, ylim=(0, 105))
            ax.axhline(50, color='#777777', lw=.9, ls='--')
            ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
        axes[0].set_ylabel('Success (%)')
        fig.suptitle(f'5 μs BioEmu2 propagation · {n} trajectories per pose · {len(eligible)}/96 matched pairs')
        fig.savefig(dest/'results.png', dpi=220); plt.close(fig)
    lines = [f'# 5 μs priority experiment — {n} trajectories per pose', '',
             f'{len(eligible)}/96 matched pairs have all requested direct and sequential trajectory scores.',
             'Sequential trajectories have 20 post-start frames spaced 250 ns apart. Average the iRMSD over frames for each replica, then average across replicas for each pose. Prefer the original acceptable pose if its averaged iRMSD is lower by more than 1e-6 Å. Matched final-frame and direct endpoint comparisons use the same replica indices and pairs.',
             'The duration priority was selected after inspecting the direct results; these comparisons are exploratory. Finite scores remain in the primary analysis regardless of geometry flags.', '',
             '| Method | Rescue | Retention | Balanced accuracy |', '|---|---:|---:|---:|']
    for row in rows:
        ba = row['balanced_accuracy']
        acc = f'{ba:.2%}' if ba is not None else 'NA'
        lines.append(f'| {row["method"]} | {row["rescue_wins"]}/{row["rescue_n"]} | {row["retention_wins"]}/{row["retention_n"]} | {acc} |')
    lines += ['', '[Per-pair scores](per_pair.csv) · [Coverage](coverage.csv) · [Paired bootstrap](paired_bootstrap.csv)']
    if eligible: lines.append('![Results](results.png)')
    (dest/'README.md').write_text('\n'.join(lines)+'\n')
    result = dict(replicas=n, lag_ns=5000, matched_pairs=len(eligible), expected_pairs=len(groups),
                  coverage=coverage, metrics=rows, paired_differences=differences,
                  missing_pairs=sorted(set(groups)-eligible))
    tmp = dest/'summary.tmp'; tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n'); tmp.replace(dest/'summary.json')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    report(int(sys.argv[1]), Path(sys.argv[2]))
