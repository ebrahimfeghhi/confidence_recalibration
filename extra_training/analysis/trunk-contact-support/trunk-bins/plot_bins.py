"""Show one global and one local summary for each trunk."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
data = pd.read_csv(HERE/'trunks.csv')
fig, axes = plt.subplots(1, 2, figsize=(8.3, 6.9), sharey=True, layout='constrained')
for ax in axes:
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='both', length=0, pad=5, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#e5e9ec')
for cohort, part in data.groupby('cohort', sort=False):
    diverse = cohort == 'Diverse DockQ'
    color = '#af5638' if diverse else '#14678a'
    y = -part.index.to_numpy() - int(not diverse)
    for ax, field in zip(axes, ['mean_bin', 'max_p_close']):
        ax.scatter(part[field], y, s=34, color=color)
axes[0].set_yticks(-np.arange(21), [*data.interface.iloc[:10], '', *data.interface.iloc[10:]])
for tick, color in zip(axes[0].get_yticklabels(), ['#974529']*10 + ['black'] + ['#14678a']*10):
    tick.set_color(color)
axes[0].set(xlim=(59.95,64.05), xticks=range(60,65), xlabel='Expected bin index (1–64)')
axes[0].set_title('Average over all residue pairs', fontsize=12)
axes[1].set(xlim=(-.02,1.02), xticks=np.linspace(0,1,6), xlabel='Probability of distance ≤ 10.125 Å')
axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
axes[1].set_title('Strongest single contact prediction', fontsize=12)
fig.suptitle('One trunk per interface   ·   Diverse DockQ (orange) and all-high DockQ (blue)', fontsize=12, weight='semibold')
fig.savefig(HERE/'trunk-bins.png', dpi=190, facecolor='white')
