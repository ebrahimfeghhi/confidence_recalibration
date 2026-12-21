"""Recreate the pose-specific variance figure from the original 50-interface report."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
p = pd.read_csv(root/'layer_sibling_share.csv')
assert p.interface.nunique() == 50
order = ['PD', 'PH', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6']
means = 100*p.groupby('capture').share.mean()
labels = ['Raw\ndistance', 'Binned\ndistance', 'After pose\ninjection', 'Block 1', 'Block 2', 'Block 3', 'Block 4', 'PAE\nlogits', 'iPTM']
values = [means[k] for k in order] + [100*p.groupby('interface').iptm_sibling_share.first().mean()]
dockq = 100*p.groupby('interface').dockq_sibling_share.first().mean()
fig, ax = plt.subplots(figsize=(10.2, 4.5))
x = np.arange(len(values))
colors = ['#a5b4c7', '#a5b4c7'] + ['#397bbb']*5 + ['#6a94c6', '#2c6ba7']
ax.bar(x, values, width=.68, color=colors)
ax.axhline(dockq, color='#b1772e', ls='--', lw=1.7)
ax.text(8.4, dockq+1.2, f'DockQ {dockq:.1f}%', ha='right', va='bottom', color='#8f5a19', fontsize=10)
ax.axvline(1.5, color='#d1d5db', lw=1.2)
ax.text(.5, 86, 'Pose geometry', ha='center', fontsize=10, color='#475569')
ax.text(5, 86, 'Confidence head', ha='center', fontsize=10, color='#475569')
for j, value in enumerate(values):
    ax.text(j, value+1.1, f'{value:.1f}%', ha='center', va='bottom', fontsize=9, color='#263548')
ax.set_ylim(0, 92)
ax.set_xticks(x, labels)
ax.set_ylabel('Within-seed share of variance (%)')
ax.set_title('How much pose-specific variation reaches the confidence head?', loc='left', fontweight='bold', fontsize=14, pad=14)
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['left', 'bottom']].set_color('#cbd5e1')
ax.tick_params(axis='both', length=0)
ax.yaxis.grid(True, color='#e5e7eb', lw=.8)
ax.set_axisbelow(True)
fig.text(.13, .025, 'Mean over 50 interfaces, 15 seeds × 15 poses each. Before pose injection, the share is 0%.', fontsize=9, color='#475569')
fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig(root/'pose_injection_variance_by_layer.png', dpi=180, bbox_inches='tight')
plt.close(fig)
