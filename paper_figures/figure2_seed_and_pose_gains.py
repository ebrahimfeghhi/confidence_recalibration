"""Preview seed scaling and paired diffusion gains using the original Figure 2 draws."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

import figure2_seed_curves as protenix
import figure2_deeprank_curves as deeprank

HERE = Path(__file__).resolve().parent


def summarize(draws, old_csv, cohort_size):
    """Validate the original values, then summarize the two panels draw by draw."""
    old = pd.read_csv(old_csv)
    assert old.interfaces.eq(cohort_size).all()
    expected = old.loc[old.metric.eq("Mean DockQ"), ["estimate", "draw_p025", "draw_p975"]]
    quality = draws[..., 0]
    def stats(values):
        return np.stack([values.mean(axis=0), *np.quantile(values, [.025, .975], axis=0)], axis=-1)
    np.testing.assert_allclose(stats(quality).reshape(-1, 3), expected, rtol=0, atol=1e-12)
    seed_curve = quality[:, :, 0, :]
    gain = quality[:, :, 1, :] - seed_curve
    assert np.all(gain[:, :, 1] >= -1e-12)
    rows = []
    for panel, values in [('2A', seed_curve), ('2B', gain)]:
        summary = stats(values)
        for seed, selector in np.ndindex(summary.shape[:2]):
            rows.append((panel, seed + 1, ['Selected', 'Oracle'][selector], *summary[seed, selector]))
    return pd.DataFrame(rows, columns=['panel','seeds','selector','mean','lo','hi'])


def plot(df, name, n, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4))
    fig.subplots_adjust(left=.08, right=.945, bottom=.20, top=.73, wspace=.43)
    fig.text(.08,.94,f'{name}   ·   {n:,} SAbDab2 interfaces',fontsize=15,weight='bold')
    for ax, panel, title, ylabel in zip(axes, ['2A','2B'],
            ['Seed scaling with one pose per seed','Gain from one to ten poses per seed'],
            ['Mean DockQ','Change in mean DockQ']):
        ax.set_title(f'{panel}   {title}',loc='left',fontsize=11,weight='bold',pad=12)
        ax.set(xlim=(.65,17.8),xticks=[1,3,5,7,9,11,13,15],xlabel='Number of seeds',ylabel=ylabel)
        if panel == '2B':
            ax.axhline(0,color='#545c63',linewidth=1)
            ax.set(ylim=(-.037,.15),yticks=[-.025,0,.025,.05,.075,.1,.125,.15])
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        else:
            ax.set(ylim=(.37,.72),yticks=np.arange(.40,.71,.05))
        for selector,color,linestyle in [('Selected','#165f8b','-'),('Oracle','#b15218','--')]:
            series = df.loc[(df.panel==panel)&(df.selector==selector)]
            x,y,lo,hi = (series[k].to_numpy() for k in ['seeds','mean','lo','hi'])
            ax.fill_between(x,lo,hi,color=color,alpha=.14,linewidth=0)
            ax.plot(x,y,color=color,lw=2,ls=linestyle)
            ax.plot(x[-1],y[-1],marker='o',ms=4,color=color)
            label = f'{y[-1]:+.3f}' if panel=='2B' else f'{y[-1]:.3f}'
            ax.text(15.35,y[-1],label,color=color,va='center',fontsize=9)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.18)
        ax.set_axisbelow(True)
    handles = axes[0].lines
    fig.legend([handles[0],handles[2]],['Selected','Oracle'],loc='upper right',
               bbox_to_anchor=(.947,.998),ncol=2,frameon=False)
    fig.text(.5,.034,'Shading spans the middle 95% of 300 draws on fixed interfaces. Panel 2B pairs the same seeds in both pose pools.',
             ha='center',fontsize=8.5,color='#465560')
    fig.savefig(output,dpi=200,facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('master',type=Path)
    args=parser.parse_args()
    master=pd.read_csv(args.master,usecols=[*protenix.KEY,'dataset','pose_set','dockq','iptm'])
    for slug,name,module,prev in [('iptm','Protenix ipTM',protenix,'figure2_seed_curves.csv'),
                                  ('deeprank','DeepRank-Ab',deeprank,'figure2_deeprank_curves.csv')]:
        extra = [pd.read_csv(HERE/'figure2_deeprank_input.csv.gz',usecols=[*protenix.KEY,'dockq','deeprank'])] if module is deeprank else []
        draws,n,_ = module.cohort_draws(master,*extra)
        table=summarize(draws,HERE/prev,n)
        stem=HERE/f'figure2ab_{slug}_preview'
        table.to_csv(stem.with_suffix('.csv'),index=False)
        plot(table,name,n,stem.with_suffix('.png'))
        print(slug,table[table.seeds.eq(15)].to_string(index=False),flush=True)
