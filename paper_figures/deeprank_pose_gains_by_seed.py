"""Within-draw changes in DeepRank-selected quality as poses are added to fixed seeds."""
import argparse
from pathlib import Path

from figure2_iptm_15poses import HERE, N, DRAWS, METRICS, sampled_interfaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEEDS = [1, 5, 10, 15]
STEM = "deeprank_pose_gains_by_seed"


def compute(master):
    totals = np.zeros((DRAWS,len(SEEDS),N,len(METRICS)))
    sites = 0
    structures = set()
    for pdb, ids, dockq, priority, ordered in sampled_interfaces(master, "deeprank_dockq"):
        # The smallest priority identifies the top DeepRank pose. Resolve ties
        # by lower seed and sample, exactly as in the original Figure 2.
        best_seeds = np.minimum.accumulate(priority[ids], axis=1)[:, np.array(SEEDS)-1, :]
        winners = np.minimum.accumulate(best_seeds, axis=2)
        quality = dockq[ordered[winners]]
        totals[...,0] += quality
        totals[...,1] += quality >= .23
        totals[...,2] += quality >= .49
        sites += 1
        structures.add(pdb)
    means = totals / sites
    gains = means - means[:,:,:1,:]
    stats = np.stack([means.mean(axis=0), gains.mean(axis=0),
                      *np.quantile(gains,[.025,.975],axis=0)],axis=-1)
    rows = [(s,p+1,m,*stats[i,p,j]) for i,s in enumerate(SEEDS)
            for p in range(N) for j,m in enumerate(METRICS)]
    df = pd.DataFrame(rows,columns=["seeds","poses_per_seed","metric","absolute_mean","gain","gain_p025","gain_p975"])
    ref = pd.read_csv(HERE/"figure2_deeprank_15poses_values.csv")
    keys=["seeds","poses_per_seed","metric"]
    endpoints=df[df.poses_per_seed.isin([1,15])].set_index(keys).sort_index()
    target=ref[ref.selector.eq("DeepRank-selected") & ref.seeds.isin(SEEDS)].set_index(keys).sort_index()
    pd.testing.assert_index_equal(endpoints.index,target.index)
    np.testing.assert_allclose(endpoints.absolute_mean,target["mean"],atol=1e-12,rtol=0)
    return df, sites, len(structures)


def plot(df, sites, structures):
    plt.rcParams.update({"font.sans-serif":["Arial","DejaVu Sans"],"font.size":8,"pdf.fonttype":42,"axes.linewidth":.6})
    fig, axes = plt.subplots(1,3,figsize=(9.2,3.25))
    fig.subplots_adjust(left=.077,right=.984,top=.71,bottom=.26,wspace=.36)
    fig.text(.077,.925,"DeepRank-Ab selection as poses are added",fontsize=13,weight="bold")
    colors=["#235b94","#228267","#ac6417","#784e84"]
    styles=["-","--","-.",":"]
    for i,(metric,ax) in enumerate(zip(METRICS,axes)):
        for seeds,color,style in zip(SEEDS,colors,styles):
            v=df[df.seeds.eq(seeds)&df.metric.eq(metric)].sort_values("poses_per_seed")
            y=v.gain if i==0 else v.gain*100
            ax.plot(v.poses_per_seed,y,ls=style,lw=1.9,color=color,label=f"{seeds} seed" if seeds==1 else f"{seeds} seeds")
        ax.axhline(0,color="#85898e",lw=.65,zorder=0)
        ax.set(xlabel="Poses per seed",xlim=(1,15.1),xticks=[1,5,10,15])
        ax.set_title(["Mean DockQ","Acceptable or better (DockQ ≥ 0.23)","Medium or better (DockQ ≥ 0.49)"][i],
                     loc="left",fontsize=9,pad=9)
        ax.set_ylabel("Change in mean DockQ" if i==0 else "Change (percentage points)")
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(width=.6,length=2.5,pad=3)
    low=min(axes[1].get_ylim()[0],axes[2].get_ylim()[0])
    high=max(axes[1].get_ylim()[1],axes[2].get_ylim()[1])
    for ax in axes[1:]:
        ax.set_ylim(low,high)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",bbox_to_anchor=(.99,.991),
               frameon=False,ncol=4,columnspacing=1.1,fontsize=8)
    fig.text(.077,.053,f"Gain is relative to one pose on the same seeds. Lines are means over 300 paired draws on {sites:,} SAbDab2 interfaces ({structures} structures).",
             fontsize=7.4,color="#41474c")
    for ext in ["png","pdf"]:
        fig.savefig(HERE/f"{STEM}.{ext}",dpi=300,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master",type=Path)
    df,sites,structures=compute(parser.parse_args().master)
    df.to_csv(HERE/f"{STEM}.csv",index=False)
    plot(df,sites,structures)
    print(df[df.poses_per_seed.eq(15)].pivot(index="seeds",columns="metric",values="gain"))
