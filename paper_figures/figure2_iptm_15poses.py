"""Protenix seed and pose scaling on complete SAbDab2 interfaces."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEY = ["structure", "interface", "seed", "pose"]
POSE_IDS = np.array([*range(5), *range(100, 110)])
N = len(POSE_IDS)
DRAWS = 300
METRICS = ["Mean DockQ", "Acceptable or better", "Medium or better"]


def evaluate(ids, quality, priority, ordered):
    """ids dimensions: draw, expansion step, candidates added at this step."""
    best = np.minimum.accumulate(priority[ids].min(axis=2), axis=1)
    selected = quality[ordered[best]]
    oracle = np.maximum.accumulate(quality[ids].max(axis=2), axis=1)
    assert (oracle >= selected).all()
    return np.stack([selected, oracle], axis=-1)


def sampled_interfaces(master, score_column):
    """Yield matched draw indices [draw, seed, pose] and deterministic score priorities."""
    cols = [*KEY, "dataset", "pose_set", "dockq", score_column]
    data = pd.read_csv(master, usecols=cols)
    use = data.dataset.eq("sabdab") & (
        (data.pose_set.eq("orig") & data.pose.between(0, 4)) |
        (data.pose_set.eq("regen") & data.pose.between(100, 109)))
    data = data.loc[use].sort_values(KEY)
    assert not data.duplicated(KEY).any()
    assert np.isfinite(data.dockq).all()
    complete = data[data.groupby(KEY[:3]).pose.transform("size").eq(N)]
    cohort = complete[complete.groupby(KEY[:2]).seed.transform("nunique").ge(N)]
    seed_pool = data.groupby("structure").seed.unique()
    seed_rng = np.random.default_rng(20261128)
    pose_rng = np.random.default_rng(20261129)
    for pdb, group in cohort.groupby("structure"):
        all_seeds = np.sort(seed_pool[pdb])
        shape = (DRAWS, len(all_seeds))
        seed_priority = seed_rng.random(shape)
        first = seed_rng.integers(5, size=shape)
        # Share sample identities across interfaces of a structure. The original
        # sample is first, followed by a permutation of the remaining 14.
        pose_priority = pose_rng.random((*shape, N))
        np.put_along_axis(pose_priority, first[:, :, None], -1, axis=2)
        pose_order = pose_priority.argsort(axis=2)
        # Advance the RNG on the same structures as Figure 2 before filtering
        # unscored seeds. Thus shared structures retain paired physical draws.
        group = group[np.isfinite(group[score_column])]
        group = group[group.groupby(KEY[:3])[score_column].transform("size").eq(N)]
        for _, site in group.groupby("interface"):
            seeds = site.seed.unique()
            if len(seeds) < N:
                continue
            np.testing.assert_array_equal(site.pose.to_numpy().reshape(-1,N),
                                          np.tile(POSE_IDS, (len(seeds),1)))
            cols = np.searchsorted(all_seeds, seeds)
            chosen = seed_priority[:,cols].argsort(axis=1)[:,:N]
            samples = pose_order[np.arange(DRAWS)[:,None], cols[chosen]]
            ids = N*chosen[:,:,None] + samples
            q = site.dockq.to_numpy()
            # Sorting stable on the seed/sample-sorted input implements ipTM ties.
            ordered = np.argsort(-site[score_column].to_numpy(), kind="stable")
            priority = np.argsort(ordered)
            yield pdb, ids, q, priority, ordered


def compute(master, *, paired_gain=False, all_poses_by_seed=False, score_column="iptm"):
    sums = np.zeros((2, DRAWS, N, 2, len(METRICS)))
    sites = 0
    structures = set()
    for pdb, ids, q, priority, ordered in sampled_interfaces(master, score_column):
        structures.add(pdb)
        a = evaluate(ids[:,:,:1], q, priority, ordered)
        if paired_gain or all_poses_by_seed:
            b = evaluate(ids, q, priority, ordered)
            assert (b[:,:,1] >= a[:,:,1]).all()
        else:
            b = evaluate(ids.transpose(0,2,1), q, priority, ordered)
            np.testing.assert_array_equal(a[:,-1], b[:,0])
        if len(q)==N*N:
            np.testing.assert_array_equal(b[:,-1,1], np.full(DRAWS, q.max()))
            np.testing.assert_array_equal(b[:,-1,0], np.full(DRAWS, q[ordered[0]]))
        for panel, scores in enumerate((a, b)):
            sums[panel, ..., 0] += scores
            sums[panel, ..., 1] += scores >= .23
            sums[panel, ..., 2] += scores >= .49
        sites += 1
    if not sites:
        raise ValueError(f"No interfaces have 15 complete seeds for {score_column}")
    draws = sums / sites
    if paired_gain:
        draws[1] -= draws[0]
    stats = np.stack([draws.mean(axis=1), *np.quantile(draws, [.025,.975], axis=1)], axis=-1)
    records = [(panel, k+1, label, metric, *stats[i,k,j,m])
               for i,panel in enumerate(["2A","2B"]) for k in range(N)
               for j,label in enumerate([{"iptm":"ipTM-selected","deeprank_dockq":"DeepRank-selected"}[score_column],"Oracle"]) for m,metric in enumerate(METRICS)]
    frame = pd.DataFrame(records, columns=["panel","count","selector","metric","mean","draw_p025","draw_p975"])
    return frame,sites,len(structures)


def plot(df, sites, structures, target):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","DejaVu Sans"],
                         "font.size":7.2,"pdf.fonttype":42,"axes.linewidth":.55})
    selected, oracle = "#17618A", "#595959"
    fig, axes = plt.subplots(2,3,figsize=(7.20,4.32),sharey="col")
    fig.subplots_adjust(left=.062,right=.99,top=.835,bottom=.162,wspace=.26,hspace=.63)
    titles = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)", "Medium or better (DockQ ≥ 0.49)"]
    limits = [(.38,.80),(.50,1.015),(.39,.875)]
    ticks = [[.4,.5,.6,.7,.8],[.5,.6,.7,.8,.9,1.],[.4,.5,.6,.7,.8]]
    for row,(panel,letter,title,xlabel) in enumerate([
        ("2A","a","Seed scaling at one pose per seed","Seeds"),
        ("2B","b","Pose scaling at 15 fixed seeds","Poses per seed"),
    ]):
        header_y = [.964,.477][row]
        fig.text(.012,header_y,letter,fontsize=11.8,weight="bold",va="center")
        fig.text(.061,header_y,title,fontsize=8.9,weight="bold",va="center")
        for col, metric in enumerate(METRICS):
            ax = axes[row,col]
            if row==0:
                ax.set_title(titles[col],loc="left",fontsize=7.25,pad=5)
            for label,color,style in [("Oracle",oracle,(0,(3.2,1.6))),
                                      ("ipTM-selected",selected,"-")]:
                series = df[df.panel.eq(panel) & df.metric.eq(metric) & df.selector.eq(label)].sort_values("count")
                x,y,lo,hi = (series[c].to_numpy() for c in ["count","mean","draw_p025","draw_p975"])
                ax.fill_between(x,lo,hi,color=color,alpha=.16,lw=0)
                ax.plot(x,y,color=color,linestyle=style,lw=1.4,label=label)
                delta = y[-1]-y[0]
                gain = f"{delta:+.3f}" if col==0 else f"{100*delta:+.1f} pp"
                ax.annotate(gain,(15,hi[-1]),xytext=(0,2.6),textcoords="offset points",
                            ha="right",va="bottom",fontsize=7.2,color=color)
            ax.set(xlabel=xlabel,xlim=(1,15.15),xticks=[1,5,10,15],ylim=limits[col],yticks=ticks[col])
            if col:
                ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            ax.spines[["top","right"]].set_visible(False)
            ax.spines[["left","bottom"]].set_color("#4F5356")
            ax.tick_params(length=2.1,width=.55,pad=2.4,labelsize=6.8)
            ax.xaxis.labelpad=2
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles[::-1],labels[::-1],loc="center right",bbox_to_anchor=(.997,.964),
               frameon=False,ncol=2,handlelength=2.3,columnspacing=1.3,fontsize=7.2)
    fig.text(.061,.056,f"SAbDab2: {sites:,} interfaces from {structures} structures. "
             "Bands span the middle 95% of 300 draws.",fontsize=6.9,color="#40454A")
    fig.text(.061,.025,"Labels give the change from 1 to 15; pp = percentage points.",
             fontsize=6.9,color="#40454A")
    fig.savefig(target,dpi=330,facecolor="white")
    fig.savefig(Path(target).with_suffix(".pdf"),facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master",type=Path)
    frame,sites,structures=compute(parser.parse_args().master)
    frame.to_csv(HERE/"figure2_iptm_15poses.csv",index=False)
    plot(frame,sites,structures,HERE/"figure2_iptm_15poses.png")
    print(sites,structures)
    print(frame[frame["count"].isin([1,5,10,15])].to_string(index=False))
