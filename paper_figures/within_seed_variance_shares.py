"""Within-seed shares of population variance on balanced, paired 15 x 15 pose pools."""
import argparse
from pathlib import Path

from figure2_iptm_15poses import HERE, POSE_IDS
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

METRICS = ["dockq", "iptm", "deeprank_dockq"]
KEY = ["split", "structure", "interface"]
STEM = "within_seed_variance_shares"


def compute(source):
    cols = ["dataset", *KEY, "seed", "pose", *METRICS]
    data = pd.read_csv(source, usecols=cols, low_memory=False)
    data = data[data.dataset.eq("sabdab") & data.pose.isin(POSE_IDS)].sort_values(KEY + ["seed", "pose"])
    assert not data.duplicated(KEY + ["seed", "pose"]).any()
    data = data[np.isfinite(data[METRICS]).all(axis=1)]
    data = data[data.groupby(KEY + ["seed"]).pose.transform("size").eq(15)]
    rng = np.random.default_rng(20261129)
    sites = []
    for _, structure in data.groupby(KEY[:2], sort=True):
        seed_order = rng.permutation(np.sort(structure.seed.unique()))
        for name, site in structure.groupby("interface"):
            eligible = seed_order[np.isin(seed_order, site.seed.unique())]
            if len(eligible) < 15:
                continue
            chosen = np.sort(eligible[:15])
            sample = site[site.seed.isin(chosen)]
            np.testing.assert_array_equal(sample.pose, np.tile(POSE_IDS,15))
            x = sample[METRICS].to_numpy().reshape(15,15,len(METRICS))
            within = x.var(axis=1).mean(axis=0)
            across = x.mean(axis=1).var(axis=0)
            total = x.var(axis=(0,1))
            np.testing.assert_allclose(within + across, total, atol=1e-14)
            row = {"split": site.split.iloc[0], "structure": site.structure.iloc[0],
                   "interface": name, "seeds": " ".join(map(str,chosen))}
            for i,metric in enumerate(METRICS):
                row[f"{metric}_within_share"] = within[i]/total[i] if np.ptp(x[:,:,i]) > 0 else np.nan
                row[f"{metric}_within_var"] = within[i]
                row[f"{metric}_across_var"] = across[i]
            sites.append(row)
    return pd.DataFrame(sites)


def plot(data):
    fields = [f"{m}_within_share" for m in METRICS]
    paired = data.dropna(subset=fields)
    fig, axes = plt.subplots(1, 2, figsize=(8.2,4.8))
    fig.subplots_adjust(left=.09,right=.98,top=.79,bottom=.22,wspace=.28)
    for ax, label, field, color in zip(axes,["Protenix ipTM","DeepRank-Ab"],fields[1:],["#1d6487","#8a5479"]):
        x,y = paired[fields[0]], paired[field]
        ax.plot([0,1],[0,1],ls="--",lw=1,color="#686868",zorder=1)
        ax.scatter(x,y,color=color,s=12,alpha=.46,linewidth=0,zorder=2,clip_on=False)
        ax.set(xlim=(0,1),ylim=(0,1),aspect="equal",xlabel="Within-seed share of DockQ variance",
               ylabel=f"Within-seed share of {label} variance")
        ax.set_title(label, loc="left",fontsize=11,weight="bold")
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_ticks([0,.25,.5,.75,1])
            axis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=8)
        print(label, "below", (y<x).sum(), "of",len(x), "median share", y.median())
    fig.text(.09,.925,"How much variation comes from poses within the same seed?",fontsize=14,weight="bold")
    fig.text(.09,.065,f"One dot per SAbDab2 interface (n = {len(paired):,}). Both panels use identical 15-seed × 15-pose pools.\nBelow the diagonal, the score has a smaller within-seed share than DockQ.",fontsize=8.5)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"{STEM}.{ext}",dpi=260,facecolor="white")
    plt.close(fig)
    print("median DockQ",paired[fields[0]].median(),"zero variance omissions",len(data)-len(paired))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master",type=Path)
    data=compute(parser.parse_args().master)
    data.to_csv(HERE/f"{STEM}.csv",index=False)
    plot(data)
