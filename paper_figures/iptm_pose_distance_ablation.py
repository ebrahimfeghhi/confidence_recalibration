"""Paired Protenix seed scaling with and without the two pose-distance inputs."""
import argparse
from pathlib import Path

from figure2_iptm_15poses import DRAWS, HERE, KEY, METRICS, N, POSE_IDS, sampled_interfaces
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

STEM = "iptm_pose_distance_ablation"
LABELS = {"iptm": "Standard ipTM", "iptm_blind": "ipTM without pose-distance inputs"}


def compute(master):
    frame = pd.read_csv(master, usecols=[*KEY, "dataset", "pose_set", "dockq", *LABELS])
    frame = frame[frame.dataset.eq("sabdab") & frame.pose.isin(POSE_IDS)].sort_values(KEY)
    frame = frame[np.isfinite(frame[list(LABELS) + ["dockq"]]).all(axis=1)]
    frame = frame[frame.groupby(KEY[:3]).pose.transform("size").eq(N)]
    frame = frame[frame.groupby(KEY[:2]).seed.transform("nunique").ge(N)]
    assert not frame.duplicated(KEY).any()
    assert frame.groupby(KEY[:3]).iptm_blind.nunique().eq(1).all()

    totals = np.zeros((2, DRAWS, N, len(METRICS)))
    sites = frame.groupby(KEY[:2])
    draws = sampled_interfaces(master, "iptm_blind")
    for ((pdb, _), site), (pdb_draw, ids, dockq, _, _) in zip(sites, draws, strict=True):
        assert pdb == pdb_draw
        np.testing.assert_array_equal(site.dockq, dockq)
        candidates = ids[:, :, 0]
        assert np.isin(site.pose.to_numpy()[candidates], range(5)).all()
        for i, column in enumerate(LABELS):
            # Input is sorted by seed, sample, so ties prefer the lower seed.
            ordered = np.argsort(-site[column].to_numpy(), kind="stable")
            priority = np.argsort(ordered)
            winners = ordered[np.minimum.accumulate(priority[candidates], axis=1)]
            quality = dockq[winners]
            totals[i] += np.stack([quality, quality >= .23, quality >= .49], axis=-1)
    values = totals / sites.ngroups
    np.testing.assert_array_equal(values[0, :, 0], values[1, :, 0])
    rows = []
    for column, series in zip(LABELS, values):
        for j, metric in enumerate(METRICS):
            v = series[:, :, j]
            lo, hi = np.quantile(v, [.025, .975], axis=0)
            rows.extend(zip([column]*N, [metric]*N, range(1, N+1), v.mean(axis=0), lo, hi))
    return pd.DataFrame(rows, columns=["selector","metric","seeds","mean","p025","p975"]), sites.ngroups, frame.structure.nunique()


def plot(df, n_sites, n_structures):
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4))
    for j,(ax, metric) in enumerate(zip(axes, METRICS)):
        for (column, label), color, line in zip(LABELS.items(), ["#16638c","#b36324"], ["-","--"]):
            s = df[df.selector.eq(column) & df.metric.eq(metric)]
            ax.fill_between(s.seeds, s.p025, s.p975, color=color, alpha=.12, lw=0)
            ax.plot(s.seeds,s["mean"],color=color,ls=line,lw=2,label=label)
        ax.set(xlabel="Number of seeds",xticks=[1,5,10,15],xlim=(1,15))
        ax.set_title(["Mean selected DockQ","Acceptable (DockQ ≥ 0.23)","Medium or better (DockQ ≥ 0.49)"][j],fontsize=10,loc="left")
        if j:
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.subplots_adjust(left=.056,right=.985,top=.71,bottom=.24,wspace=.32)
    fig.text(.056,.935,"Protenix seed scaling with one pose per seed",fontsize=13,weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.05,.91),frameon=False,ncol=2,fontsize=9)
    fig.text(.056,.045,f"{n_sites:,} SAbDab2 interfaces from {n_structures} structures. Shading spans the middle 95% of 300 paired draws.",fontsize=8)
    for ext in ["png","pdf"]:
        fig.savefig(HERE/f"{STEM}.{ext}",dpi=260,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master",type=Path)
    df,n_sites,n_structures = compute(parser.parse_args().master)
    reference = pd.read_csv(HERE/"figure2_values.csv").query("poses_per_seed == 1 and selector == 'ipTM-selected'")
    reference = reference.merge(df[df.selector.eq("iptm")],on=["metric","seeds"],validate="one_to_one")
    np.testing.assert_allclose(reference.mean_x,reference.mean_y,atol=1e-12)
    df.to_csv(HERE/f"{STEM}.csv",index=False)
    plot(df,n_sites,n_structures)
    print(df[df.seeds.isin([1,15])].to_string(index=False))
