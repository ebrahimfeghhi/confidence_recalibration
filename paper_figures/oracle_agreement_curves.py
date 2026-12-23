"""Figure 2 draws with trunk agreement read from the DockQ-winning pose."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figure2_seed_curves import HERE, KEY, N_DRAWS, N_SEEDS, POSES


def summarize(master):
    raw = pd.read_csv(master, usecols=[*KEY, "dockq", "iptm", "dataset", "pose_set"])
    raw = raw.loc[raw.dataset.eq("sabdab") & (
        (raw.pose_set.eq("orig") & raw.pose.isin(range(5))) |
        (raw.pose_set.eq("regen") & raw.pose.isin(range(100, 105)))
    )].drop_duplicates().sort_values(KEY)
    agreement = pd.read_csv(HERE / "figure3_input.csv.gz", float_precision="round_trip")
    agreement = agreement.rename(columns={"site":"interface", "pdb":"structure", "sample":"pose"})
    seeds_by_structure = raw.groupby("structure").seed.unique()
    complete = raw.loc[raw.groupby(KEY[:3]).pose.transform("size").eq(10)]
    complete = complete.loc[complete.groupby(KEY[:2]).seed.transform("nunique").ge(N_SEEDS)]
    data = complete.merge(agreement[KEY + ["agreement_pct","dockq"]], how="outer",
                          on=KEY, validate="one_to_one", indicator=True, suffixes=("", "_check"))
    assert data._merge.eq("both").all()
    np.testing.assert_allclose(data.dockq, data.dockq_check, rtol=0, atol=1e-12)
    rng = np.random.default_rng(20261128)
    totals = np.zeros((N_DRAWS, N_SEEDS, len(POSES), 2))
    n = 0
    for pdb, structure in data.sort_values(KEY).groupby("structure"):
        # The random number order and seed universe match Figure 2, including
        # seeds that lack ten poses for a particular interface.
        seed_ids = np.sort(seeds_by_structure[pdb])
        priorities = rng.random((N_DRAWS, len(seed_ids)))
        original_samples = rng.integers(5, size=priorities.shape)
        for _, site in structure.groupby("interface"):
            q = site.dockq.to_numpy().reshape(-1,10)
            agreement_pct = site.agreement_pct.to_numpy().reshape(-1,10)
            cols = np.searchsorted(seed_ids, site.seed.unique())
            seeds = priorities[:,cols].argsort(axis=1)[:,:N_SEEDS]
            original = np.take_along_axis(original_samples[:,cols], seeds, axis=1)
            for arm, per_seed_sample in enumerate([original, q.argmax(axis=1)[seeds]]):
                ids = seeds * 10 + per_seed_sample
                winner = ids[:,0]
                for k, candidate in enumerate(ids.T):
                    # With equal DockQ, take the lower seed, then lower sample ID.
                    replace = (q.flat[candidate] > q.flat[winner]) | (
                        (q.flat[candidate] == q.flat[winner]) & (candidate < winner))
                    winner = np.where(replace, candidate, winner)
                    totals[:,k,arm,0] += q.flat[winner]
                    totals[:,k,arm,1] += agreement_pct.flat[winner]
            n += 1
    values = totals / n
    stats = [values.mean(axis=0), *np.quantile(values, [.025,.975], axis=0)]
    rows = []
    for k, arm, metric in np.ndindex(stats[0].shape):
        rows.append([k+1, POSES[arm], ["DockQ","Agreement percentile"][metric],
                     *[arr[k,arm,metric] for arr in stats]])
    df = pd.DataFrame(rows, columns=["seeds","poses_per_seed","metric","estimate","draw_p025","draw_p975"])
    ref = pd.read_csv(HERE / "figure2_seed_curves.csv").query("selector == 'Oracle' and metric == 'Mean DockQ'")
    assert n == ref.interfaces.iloc[0] and data.structure.nunique() == ref.structures.iloc[0]
    compare = ["estimate","draw_p025","draw_p975"]
    np.testing.assert_allclose(df.query("metric == 'DockQ'").set_index(["seeds","poses_per_seed"])[compare],
                               ref.set_index(["seeds","poses_per_seed"])[compare], rtol=0, atol=1e-12)
    return df


def draw_curves(df, axes):
    for ax, metric, title, ylabel in zip(axes, ["DockQ","Agreement percentile"],
            ["Quality of the best pose","Trunk agreement of the same pose"],
            ["Mean oracle DockQ","Mean agreement percentile"]):
        for poses, color, marker in zip(POSES, ["#1d6394","#b75212"], ["o","s"]):
            points = df.loc[df.metric.eq(metric) & df.poses_per_seed.eq(poses)]
            x = points.seeds.to_numpy()
            ax.fill_between(x, points.draw_p025.to_numpy(), points.draw_p975.to_numpy(), color=color,
                            alpha=.15, linewidth=0)
            ax.plot(x, points.estimate, color=color, marker=marker, markersize=3.7, lw=2,
                    label=f"{poses} {'pose' if poses == 1 else 'poses'} per seed")
        ax.set(xlabel="Number of seeds", ylabel=ylabel, xticks=[1,3,5,7,9,11,13,15], xlim=(.7,15.3))
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=10)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)


def plot(df):
    fig, axes = plt.subplots(1, 2, figsize=(9.4,4.25))
    fig.subplots_adjust(left=.082, right=.975, bottom=.16, top=.72, wspace=.32)
    draw_curves(df, axes)
    fig.suptitle("SAbDab2  ·  1,080 interfaces", y=.97, fontsize=14, weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,.90),
               ncol=2, frameon=False)
    fig.savefig(HERE / "oracle_agreement_curves.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    df = summarize(parser.parse_args().master)
    df.to_csv(HERE / "oracle_agreement_curves.csv", index=False)
    plot(df)
    print(df[df.seeds.isin([3,15])].to_string(index=False))
