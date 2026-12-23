"""Reproduce the Figure 2 comparisons using saved DeepRank-Ab scores."""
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
N_SEEDS = 15
N_DRAWS = 300
POSES = (1, 10)
SELECTORS = ("DeepRank pick", "Oracle")
METRICS = ("Mean DockQ", "DockQ ≥ 0.23", "DockQ ≥ 0.49")


def cohort_draws(data, scores):
    rng = np.random.default_rng(20261128)
    data = data.loc[data.dataset.eq("sabdab") & (
        (data.pose_set.eq("orig") & data.pose.isin(range(5))) |
        (data.pose_set.eq("regen") & data.pose.isin(range(100, 105)))
    )].drop_duplicates().sort_values(KEY)
    if data.duplicated(KEY).any() or not np.isfinite(data[["dockq", "iptm"]]).all().all():
        raise ValueError("Original and regenerated pose IDs must have unique, finite scores.")
    scores = scores.rename(columns={"dockq":"saved_dockq"})
    data = data.merge(scores, on=KEY, how="left", validate="one_to_one")
    matched = data.deeprank.notna()
    np.testing.assert_array_equal(data.loc[matched, "dockq"], data.loc[matched, "saved_dockq"])
    totals = np.zeros((N_DRAWS, N_SEEDS, 2, 2, 3))
    nsites = n_fixed = 0
    structures = set()
    last_structure = None
    seeds_by_structure = data.groupby("structure").seed.unique()
    for (pdb, interface), group in data.groupby(["structure", "interface"]):
        complete = group[group.groupby("seed").pose.transform("size").eq(10)]
        quality = complete.dockq.to_numpy().reshape(-1, 10)
        if len(quality) < N_SEEDS:
            continue
        if pdb != last_structure:
            # Share each physical seed and pose draw across interfaces of a complex.
            seed_ids = np.sort(seeds_by_structure[pdb])
            priorities = rng.random((N_DRAWS, len(seed_ids)))
            original_samples = rng.integers(5, size=priorities.shape)
            last_structure = pdb
        # Advance the RNG for every original Figure 2 structure before dropping
        # unscored seeds. This preserves common seed priorities and pose draws.
        complete = complete[complete.groupby("seed").deeprank.transform("count").eq(10)]
        scores = complete.deeprank.to_numpy().reshape(-1, 10)
        quality = complete.dockq.to_numpy().reshape(-1, 10)
        if len(quality) < N_SEEDS:
            continue
        assert np.isfinite(scores).all()
        assert np.array_equal(complete.pose.to_numpy().reshape(-1,10)[0], [0,1,2,3,4,100,101,102,103,104])
        cols = np.searchsorted(seed_ids, complete.seed.unique())
        seeds = priorities[:, cols].argsort(axis=1)[:, :N_SEEDS]
        original = np.take_along_axis(original_samples[:, cols], seeds, axis=1)
        nsites += 1
        structures.add(pdb)
        n_fixed += int(len(quality) == N_SEEDS)
        for arm, nposes in enumerate(POSES):
            if nposes == 1:
                sample = original
                per_seed_oracle = quality[seeds, sample]
            else:
                sample = scores.argmax(axis=1)[seeds]
                per_seed_oracle = quality.max(axis=1)[seeds]
            oracle = np.maximum.accumulate(per_seed_oracle, axis=1)
            ids = seeds * 10 + sample
            best_id = ids[:, 0]
            for k in range(N_SEEDS):
                new = ids[:, k]
                best_score, new_score = scores.flat[best_id], scores.flat[new]
                # Equal DeepRank score selects the lower seed ID, then the lower sample ID.
                best_id = np.where((new_score > best_score) |
                                   ((new_score == best_score) & (new < best_id)), new, best_id)
                pick = quality.flat[best_id]
                assert np.all(oracle[:, k] >= pick)
                for sel, q in enumerate([pick, oracle[:, k]]):
                    totals[:, k, arm, sel, 0] += q
                    totals[:, k, arm, sel, 1] += q >= .23
                    totals[:, k, arm, sel, 2] += q >= .49
                    if len(quality) == N_SEEDS and nposes == 10 and k + 1 == N_SEEDS:
                        assert np.all(q == q[0])
    values = totals / nsites
    np.testing.assert_allclose(values[:, 0, 0, 0], values[:, 0, 0, 1])
    print(f"{n_fixed}/{nsites} interfaces use all complete seeds at 15 × 10")
    return values, nsites, len(structures)



def plot(avg, lo, hi, nsites, npdb, output):
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.4))
    fig.subplots_adjust(left=.06, right=.985, top=.73, bottom=.21, wspace=.25)
    x = np.arange(1, N_SEEDS+1)
    titles = ["Mean DockQ", "Acceptable or better  ·  DockQ ≥ 0.23", "Medium or better  ·  DockQ ≥ 0.49"]
    for metric, ax in enumerate(axes):
        for arm, color in enumerate(["#1d6394", "#b75212"]):
            for sel, label in enumerate(SELECTORS):
                y, lower, upper = (a[:,arm,sel,metric] for a in [avg,lo,hi])
                name = f"{label}, {POSES[arm]} " + ("pose" if arm == 0 else "poses")
                if label == "Oracle":
                    ax.fill_between(x,lower,upper,color=color,alpha=.13,lw=0)
                    ax.plot(x,y,color=color,ls="--",lw=1.85,label=name)
                else:
                    # Separate the two selections visually at each integer seed count.
                    display_x = x + (-.20 if arm == 0 else .20)
                    ax.errorbar(display_x,y,yerr=[y-lower, upper-y],color=color,lw=1.4,
                                elinewidth=.75,capsize=2,capthick=.75,marker="o" if arm==0 else "s",
                                markersize=3.4,markerfacecolor="white" if arm==0 else color,
                                zorder=4,label=name)
        ax.set(xlim=(.65,15.35),xticks=[1,3,5,7,9,11,13,15],xlabel="Number of seeds")
        if metric:
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.set_title(titles[metric],fontsize=11,loc="left",pad=9,weight="bold")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(length=3,labelsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels,handles))
    order = ["DeepRank pick, 1 pose","DeepRank pick, 10 poses","Oracle, 1 pose","Oracle, 10 poses"]
    fig.legend([by_label[k] for k in order], order, loc="upper center",bbox_to_anchor=(.5,.918),
               frameon=False,ncol=4,fontsize=10)
    fig.suptitle(f"DeepRank-Ab   ·   SAbDab2   ·   {nsites:,} interfaces across {npdb} structures",y=.998,fontsize=14,weight="bold")
    fig.text(.5,.028,"Bars and shading show the middle 95% of 300 draws. Selected points are offset horizontally for visibility.",ha="center",fontsize=9,color="#435361")
    fig.savefig(output,dpi=200,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=HERE.parent/"extra_training/training/fold/abag_all_results.csv")
    parser.add_argument("--scores", type=Path, default=HERE/"figure2_deeprank_input.csv.gz")
    parser.add_argument("--output-dir",type=Path,default=HERE)
    args=parser.parse_args()
    data=pd.read_csv(args.input,usecols=[*KEY,"dataset","pose_set","dockq","iptm"])
    scores=pd.read_csv(args.scores, usecols=[*KEY, "dockq", "deeprank"])
    draws,nsites,npdb=cohort_draws(data,scores)
    avg=draws.mean(axis=0)
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,j,k,m in np.ndindex(avg.shape):
        idx=(i,j,k,m)
        rows.append([i+1,POSES[j],SELECTORS[k],METRICS[m],nsites,npdb,avg[idx],lo[idx],hi[idx]])
    pd.DataFrame(rows,columns=["seeds","poses_per_seed","selector","metric","interfaces","structures",
        "estimate","draw_p025","draw_p975"]).to_csv(args.output_dir/"figure2_deeprank_curves.csv",index=False)
    print("At 15 seeds (means)",avg[-1])
    print("15 seed paired selected change, middle 95% of draws",np.quantile(draws[:,-1,1,0,0]-draws[:,-1,0,0,0],[.025,.975]))
    plot(avg,lo,hi,nsites,npdb,args.output_dir/"figure2_deeprank_curves.png")


if __name__ == "__main__":
    main()
