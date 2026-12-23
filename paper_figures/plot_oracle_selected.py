"""Plot top-1 and oracle docking quality from the repository's master CSV.

Run from any directory: python paper_figures/plot_oracle_selected.py
Optional flags: --input PATH --output-dir PATH
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "extra_training/training/fold/abag_all_results.csv"
SITE = ["dataset", "structure", "interface"]
POSE = SITE + ["seed", "pose"]
NAMES = {"sabdab": "SAbDab2", "pxm": "PXMeter 2025", "foldbench": "FoldBench"}
ACCEPTABLE = 0.23


def pools(path):
    cols = POSE + ["dockq", "iptm", "pose_set"]
    data = pd.read_csv(path, usecols=cols)
    data = data.loc[data.dataset.isin(NAMES) & data.pose_set.eq("orig")
                    & data.pose.isin(range(5))].copy()
    if not np.isfinite(data[["dockq", "iptm"]]).all().all():
        raise ValueError("Original poses contain missing or nonfinite scores")
    data = data.drop_duplicates(POSE + ["dockq", "iptm"])
    if data.duplicated(POSE).any():
        raise ValueError("Duplicate pose IDs have conflicting scores")
    data = data.sort_values(POSE)
    sab = data.loc[data.dataset.eq("sabdab")]
    seed = SITE + ["seed"]
    sizes = sab.groupby(seed, sort=False).size().rename("n").reset_index()
    complete = sizes.loc[sizes.n.eq(5)]
    eligible = complete.loc[complete.groupby(SITE).seed.transform("size").ge(15)]
    first = eligible.groupby(SITE, sort=False).head(15)
    sab = sab.merge(first[seed], on=seed, validate="many_to_one")
    assert sab.groupby(SITE).size().eq(75).all()
    return pd.concat([sab, data.loc[data.dataset.ne("sabdab")]]).sort_values(POSE)


def plot(name, rows, subtitle, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.7))
    fig.subplots_adjust(left=.10, right=.98, top=.72, bottom=.16, wspace=.36)
    fig.text(.10, .92, name, fontsize=17, fontweight="bold")
    fig.text(.10, .843, subtitle, fontsize=9, color="#475569")
    for ax, metric, heading in zip(axes, ["mean_dockq", "frac_acceptable"],
                                  ["Mean DockQ", "Acceptable interfaces"]):
        vals = rows[metric].to_numpy()
        bars = ax.bar(["Oracle", "ipTM pick"], vals, width=.56,
                      color=["#3E5265", "#24847D"], zorder=2)
        pct = metric == "frac_acceptable"
        for bar, value in zip(bars, vals):
            label = f"{value:.1%}" if pct else f"{value:.3f}"
            ax.text(bar.get_x() + bar.get_width()/2, value + .025, label,
                    ha="center", fontsize=11, fontweight="bold")
        ax.set_title(heading, loc="left", fontsize=11, pad=8)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, .25, .5, .75, 1])
        if pct:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#e1e7eb", linewidth=.8, zorder=0)
        ax.tick_params(length=0, labelsize=9, pad=5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#aab5bc")
    fig.text(.10, .032, "Acceptable = DockQ ≥ 0.23. Each interface contributes one pick per selector.",
             fontsize=8, color="#475569")
    fig.savefig(out, dpi=240, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = pools(args.input).reset_index(drop=True)
    records = []
    for dataset, name in NAMES.items():
        poses = data.loc[data.dataset.eq(dataset)]
        groups = poses.groupby(SITE, sort=False)
        n = groups.ngroups
        if not n:
            raise ValueError(f"No eligible interfaces for {name}")
        oracle = groups.dockq.max()
        # idxmax picks the first tie in ascending (seed, pose) order.
        selected = poses.loc[groups.iptm.idxmax()].set_index(SITE).dockq
        assert (oracle >= selected.reindex(oracle.index)).all()
        counts = groups.size()
        for selector, grades in [("Oracle", oracle), ("ipTM pick", selected)]:
            records.append(dict(dataset=name, selector=selector, interfaces=n,
                                structures=poses.structure.nunique(), pose_interface_rows=len(poses),
                                min_candidates=counts.min(), max_candidates=counts.max(),
                                mean_dockq=grades.mean(), acceptable=grades.ge(ACCEPTABLE).sum(),
                                frac_acceptable=grades.ge(ACCEPTABLE).mean()))
        budget = ("15 seeds × 5 poses per interface" if dataset == "sabdab" else
                  f"{counts.min():,}–{counts.max():,} original poses per interface")
        plot(name, pd.DataFrame(records[-2:]), f"{n:,} interfaces  •  {budget}",
             args.output_dir / f"{dataset}_oracle_selected.png")
    summary = pd.DataFrame(records)
    summary.to_csv(args.output_dir / "oracle_selected_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
