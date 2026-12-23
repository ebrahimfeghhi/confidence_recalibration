#!/usr/bin/env python
"""ORACLE AND SELECTED DockQ AT 5 VERSUS 10 POSES, as distributions over pose sets.

THE UNIT IS ONE (interface, seed) POSE SET, because that is what a user of the model actually
has: one trunk, one chain pair, and k diffusion samples to choose between. Oracle is the max
DockQ over those k; selected is the DockQ of the pose with the highest chain-pair ipTM. Both
read from the master table, so nothing is recomputed here.

PAIRED BY CONSTRUCTION. Only pose sets holding all 10 poses are kept, and the 5-pose arm is the
ORIGINAL five of that same set. So the 5 and 10 columns describe the same pose sets and the gap
between them is the effect of adding poses, not of changing which structures are in the sample.
Pose sets without a regenerated batch -- 3,546 train and 5,810 val83 (pdb, seed) units with no
cached trunk -- are therefore absent from both columns rather than from one.

WHAT THE FOUR VIOLINS ANSWER. If oracle rises from 5 to 10 while selected does not, the extra
poses are being generated and then thrown away by the selector, which is the whole premise of
this project. The paired deltas and their t are printed next to the figure because a violin
cannot show a within-set difference: two distributions can look identical while every single
set moved up.
"""
import argparse
import collections
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=f"{ROOT}/training/fold/abag_all_results.csv")
    ap.add_argument("--splits", default="train,val83")
    ap.add_argument("--out", default=f"{ROOT}/figures/pose_count_violin.png")
    ap.add_argument("--csv-out", default=f"{ROOT}/docs/pose_count_violin.csv")
    a = ap.parse_args()

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats as sps

    # (split, interface, seed) -> pose_set -> [(pose, dockq, iptm)]
    cell = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(a.master) as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] != "sabdab":
                continue
            try:
                cell[(r["split"], r["interface"], int(r["seed"]))][r["pose_set"]].append(
                    (int(r["pose"]), float(r["dockq"]), float(r["iptm"])))
            except (ValueError, KeyError):
                continue

    splits = [s for s in a.splits.split(",") if s]
    res = {s: collections.defaultdict(list) for s in splits}
    for (split, iface, seed), by_set in cell.items():
        if split not in res:
            continue
        orig, regen = sorted(by_set.get("orig", [])), sorted(by_set.get("regen", []))
        if len(orig) < 5 or len(regen) < 5:
            continue
        both = orig + regen
        res[split]["oracle5"].append(max(d for _, d, _ in orig))
        res[split]["sel5"].append(max(orig, key=lambda x: x[2])[1])
        res[split]["oracle10"].append(max(d for _, d, _ in both))
        res[split]["sel10"].append(max(both, key=lambda x: x[2])[1])

    order = ["sel5", "sel10", "oracle5", "oracle10"]
    label = {"sel5": "ipTM pick\n5 poses", "sel10": "ipTM pick\n10 poses",
             "oracle5": "oracle\n5 poses", "oracle10": "oracle\n10 poses"}
    colour = {"sel5": "#4c72b0", "sel10": "#2e4a74", "oracle5": "#dd8452", "oracle10": "#a65b2b"}

    fig, axes = plt.subplots(1, len(splits), figsize=(5.4 * len(splits), 5.2), squeeze=False)
    rows = []
    for ax, split in zip(axes[0], splits):
        data = [np.array(res[split][k]) for k in order]
        n = len(data[0])
        parts = ax.violinplot(data, showextrema=False, widths=0.8)
        for body, k in zip(parts["bodies"], order):
            body.set_facecolor(colour[k])
            body.set_alpha(0.65)
        for i, (k, v) in enumerate(zip(order, data), 1):
            ax.plot([i - 0.2, i + 0.2], [v.mean()] * 2, color="k", lw=2, zorder=3)
            ax.plot([i - 0.14, i + 0.14], [np.median(v)] * 2, color="k", lw=1, ls=":", zorder=3)
            ax.text(i, 1.035, f"{v.mean():.3f}", ha="center", fontsize=9)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels([label[k] for k in order], fontsize=9)
        ax.set_ylim(-0.02, 1.08)
        ax.set_ylabel("DockQ" if split == splits[0] else "")
        ax.set_title(f"sabdab {split}   {n} pose sets\n"
                     f"(solid = mean, dotted = median)", fontsize=10)
        ax.grid(axis="y", alpha=0.25)

        d_or = np.array(res[split]["oracle10"]) - np.array(res[split]["oracle5"])
        d_se = np.array(res[split]["sel10"]) - np.array(res[split]["sel5"])
        t_or, t_se = sps.ttest_1samp(d_or, 0), sps.ttest_1samp(d_se, 0)
        ax.annotate(f"oracle  5->10  {d_or.mean():+.4f}  (t {t_or.statistic:+.1f})\n"
                    f"ipTM pick 5->10 {d_se.mean():+.4f}  (t {t_se.statistic:+.1f})\n"
                    f"headroom at 10  {np.array(res[split]['oracle10']).mean() - np.array(res[split]['sel10']).mean():+.4f}",
                    xy=(0.03, 0.03), xycoords="axes fraction", fontsize=9,
                    bbox=dict(boxstyle="round", fc="white", ec="0.7"))
        for k in order:
            v = np.array(res[split][k])
            rows.append([split, k, n, f"{v.mean():.5f}", f"{np.median(v):.5f}",
                         f"{v.std(ddof=1):.5f}", f"{(v >= 0.49).mean():.5f}"])
        rows.append([split, "delta_oracle_5_10", n, f"{d_or.mean():.5f}", "",
                     f"{d_or.std(ddof=1):.5f}", f"t={t_or.statistic:.2f} p={t_or.pvalue:.2e}"])
        rows.append([split, "delta_sel_5_10", n, f"{d_se.mean():.5f}", "",
                     f"{d_se.std(ddof=1):.5f}", f"t={t_se.statistic:.2f} p={t_se.pvalue:.2e}"])

    fig.suptitle("Adding 5 more diffusion samples to the same trunk: "
                 "what the oracle gains and what ipTM keeps", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170)
    os.makedirs(os.path.dirname(a.csv_out), exist_ok=True)
    with open(a.csv_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "quantity", "n_pose_sets", "mean", "median", "sd",
                    "success_at_0.49_or_note"])
        w.writerows(rows)
    for r in rows:
        print("  " + "  ".join(str(x).ljust(12) for x in r))
    print(f"\n-> {a.out}\n-> {a.csv_out}")


if __name__ == "__main__":
    main()
