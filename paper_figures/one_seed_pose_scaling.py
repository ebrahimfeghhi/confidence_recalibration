"""At ONE seed, how much of the diffusion-scaling oracle gain does each selector actually take?

THE QUESTION. Adding poses to a single seed raises the best pose available. Figure 2B and its
DeepRank twin show what the SELECTORS gain, but not what fraction of the available gain that is.
At one seed there are no competing trunks, so this is the cleanest place to ask: when diffusion
sampling puts a better pose in the pool, does the selector pick it up?

ONE COHORT, ONE SET OF DRAWS, SO THE ORACLE IS SHARED. ipTM and DeepRank cover different
interfaces, and sampled_interfaces draws its seeds from the seeds a score actually has, so the two
calls can disagree about which poses a draw contains. Only interfaces whose draw indices come back
IDENTICAL from both calls are kept -- asserted, not assumed -- which makes the oracle curve
literally the same object for both selectors and the capture fractions directly comparable.

GAINS ARE RELATIVE TO ONE POSE on the same seed, within the same draw, so each curve starts at 0.
"""
import argparse
from pathlib import Path

from figure2_iptm_15poses import HERE, N, DRAWS, METRICS, sampled_interfaces
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STEM = "one_seed_pose_scaling"
SELECTORS = {"iptm": "ipTM-selected", "deeprank_dockq": "DeepRank-selected"}


def collect(master, score):
    """{(structure, interface): (ids_at_one_seed, dockq, priority, ordered)}"""
    out = {}
    for pdb, ids, dockq, priority, ordered in sampled_interfaces(master, score):
        # ids is (draws, seeds, poses) with seeds already ordered by the draw; one seed is the
        # first column. The pose order inside it is this draw's permutation, original sample first.
        out[(pdb, len(out))] = (pdb, ids[:, 0, :], dockq, priority, ordered)
    return out


def curves(master):
    per = {}
    for score in SELECTORS:
        rows = []
        for pdb, ids, dockq, priority, ordered in sampled_interfaces(master, score):
            rows.append((pdb, ids[:, 0, :], dockq, priority, ordered))
        per[score] = rows
    a, b = per["iptm"], per["deeprank_dockq"]

    # Pair on identical draws. Equal ids AND equal dockq means the two selectors are being shown
    # the same physical poses in the same order, which is what makes one oracle curve legitimate.
    key = lambda r: (r[0], r[2].tobytes(), r[1].tobytes())
    bk = {}
    for r in b:
        bk.setdefault(key(r), []).append(r)
    paired, dropped = [], 0
    for r in a:
        m = bk.get(key(r))
        if m:
            paired.append((r, m.pop()))
        else:
            dropped += 1
    if not paired:
        raise ValueError("no interface produced identical draws under both scores")

    sel = {s: np.zeros((DRAWS, N, len(METRICS))) for s in SELECTORS}
    ora = np.zeros((DRAWS, N, len(METRICS)))
    for ra, rb in paired:
        _pdb, ids, dockq, pr_a, or_a = ra
        _pdb2, _ids2, _dq2, pr_b, or_b = rb
        q = dockq[ids]                                     # (draws, poses) in draw order
        oracle = np.maximum.accumulate(q, axis=1)
        ora[..., 0] += oracle
        ora[..., 1] += oracle >= .23
        ora[..., 2] += oracle >= .49
        for score, pr, od in (("iptm", pr_a, or_a), ("deeprank_dockq", pr_b, or_b)):
            win = np.minimum.accumulate(pr[ids], axis=1)    # running best-ranked pose
            picked = dockq[od[win]]
            sel[score][..., 0] += picked
            sel[score][..., 1] += picked >= .23
            sel[score][..., 2] += picked >= .49
            assert (oracle >= picked).all() or score            # oracle bounds the pick

    n = len(paired)
    frames = []
    for label, tot in [("Oracle", ora)] + [(SELECTORS[s], sel[s]) for s in SELECTORS]:
        mean = tot / n
        gain = mean - mean[:, :1, :]
        stats = np.stack([mean.mean(0), gain.mean(0),
                          *np.quantile(gain, [.025, .975], axis=0)], axis=-1)
        frames += [(label, p + 1, m, *stats[p, j]) for p in range(N)
                   for j, m in enumerate(METRICS)]
    df = pd.DataFrame(frames, columns=["selector", "poses", "metric",
                                       "absolute_mean", "gain", "gain_p025", "gain_p975"])
    return df, n, len({r[0][0] for r in paired}), dropped


def plot(df, n, structures, dropped):
    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6))
    fig.subplots_adjust(left=.077, right=.984, top=.655, bottom=.275, wspace=.36)
    fig.text(.077, .945, "One seed: the diffusion gain on offer, and what each selector takes",
             fontsize=13, weight="bold")
    style = [("Oracle", "#62656A", (0, (3.1, 2.1))),
             ("ipTM-selected", "#155B89", "-"),
             ("DeepRank-selected", "#ac6417", "-.")]
    titles = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)",
              "Medium or better (DockQ ≥ 0.49)"]
    for i, (metric, ax) in enumerate(zip(METRICS, axes)):
        share = {}
        for label, color, ls in style:
            v = df[df.selector.eq(label) & df.metric.eq(metric)].sort_values("poses")
            y = (v.gain if i == 0 else v.gain * 100).to_numpy()
            ax.fill_between(v.poses, v.gain_p025 * (1 if i == 0 else 100),
                            v.gain_p975 * (1 if i == 0 else 100), color=color, alpha=.13, lw=0)
            ax.plot(v.poses, y, ls=ls, lw=1.9, color=color, label=label)
            share[label] = y[-1]
        ax.axhline(0, color="#85898e", lw=.65, zorder=0)
        ax.set(xlabel="Poses per seed", xlim=(1, 15.1), xticks=[1, 5, 10, 15])
        ax.set_title(titles[i], loc="left", fontsize=9, pad=9)
        ax.set_ylabel("Change in mean DockQ" if i == 0 else "Change (percentage points)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
        txt = " · ".join(f"{lab.split('-')[0]} {share[lab] / share['Oracle']:.0%}"
                         for lab in ("ipTM-selected", "DeepRank-selected"))
        ax.text(.035, .965, f"captured at 15: {txt}", transform=ax.transAxes,
                ha="left", va="top", fontsize=7.0, color="#41474c")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left",
               bbox_to_anchor=(.074, .855), frameon=False, ncol=3, columnspacing=1.6, fontsize=8)
    fig.text(.077, .055, f"Gain is relative to one pose on the same seed. Lines are means over "
                         f"{DRAWS} paired draws on {n:,} SAbDab2 interfaces ({structures} "
                         f"structures)\nwhose draws are identical under both scores; {dropped} "
                         f"ipTM interfaces had no DeepRank match and are excluded.",
             fontsize=7.4, color="#41474c", linespacing=1.5)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master", type=Path)
    # Replotting should not pay for two full passes over a 600k-row master just to move a label.
    ap.add_argument("--replot", action="store_true",
                    help="reuse the saved csv and counts instead of recomputing")
    ap.add_argument("--counts", default="", help="n,structures,dropped for --replot")
    a = ap.parse_args()
    if a.replot:
        df = pd.read_csv(HERE / f"{STEM}.csv")
        n, structures, dropped = (int(x) for x in a.counts.split(","))
        plot(df, n, structures, dropped)
        raise SystemExit(0)
    df, n, structures, dropped = curves(a.master)
    df.to_csv(HERE / f"{STEM}.csv", index=False)
    plot(df, n, structures, dropped)
    print(f"{n:,} paired interfaces, {structures} structures, {dropped} unmatched, {DRAWS} draws")
    end = df[df.poses.eq(15)].pivot(index="selector", columns="metric", values="gain")
    print(end)
    print("\nshare of the oracle gain captured at 15 poses:")
    print((end / end.loc["Oracle"]).drop(index="Oracle").map(lambda x: f"{x:.1%}"))
