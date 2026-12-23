"""Does a scorer move as much within a seed as across seeds, for the same change in DockQ?

Figure 5 showed ipTM converts almost none of the diversity diffusion creates within a seed,
even at matched oracle gain. That says the selector fails there; it does not say whether the
score is flat or merely pointed the wrong way.

This measures it directly on PAIRS of poses. A pair has two numbers: how far apart its DockQ
is, and how far apart its score is. Binning by the first and averaging the second gives the
scorer's sensitivity -- how much score it spends per unit of real quality difference. One curve
for pairs drawn from the SAME seed (one trunk, different diffusion noise) and one for pairs
from DIFFERENT seeds. Matching on |dDockQ| is what makes the two comparable: the same question
the figure asked of the pick, asked of the raw score.

If the same-seed curve sits lower, the scorer registers less signal for an identical change in
quality, and the failure is a blind scorer rather than a miscalibrated one.

MAGNITUDE IS ONLY HALF OF IT, so the last panel adds direction: the rank correlation between
score and DockQ, computed within one seed and across seeds. A score can move plenty and still
be useless if the movement does not track quality, and only the two together say whether the
selector had anything to work with.

ipTM WITHOUT POSE INPUTS IS THE CONTROL THAT PINS THE SCALE. It reads only the trunk, which is
shared by every pose of a seed, so its within-seed curve is zero by construction, not by
measurement. That makes it the proof that whatever ipTM does move within a seed is the pose
pathway and nothing else.

PAIR COUNTS ARE BALANCED. Every interface contributes the same number of same-seed and
different-seed pairs, and every interface carries equal weight in the average, so neither a
well-sampled structure nor the far larger population of cross-seed pairs can dominate.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from layout_check import assert_clean
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POSE_IDS = np.array([*range(5), *range(100, 110)])
N = len(POSE_IDS)
EDGES = np.array([0, .05, .10, .15, .20, .30, .40, .60, 1.01])
LABELS = {"iptm": "ipTM", "iptm_blind": "ipTM without pose inputs",
          "deeprank_dockq": "DeepRank-Ab"}
COLORS = {"Same seed": "#5FA8DC", "Different seeds": "#4B2E83"}


def load(master, scores):
    """ONE cohort for every score compared. A pose missing any of them is dropped from all of
    them, so a difference between the panels is the score and not the set of poses behind it --
    iptm_blind is absent on 15% of poses that iptm has."""
    cols = ["dataset", "structure", "interface", "seed", "pose", "pose_set", "dockq", *scores]
    d = pd.read_csv(master, usecols=cols)
    keep = d.dataset.eq("sabdab") & (
        (d.pose_set.eq("orig") & d.pose.between(0, 4)) |
        (d.pose_set.eq("regen") & d.pose.between(100, 109)))
    return d[keep].drop(columns=["dataset", "pose_set"]).dropna(subset=["dockq", *scores])


def grids(frame, score_column):
    """Yield (interface, dockq[seed, pose], score[seed, pose]) for complete 15x15 interfaces."""
    d = frame.dropna(subset=["dockq", score_column])
    full = d.groupby(["interface", "seed"]).pose.transform("nunique").eq(N)
    d = d[full]
    ok = d.groupby("interface").seed.transform("nunique").ge(N)
    d = d[ok].sort_values(["interface", "seed", "pose"])
    for interface, g in d.groupby("interface"):
        seeds = np.sort(g.seed.unique())[:N]
        g = g[g.seed.isin(seeds)]
        q = g.dockq.to_numpy().reshape(N, N)
        s = g[score_column].to_numpy().reshape(N, N)
        yield interface, q, s


def pairs(q, s, rng):
    """(|dDockQ|, |dScore|) for same-seed pairs and an equal number of different-seed pairs."""
    iu = np.triu_indices(N, 1)
    dq_same = np.abs(q[:, iu[0]] - q[:, iu[1]]).ravel()
    ds_same = np.abs(s[:, iu[0]] - s[:, iu[1]]).ravel()

    # Different seeds: draw as many pairs as the same-seed set has, uniformly over seed pairs
    # and pose choices, so the two sets differ only in whether the trunk is shared.
    n = dq_same.size
    si, sj = rng.integers(N, size=n), rng.integers(N, size=n)
    a, b = rng.integers(N, size=n), rng.integers(N, size=n)
    ok = si != sj
    dq_diff = np.abs(q[si[ok], a[ok]] - q[sj[ok], b[ok]])
    ds_diff = np.abs(s[si[ok], a[ok]] - s[sj[ok], b[ok]])
    return (dq_same, ds_same), (dq_diff, ds_diff)


def correlations(frame, score_column, rng):
    """Per-interface Spearman(score, DockQ), within one seed and across seeds."""
    from scipy.stats import spearmanr
    rows = []
    for interface, q, s in grids(frame, score_column):
        w = np.nanmean([spearmanr(q[i], s[i]).statistic for i in range(N)])
        a = np.nanmean([spearmanr(q[np.arange(N), rng.integers(N, size=N)],
                                  s[np.arange(N), rng.integers(N, size=N)]).statistic
                        for _ in range(N)])
        rows.append((interface, w, a))
    return pd.DataFrame(rows, columns=["interface", "Same seed", "Different seeds"])


def binned(dq, ds, stat="median"):
    """Typical |dScore| per |dDockQ| bin; nan where the interface has no pair in that bin.

    THE STATISTIC MATTERS HERE AND THE DEFAULT IS THE MEDIAN. DeepRank's predicted_dockq is
    not bounded: 99.9% of values sit under 1.35 but the tail reaches 8.8e8, and 174 poses
    exceed 10. A mean |dScore| is then set by a handful of poses and says nothing about the
    typical pair. The median changes no value and applies no transform, it just stops the
    tail from speaking for everyone. Both panels use the same statistic so they stay
    comparable; --stat mean reproduces the earlier numbers.
    """
    f = np.median if stat == "median" else np.mean
    idx = np.digitize(dq, EDGES) - 1
    out = np.full(len(EDGES) - 1, np.nan)
    for b in range(len(out)):
        m = idx == b
        if m.any():
            out[b] = f(ds[m])
    return out


def compute(frame, score_column, seed=20261203, stat="median"):
    rng = np.random.default_rng(seed)
    rows = {"Same seed": [], "Different seeds": []}
    interfaces = []
    for interface, q, s in grids(frame, score_column):
        same, diff = pairs(q, s, rng)
        rows["Same seed"].append(binned(*same, stat=stat))
        rows["Different seeds"].append(binned(*diff, stat=stat))
        interfaces.append(interface)
    out = {k: np.vstack(v) for k, v in rows.items()}
    return out, interfaces


def tidy(out, score_column):
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    recs = []
    for arm, m in out.items():
        n = np.isfinite(m).sum(axis=0)
        mean = np.nanmean(m, axis=0)
        se = np.nanstd(m, axis=0) / np.sqrt(np.maximum(n, 1))
        for b in range(len(centres)):
            recs.append((LABELS[score_column], arm, EDGES[b], EDGES[b + 1], centres[b],
                         mean[b], se[b], int(n[b])))
    return pd.DataFrame(recs, columns=["selector", "arm", "lo", "hi", "centre", "mean_abs_dscore",
                                       "se", "interfaces"])


def plot(df, corr, counts, names, stem, show_corr=True, stat="median"):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    # CONSTRAINED LAYOUT, NOT HAND-TUNED MARGINS. suptitle, supxlabel and an "outside" legend
    # are all measured and given room automatically, so a longer title or an extra panel cannot
    # silently land on top of something. assert_clean below is the backstop.
    ncol = len(names) + (1 if show_corr else 0)
    width = {1: 5.6, 2: 7.6, 3: 10.2}.get(ncol, 3.4 * ncol)
    fig, axes = plt.subplots(1, ncol, figsize=(width, 4.0), squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(h_pad=.08, w_pad=.10, hspace=.02)
    axes = axes[0]
    for ax, name in zip(axes[:len(names)], names):
        if ncol > 1:                      # redundant with the suptitle on one panel
            ax.set_title(name, loc="left", fontsize=9, pad=7)
        for arm, color in COLORS.items():
            d = df.query("selector == @name and arm == @arm").sort_values("centre")
            d = d[d.interfaces > 0]
            ax.fill_between(d.centre, d.mean_abs_dscore - 1.96 * d.se,
                            d.mean_abs_dscore + 1.96 * d.se, color=color, alpha=.20, lw=0)
            ax.plot(d.centre, d.mean_abs_dscore, color=color, lw=1.7, marker="o", ms=3)
        ax.set_xlabel("|ΔDockQ| between two poses")
        ax.set_ylabel("|Δscore| between them" if name == names[0] else "|Δscore|")
        ax.set_xlim(0, .62)
        ax.set_ylim(bottom=0)
        if ncol > 1:   # a panel's last x tick otherwise lands on the next panel's "0.0"
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)

    # DIRECTION, not magnitude: does the movement track quality at all?
    if show_corr:
        ax = axes[-1]
        ax.set_title("Does the movement track DockQ?", loc="left", fontsize=9, pad=7)
        bins = np.linspace(-1, 1, 41)
        # The two means sit ~0.13 apart, so the labels are pushed to opposite sides and staggered.
        sides = {"Same seed": ("right", -4, .80), "Different seeds": ("left", 4, .92)}
        for arm, color in COLORS.items():
            v = corr[arm].dropna().to_numpy()
            ax.hist(v, bins=bins, color=color, alpha=.45, lw=0)
            ax.axvline(v.mean(), color=color, lw=1.4, ls=(0, (3, 2)))
            ha, dx, y = sides[arm]
            ax.annotate(f"mean {v.mean():+.2f}", xy=(v.mean(), y),
                        xycoords=("data", "axes fraction"), xytext=(dx, 0),
                        textcoords="offset points", ha=ha, va="center", fontsize=7.4, color=color)
        ax.axvline(0, color="#9A9A9A", lw=.7, zorder=0)
        ax.set_xlabel("Spearman(ipTM, DockQ) per interface")
        ax.set_ylabel("Interfaces")
        ax.set_xlim(-1, 1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    handles = [Line2D([], [], lw=1.9, color=c, marker="o", ms=3.4, label=k)
               for k, c in COLORS.items()]
    # INSIDE the first panel's empty upper-left corner. An "outside" legend shares the top
    # band with the suptitle and the two collide as soon as the title is long.
    axes[0].legend(handles=handles, loc="upper left", frameon=False, fontsize=7.8,
                   handlelength=2.0, labelspacing=.35, borderaxespad=.2)
    # Centred, and NOT given a custom x: under constrained layout a left-shifted suptitle is
    # not measured against the y tick labels and lands on them.
    fig.suptitle(f"How far the score moves per unit of quality difference ({stat})",
                 weight="bold", fontsize=10.0)
    fig.supxlabel(
        f"SAbDab2, {counts:,} interfaces with 15 seeds x 15 poses"
        + (", the same cohort in every panel" if ncol > 1 else "")
        + ". Each interface contributes equally and the\nsame number of pairs to both arms. "
          "Bands are 95% intervals.",
        fontsize=7.1, linespacing=1.5)
    assert_clean(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("master", type=Path)
    ap.add_argument("--scores", default="iptm,iptm_blind",
                    help="comma-separated master columns, one panel each, one shared cohort")
    ap.add_argument("--stem", default="score_sensitivity_within_vs_across_seed")
    ap.add_argument("--no-correlation-panel", action="store_true")
    ap.add_argument("--stat", choices=["median", "mean"], default="median")
    a = ap.parse_args()
    scores = a.scores.split(",")
    frame = load(a.master, scores)
    frames, counts = [], set()
    for col in scores:
        out, interfaces = compute(frame, col, stat=a.stat)
        counts.add(len(interfaces))
        frames.append(tidy(out, col))
    assert len(counts) == 1, f"panels disagree on the cohort: {counts}"
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / f"{a.stem}.csv", index=False)
    corr = correlations(frame, scores[0], np.random.default_rng(20261204))
    corr.to_csv(HERE / f"{a.stem}_correlations.csv", index=False)
    plot(df, corr, counts.pop(), [LABELS[c] for c in scores], a.stem,
         show_corr=not a.no_correlation_panel, stat=a.stat)
    print(f"\n=== Spearman({LABELS[scores[0]]}, DockQ) per interface ===")
    for arm in ["Same seed", "Different seeds"]:
        v = corr[arm].dropna()
        print(f"  {arm:16s} mean {v.mean():+.4f}  median {v.median():+.4f}  "
              f"frac>0 {(v > 0).mean():.1%}")
    for name in (LABELS[c] for c in scores):
        d = df[df.selector.eq(name)].pivot_table(index="centre", columns="arm",
                                                 values="mean_abs_dscore")
        d["ratio same/diff"] = d["Same seed"] / d["Different seeds"]
        print(f"\n=== {name} ===")
        print(d.round(4).to_string())
