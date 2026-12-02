"""Figure 1 on the controlled grid: what seed scaling buys, with one pose per seed.

THE POINT. Each interface carries exactly 15 seeds and 15 poses, so sweeping the number of seeds
at ONE pose per seed isolates what a new trunk is worth, with the diffusion draw held to a single
sample. The oracle curve is the best pose available in the pool and the ipTM curve is the pose the
model would actually hand you, so the vertical distance between them is the selection loss.

ONE COHORT, WHICH IS WHY THIS EXISTS. The eight figures in the manuscript sit on seven different
cohorts -- 1,087, 892, 244, 713, 673 -- because each was built from whatever was scored that week.
This reads controlled_grid_15x15_free15.csv.gz and nothing else: 1,088 interfaces, 542 structures,
15 x 15 exactly, no interface over or under.

THE DRAW IS NESTED, not independent per point. One draw fixes a random pose for each seed and a
random order of that interface's 15 seeds; the pool at N is the first N of that order, so the N=3
pool contains the N=2 pool. That is what makes the curve a scaling curve rather than 15 unrelated
experiments -- the alternative, drawing afresh at every N, adds noise that has nothing to do with
the quantity being measured and would let the oracle curve fall as N grows.

THE BAND IS THE MIDDLE 95% OF THE 1,000 DRAWS, not a standard error of them. An SEM over draws is
sigma/sqrt(1000), a hairline that thins as more draws are run, so it would encode the compute spent
rather than anything about the data. The percentile band is invariant to the number of draws and
reads directly: 95% of the time, the seeds you happened to get landed inside it.

IT NARROWS BUT DOES NOT CLOSE AT N=15. The seed draw is exhausted there -- 15 of 15 is
deterministic -- but the pose draw is not: one of 15 poses is still chosen afresh per seed, so an
interface has 15^15 possible pools at the right-hand edge. Measured on mean DockQ, the band runs
0.0237 wide at N=1 and 0.0083 at N=15 for the oracle, 0.0237 to 0.0075 for ipTM: about a third of
its starting width, not zero.

N=15 HERE IS 15 OF THE 225 POSES, not the whole grid, and the gap is large for one curve and not
the other. Taking the best of all 225 gives a mean oracle DockQ of 0.7313 against this figure's
0.6467, while ipTM over all 225 gives 0.5451 against 0.5426 -- the extra 210 poses are worth
+0.085 to the oracle and +0.003 to the selector. That is the paper's subject rather than a caveat
about this figure, but the axis label has to say "1 pose each" or a reader will take the right-hand
point for the full-grid number.
"""
import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
# -I drops the script's own directory from sys.path, and every figure here is run with it because
# these scripts read downloaded and generated data. Put the directory back so sibling helpers
# import, rather than dropping -I.
sys.path.insert(0, str(HERE))
from layout_check import assert_clean  # noqa: E402
ORACLE, SELECTED = "Oracle", "ipTM-selected"
COLORS = {ORACLE: "#3F2A6E", SELECTED: "#6FA8DC"}      # dark purple, light blue
TITLES = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)", "Medium or better (DockQ ≥ 0.49)"]


def grids(path):
    """(dockq, iptm) as (interface, seed, pose) arrays, plus the cohort counts."""
    d = pd.read_csv(path, usecols=["structure", "split", "interface", "seed", "pose",
                                   "dockq", "iptm"])
    d = d.sort_values(["split", "interface", "seed", "pose"])
    key = d.split + "/" + d.interface
    n_if, n_seed = key.nunique(), d.groupby([key, "seed"]).ngroups // key.nunique()
    n_pose = len(d) // (n_if * n_seed)
    shape = (n_if, n_seed, n_pose)
    assert len(d) == n_if * n_seed * n_pose, f"{len(d)} rows is not {shape}"
    return (d.dockq.to_numpy().reshape(shape), d.iptm.to_numpy().reshape(shape),
            n_if, d.structure.nunique())


def draws(dq, ip, n_draws, rng):
    """-> (oracle, selected) DockQ per (draw, N, interface), N running 1..n_seed."""
    n_if, n_seed, n_pose = dq.shape
    i = np.arange(n_if)[:, None]
    s = np.arange(n_seed)[None, :]
    ora = np.empty((n_draws, n_seed, n_if))
    sel = np.empty((n_draws, n_seed, n_if))
    for d in range(n_draws):
        # ONE pose per seed, then a random seed order; the pool at N is that order's first N.
        p = rng.integers(0, n_pose, size=(n_if, n_seed))
        order = np.argsort(rng.random((n_if, n_seed)), axis=1)
        q = dq[i, s, p][i, order]
        t = ip[i, s, p][i, order]
        # Running best, which is the pool's oracle and the pool's ipTM pick at every N at once.
        best_q, best_t, best_t_q = q[:, 0].copy(), t[:, 0].copy(), q[:, 0].copy()
        ora[d, 0], sel[d, 0] = best_q, best_t_q
        for n in range(1, n_seed):
            best_q = np.maximum(best_q, q[:, n])
            better = t[:, n] > best_t
            best_t = np.where(better, t[:, n], best_t)
            best_t_q = np.where(better, q[:, n], best_t_q)
            ora[d, n], sel[d, n] = best_q, best_t_q
    return ora, sel


def summarise(ora, sel):
    """Long frame: one row per (metric, selector, seeds) with the mean and the 95% draw band."""
    rows = []
    for name, arr in ((ORACLE, ora), (SELECTED, sel)):
        for metric, per_draw in (
                ("Mean DockQ", arr.mean(axis=2)),
                ("Acceptable or better (DockQ ≥ 0.23)", (arr >= 0.23).mean(axis=2)),
                ("Medium or better (DockQ ≥ 0.49)", (arr >= 0.49).mean(axis=2))):
            lo, hi = np.percentile(per_draw, [2.5, 97.5], axis=0)
            for n in range(arr.shape[1]):
                rows.append(dict(metric=metric, selector=name, seeds=n + 1,
                                 mean=per_draw[:, n].mean(), lo=lo[n], hi=hi[n]))
    return pd.DataFrame(rows)


def plot(data, n_if, n_struct, n_draws, stem):
    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    # TALLER AND A DEEPER BOTTOM MARGIN than the other figures, because this caption wraps to
    # three lines at 132 chars and the first attempt put its top edge through the x-axis labels.
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.5))
    fig.subplots_adjust(left=.065, right=.985, top=.76, bottom=.325, wspace=.33)
    for col, (ax, metric) in enumerate(zip(axes, TITLES)):
        ax.set_title(metric, loc="left", fontsize=9, pad=8)
        for selector, color in COLORS.items():
            d = data.query("metric == @metric and selector == @selector").sort_values("seeds")
            x, y, lo, hi = (d[c].to_numpy() for c in ["seeds", "mean", "lo", "hi"])
            ax.fill_between(x, lo, hi, color=color, alpha=.17, lw=0, zorder=0)
            ax.plot(x, y, color=color, lw=1.7, zorder=2)
        ax.set(xlabel="Number of seeds (1 pose each)", xlim=(1, 15), xticks=[1, 5, 10, 15])
        if col:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    handles = [Line2D([], [], lw=1.9, color=COLORS[s], label=s) for s in (ORACLE, SELECTED)]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, 1.0), ncol=2,
               frameon=False, handlelength=2.2, columnspacing=1.4, fontsize=8)
    fig.text(.065, .945, "Seed scaling at one pose per seed", weight="bold", fontsize=11)
    # WRAPPED BY WIDTH, not by eye. At 7.1 pt the one-line version measured 1,444 px against a
    # 940 px canvas and assert_clean's off-canvas check caught it; textwrap keeps that fixed when
    # the cohort counts change the string's length.
    caption = textwrap.fill(
        f"SAbDab2, {n_if:,} interfaces across {n_struct} structures, every interface weighted "
        f"equally. Each of {n_draws:,} draws fixes one random pose per seed and a random seed "
        "order; the pool at N is that order's first N seeds. Lines are the mean over draws and "
        "bands span the middle 95% of them. At 15 seeds the seed draw is exhausted but the pose "
        "draw is not, so the band narrows to about a third of its width rather than closing.",
        width=132)
    fig.text(.065, .022, caption, fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=HERE / "controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--stem", default="figure1_controlled")
    a = ap.parse_args()

    dq, ip, n_if, n_struct = grids(a.grid)
    print(f"grid {dq.shape}  ->  {n_if:,} interfaces, {n_struct} structures")
    ora, sel = draws(dq, ip, a.draws, np.random.default_rng(a.seed))
    data = summarise(ora, sel)
    data.to_csv(HERE / f"{a.stem}.csv", index=False)
    plot(data, n_if, n_struct, a.draws, a.stem)
    for metric in TITLES:
        d = data.query("metric == @metric").set_index(["selector", "seeds"])["mean"]
        o1, o15 = d[(ORACLE, 1)], d[(ORACLE, 15)]
        s1, s15 = d[(SELECTED, 1)], d[(SELECTED, 15)]
        print(f"{metric:<38} oracle {o1:.4f} -> {o15:.4f} ({o15-o1:+.4f}) | "
              f"ipTM {s1:.4f} -> {s15:.4f} ({s15-s1:+.4f}) | gap at 15 {o15-s15:+.4f}")
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
