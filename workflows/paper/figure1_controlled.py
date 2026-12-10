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
from cohort import COHORT, read_paper_table  # noqa: E402
from layout_check import assert_clean  # noqa: E402
ORACLE, SELECTED, DEEPRANK = "Oracle", "ipTM-selected", "DeepRank-Ab-selected"
# Oracle dark purple, ipTM light blue, DeepRank orange. The orange is the owner's choice and is
# the one warm colour in the set; it reads as a different family rather than a worse version of
# the blue, which is right because the two selectors are on different cohorts and are never drawn
# on the same axis.
# ORACLE IS NEAR-BLACK, NOT PURPLE. Purple means "agreement" in Figure 2, and agreement is the
# paper's main character, so it cannot also mean "oracle" here. Black suits the oracle anyway: it
# is a ceiling, a reference line rather than a method being compared.
COLORS = {ORACLE: "#2B2B2B", SELECTED: "#6FA8DC", DEEPRANK: "#E08214"}
TITLES = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)", "Medium or better (DockQ ≥ 0.49)"]


def grids(path, with_deeprank=False):
    """(dockq, iptm) as (interface, seed, pose) arrays, plus the cohort counts."""
    cols = ["structure", COHORT, "interface", "seed", "pose", "dockq", "iptm"]
    if with_deeprank:
        cols.append("deeprank_dockq")
    d = read_paper_table(path, usecols=cols)
    if with_deeprank:
        # ONLY INTERFACES WITH ALL 225 DeepRank SCORES. 161 of the 1,088 are short by a median of
        # 13 poses, and those gaps cannot be filled by ranking a missing score last: of the 5,254
        # null rows, 4,982 are poses DeepRank DID score under a different antigen copy, and the
        # 272 it truly never scored have a MEDIAN DockQ of 0.845. Placing those last would make
        # the best pose of its interface unselectable for 9 interfaces. Until the join is fixed,
        # the comparison runs on the subset where nothing has to be assumed.
        full = d.groupby([COHORT, "interface"]).deeprank_dockq.transform(
            lambda x: x.notna().all())
        kept = d.loc[full].groupby([COHORT, "interface"]).ngroups
        print(f"DeepRank-complete interfaces: {kept:,} of "
              f"{d.groupby([COHORT,'interface']).ngroups:,}")
        d = d[full]
    d = d.sort_values([COHORT, "interface", "seed", "pose"])
    key = d[COHORT] + "/" + d.interface
    n_if, n_seed = key.nunique(), d.groupby([key, "seed"]).ngroups // key.nunique()
    n_pose = len(d) // (n_if * n_seed)
    shape = (n_if, n_seed, n_pose)
    assert len(d) == n_if * n_seed * n_pose, f"{len(d)} rows is not {shape}"
    # WHICH STRUCTURE EACH INTERFACE BELONGS TO. The draw is made per structure, not per
    # interface: one seed is one prediction of the whole complex, and its heavy-antigen and
    # light-antigen interfaces are read off that same model. Drawing them independently would
    # let one interface of a structure use seed 3 while the other used seed 11, which is not an
    # experiment anyone can run, and it would also average the two toward the mean and report a
    # band narrower than the data supports.
    first = d.groupby([key, "seed", "pose"]).ngroup()      # noqa: F841  (ordering guard)
    struct = d.structure.to_numpy().reshape(shape)[:, 0, 0]
    codes = pd.Categorical(struct).codes
    # ONE SELECTOR PER FIGURE. The two are not drawn together: they run on different cohorts --
    # ipTM on all 1,088 interfaces, DeepRank on the 927 where its join is complete -- so a shared
    # panel would put two curves with different oracles and different baselines on one axis and
    # invite a comparison the data does not support.
    scores = ({DEEPRANK: d.deeprank_dockq.to_numpy().reshape(shape)} if with_deeprank
              else {SELECTED: d.iptm.to_numpy().reshape(shape)})
    return d.dockq.to_numpy().reshape(shape), scores, codes, n_if, d.structure.nunique()


def draws(dq, scores, struct, n_draws, rng, axis="seeds"):
    """-> (oracle, selected) DockQ per (draw, N, interface), N running 1..15 along `axis`.

    THE TWO ARMS ARE ONE FUNCTION so they cannot drift apart through an edit to one of them. They
    are mirror images: the seeds arm takes one random pose from each of N seeds, so the trunk
    changes down the pool and the diffusion draw is a single sample per trunk; the poses arm takes
    N poses from ONE random seed, so the trunk is held fixed and only the diffusion noise changes.
    Both sweep a pool from 1 to 15 and both are nested, so the pool at N contains the pool at N-1.

    WHAT VARIES BETWEEN DRAWS IS NOT THE SAME THING IN THE TWO ARMS, and that is the point rather
    than an asymmetry to fix. The seeds arm redraws which pose represents each seed; the poses arm
    redraws WHICH SEED the pool comes from, which is the bootstrap over the 15 trunks. So the poses
    arm's band carries trunk-to-trunk variation, which is large, on top of pose-order variation.
    """
    n_if, n_seed, n_pose = dq.shape
    n = {"seeds": n_seed, "poses": n_pose}[axis]
    n_struct = int(struct.max()) + 1
    i = np.arange(n_if)[:, None]
    s = np.arange(n_seed)[None, :]
    ora = np.empty((n_draws, n, n_if))
    # EVERY SELECTOR SEES THE IDENTICAL POOL in every draw, which is what makes the curves
    # comparable: they differ only in which pose of that pool they reach for.
    sel = {k: np.empty((n_draws, n, n_if)) for k in scores}
    for d in range(n_draws):
        # EVERY RANDOM CHOICE IS MADE PER STRUCTURE AND THEN BROADCAST TO ITS INTERFACES, because
        # a seed is one prediction of the whole complex and both of its interfaces are read off
        # that model. `struct` indexes the per-structure draw into the interface rows.
        order = np.argsort(rng.random((n_struct, n)), axis=1)[struct]
        if axis == "seeds":
            # ONE pose per seed, then a random seed order; the pool at N is that order's first N.
            p = rng.integers(0, n_pose, size=(n_struct, n_seed))[struct]
            q = dq[i, s, p][i, order]
            t = {k: v[i, s, p][i, order] for k, v in scores.items()}
        else:
            # ONE seed per structure, then a random order of ITS 15 poses. The shuffle is what
            # makes this more than 15 outcomes per structure, and it is what stops a store whose
            # poses happen to be written in confidence order from biasing the curve.
            s0 = rng.integers(0, n_seed, size=(n_struct, 1))[struct]
            q = dq[i, s0, order]
            t = {k: v[i, s0, order] for k, v in scores.items()}
        # Running best, which is the pool's oracle and the pool's ipTM pick at every N at once.
        best_q = q[:, 0].copy()
        best_t = {k: v[:, 0].copy() for k, v in t.items()}
        best_t_q = {k: q[:, 0].copy() for k in t}
        ora[d, 0] = best_q
        for k in t:
            sel[k][d, 0] = best_t_q[k]
        for j in range(1, n):
            best_q = np.maximum(best_q, q[:, j])
            ora[d, j] = best_q
            for k, v in t.items():
                better = v[:, j] > best_t[k]
                best_t[k] = np.where(better, v[:, j], best_t[k])
                best_t_q[k] = np.where(better, q[:, j], best_t_q[k])
                sel[k][d, j] = best_t_q[k]
    return ora, sel


def summarise(ora, sel):
    """Long frame: one row per (metric, selector, seeds) with the mean and the 95% draw band."""
    rows = []
    for name, arr in [(ORACLE, ora)] + list(sel.items()):
        for metric, per_draw in (
                ("Mean DockQ", arr.mean(axis=2)),
                ("Acceptable or better (DockQ ≥ 0.23)", (arr >= 0.23).mean(axis=2)),
                ("Medium or better (DockQ ≥ 0.49)", (arr >= 0.49).mean(axis=2))):
            lo, hi = np.percentile(per_draw, [2.5, 97.5], axis=0)
            for k in range(arr.shape[1]):
                rows.append(dict(metric=metric, selector=name, pool=k + 1,
                                 mean=per_draw[:, k].mean(), lo=lo[k], hi=hi[k]))
    return pd.DataFrame(rows)


# What each arm sweeps, what it holds fixed, and therefore what its band is about.
AXES = {
    "seeds": dict(xlabel="Number of seeds (1 pose each)",
                  title="Seed scaling at one pose per seed",
                  what="fixes, per structure, one random pose for each seed and a random seed "
                       "order; the pool at N is that order's first N seeds",
                  edge="At 15 seeds the seed draw is exhausted but the pose draw is not, so the "
                       "band narrows to about a third of its width rather than closing"),
    "poses": dict(xlabel="Number of poses (1 seed)",
                  title="Pose scaling within one seed",
                  what="picks, per structure, one random seed and a random order of its 15 "
                       "poses; the pool at N is that order's first N poses",
                  edge="At 15 poses the pose draw is exhausted but the seed draw is not, so the "
                       "band stays wide: it carries the trunk-to-trunk spread across the 15 seeds"),
}


def plot(data, n_if, n_struct, n_draws, stem, axis):
    plt.rcParams.update({"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                         "pdf.fonttype": 42, "axes.linewidth": .6})
    # TALLER AND A DEEPER BOTTOM MARGIN than the other figures, because this caption wraps to
    # three lines at 132 chars and the first attempt put its top edge through the x-axis labels.
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.5))
    fig.subplots_adjust(left=.065, right=.985, top=.76, bottom=.325, wspace=.33)
    for col, (ax, metric) in enumerate(zip(axes, TITLES)):
        ax.set_title(metric, loc="left", fontsize=9, pad=8)
        for selector in [s for s in COLORS if s in set(data.selector)]:
            color = COLORS[selector]
            d = data.query("metric == @metric and selector == @selector").sort_values("pool")
            x, y, lo, hi = (d[c].to_numpy() for c in ["pool", "mean", "lo", "hi"])
            ax.fill_between(x, lo, hi, color=color, alpha=.17, lw=0, zorder=0)
            ax.plot(x, y, color=color, lw=1.7, zorder=2)
        ax.set(xlabel=AXES[axis]["xlabel"], xlim=(1, 15), xticks=[1, 5, 10, 15])
        if col:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    present = [s for s in COLORS if s in set(data.selector)]
    handles = [Line2D([], [], lw=1.9, color=COLORS[s], label=s) for s in present]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, 1.0), ncol=len(present),
               frameon=False, handlelength=2.2, columnspacing=1.4, fontsize=8)
    fig.text(.065, .945, AXES[axis]["title"], weight="bold", fontsize=11)
    # WRAPPED BY WIDTH, not by eye. At 7.1 pt the one-line version measured 1,444 px against a
    # 940 px canvas and assert_clean's off-canvas check caught it; textwrap keeps that fixed when
    # the cohort counts change the string's length.
    caption = textwrap.fill(
        f"SAbDab2, {n_if:,} interfaces across {n_struct} structures, every interface weighted "
        f"equally, and every random choice made once per structure so a complex's two interfaces "
        f"come from the same prediction. Each of {n_draws:,} draws {AXES[axis]['what']}. Lines "
        f"are the mean over draws "
        f"and bands span the middle 95% of them. {AXES[axis]['edge']}.", width=132)
    fig.text(.065, .022, caption, fontsize=7.1, va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=HERE.parents[1] / "paper_v2" / "controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--axis", choices=sorted(AXES), default="seeds")
    ap.add_argument("--selector", choices=["iptm", "deeprank"], default="iptm",
                    help="which selector to draw against the oracle; deeprank restricts the "
                         "cohort to the interfaces with a complete 15x15 of its scores")
    ap.add_argument("--stem", default="")
    a = ap.parse_args()
    stem = a.stem or f"figure1_controlled_{a.axis}_{a.selector}"

    dq, scores, struct, n_if, n_struct = grids(a.grid, a.selector == "deeprank")
    print(f"grid {dq.shape}  ->  {n_if:,} interfaces, {n_struct} structures")
    ora, sel = draws(dq, scores, struct, a.draws, np.random.default_rng(a.seed), a.axis)
    data = summarise(ora, sel)
    data.to_csv(HERE / f"{stem}.csv", index=False)
    plot(data, n_if, n_struct, a.draws, stem, a.axis)
    for metric in TITLES:
        d = data.query("metric == @metric").set_index(["selector", "pool"])["mean"]
        o1, o15 = d[(ORACLE, 1)], d[(ORACLE, 15)]
        line = f"{metric:<38} oracle {o1:.4f} -> {o15:.4f} ({o15-o1:+.4f})"
        for k in sel:
            k1, k15 = d[(k, 1)], d[(k, 15)]
            line += (f" | {k.replace('-selected',''):<10} {k1:.4f} -> {k15:.4f} "
                     f"({k15-k1:+.4f}, {100*(k15-k1)/(o15-o1):.0f}% of oracle)")
        print(line)
    print(f"-> {stem}.png")


if __name__ == "__main__":
    main()
