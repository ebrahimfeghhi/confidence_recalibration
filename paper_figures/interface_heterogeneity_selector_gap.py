"""Does the selector gap between trunk and diffusion diversity live in different interfaces?

THE QUESTION. trunk_vs_diffusion_selectability.py shows, aggregated over interfaces, that both
selectors convert far less of the diffusion headroom than of the trunk headroom: ipTM takes 61%
of what varying the seed creates against 8.7% of what varying the pose inside one seed creates,
DeepRank-Ab 46% against 20%. An aggregate ratio can hide a mixture. If the interfaces that
gain from diffusion are not the interfaces that gain from seeds, then averaging a well-selected
minority with a headroom-free majority would manufacture exactly this picture without any
selector being blind to anything.

WHAT THIS SCRIPT DOES. It reuses the two arms of trunk_vs_diffusion_selectability unchanged --
arm A sweeps 1..15 seeds at one pinned pose index (diffusion noise identical across seeds), arm B
sweeps 1..15 poses inside one seed (trunk identical across poses) -- but keeps every interface
separate instead of averaging. Each interface gets four numbers per selector at pool 15, each
against its own one-candidate baseline: trunk oracle gain, diffusion oracle gain, trunk selected
gain, diffusion selected gain.

THE CEILING CONTROL. An earlier pass found trunk gain and diffusion gain anticorrelated across
interfaces and read that as the two kinds of headroom living on different interfaces. Part of
that is mechanical: an interface whose one-candidate DockQ is already 0.9 has almost no room to
gain on either axis, so both gains are squeezed towards zero together and any measure of their
association is contaminated. Here the correlation is reported three ways -- raw, with the
one-candidate baseline DockQ partialled out, and separately inside each baseline quartile -- so
the part that survives the ceiling can be read off.

WHAT WOULD FALSIFY THE HETEROGENEITY HYPOTHESIS. Split interfaces into quartiles by their own
diffusion oracle gain. If heterogeneity explains the aggregate, the top quartile -- where
diffusion headroom is by construction large -- should show the selector capturing a healthy
fraction of it, and the aggregate should be dragged down by the bottom quartiles that have no
diffusion headroom to capture. If instead the capture fraction stays poor in every quartile,
including the top one, there is no well-selected subset to find: the failure is per interface and
heterogeneity is not the explanation.

CAPTURE FRACTIONS ARE RATIOS OF SUMS, not means of per-interface ratios. Dividing a near-zero
selected gain by a near-zero oracle gain interface by interface produces unbounded noise that the
mean then reports as signal; the pooled ratio is the quantity the aggregate figure actually shows.
The per-interface *_capture columns in the csv are those raw ratios, kept for filtering and
sorting single interfaces -- they run past -4 where the denominator is tiny, so AVERAGING THEM IS
THE MISTAKE THIS PARAGRAPH IS ABOUT. The pooled numbers live in the _quartiles, _win_loss and
_capture_by_baseline csvs.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import numpy as np
import pandas as pd
from scipy import stats

from layout_check import assert_clean
from trunk_vs_diffusion_selectability import (COLORS, DRAWS, MASTER_POSES, N, PINNED_IDS,
                                              SELECTORS, cohort_of, in_range_ticks, load,
                                              running_pick)

HERE = Path(__file__).resolve().parent
ARMS = [("trunk", "Trunk diversity"), ("diff", "Diffusion diversity")]
BIG = 0.10          # the "large gain" threshold the earlier 21-of-946 count used
HEADROOM = 0.05     # an interface needs this much diffusion oracle gain to be worth selecting in


# ----------------------------------------------------------------------------- per-interface arms

def arm_curve(dockq, score, order):
    """(oracle, selected) mean DockQ as [N] arrays, averaged over the permutation draws.

    Identical machinery to trunk_vs_diffusion_selectability.accumulate, minus the cohort average
    and the two thresholded metrics: entry k is the pool of k+1 candidates, so entry 0 is the
    one-candidate baseline (a uniformly drawn single candidate) and entry -1 the full pool of 15.
    """
    qq, ss = dockq[order], score[order]
    oracle, selected = np.maximum.accumulate(qq, axis=1), running_pick(qq, ss)
    assert (oracle >= selected - 1e-9).all()
    return oracle.mean(axis=0), selected.mean(axis=0)


def per_interface(pin, fre, cohort, seed=20261202):
    """One row per interface: baseline, oracle and selected DockQ at pool 15 on both arms.

    The draw seed and the one-shared-permutation-per-draw structure match the reference script, so
    the mean of these rows reproduces its cohort curves rather than merely resembling them.
    """
    rng = np.random.default_rng(seed)
    pin_g = {k: v for k, v in pin[pin.interface.isin(cohort)].groupby("interface")}
    fre_g = {k: v for k, v in fre[fre.interface.isin(cohort)].groupby("interface")}
    rows = []
    for interface in cohort:
        p, f = pin_g[interface], fre_g[interface]
        seeds = np.sort(p.seed.unique())[:N]
        rec = {"interface": interface, "pdb": interface.split("_")[0]}

        # ARM A: fix the pinned pose index, scale seeds. Repeats = the 5 pinned indices.
        order = np.argsort(rng.random((DRAWS, N)), axis=1)
        reps = []
        for pose in PINNED_IDS:
            row = p[p.pose.eq(pose)].set_index("seed").reindex(seeds)
            assert row.dockq.notna().all(), f"{interface} pinned pose {pose} short a seed"
            reps.append(arm_curve(row.dockq.to_numpy(), row.score.to_numpy(), order))
        rec.update(_summarise("trunk", reps))

        # ARM B: fix the seed, scale poses. Repeats = the 15 seeds.
        order = np.argsort(rng.random((DRAWS, N)), axis=1)
        reps = []
        for s in np.sort(f.seed.unique())[:N]:
            row = f[f.seed.eq(s)].set_index("pose").reindex(MASTER_POSES)
            assert row.dockq.notna().all(), f"{interface} seed {s} short a pose"
            reps.append(arm_curve(row.dockq.to_numpy(), row.score.to_numpy(), order))
        rec.update(_summarise("diff", reps))
        rows.append(rec)
    return pd.DataFrame(rows)


def _summarise(key, reps):
    """Mean over an arm's repeats of baseline / oracle / selected, plus the two gains."""
    oracle = np.array([o for o, _ in reps])
    selected = np.array([s for _, s in reps])
    base = oracle[:, 0].mean()
    return {f"{key}_baseline": base,
            f"{key}_oracle_abs": oracle[:, -1].mean(),
            f"{key}_selected_abs": selected[:, -1].mean(),
            f"{key}_oracle_gain": oracle[:, -1].mean() - base,
            f"{key}_selected_gain": selected[:, -1].mean() - base,
            f"{key}_n_repeats": len(reps)}


def widen(frames, cohort):
    """{selector: per-interface frame} -> one frame, selector-prefixed, for later joins."""
    out = None
    for key, _, _, _ in SELECTORS:
        d = frames[key].set_index(["interface", "pdb"])
        shared = [c for c in d.columns if c.endswith(("_baseline", "_n_repeats"))]
        ren = {c: c if c in shared else f"{key}_{c}" for c in d.columns}
        d = d.rename(columns=ren)
        out = d if out is None else out.join(d.drop(columns=shared), how="inner")
    out = out.reset_index()
    assert len(out) == len(cohort), f"{len(out)} rows for {len(cohort)} interfaces"
    # The two arms draw their one candidate from different pools (5 pinned indices x 15 seeds
    # vs 15 seeds x 15 poses), so each has its own baseline; the ceiling control needs one
    # number per interface and the mean of the two is the interface's typical candidate quality.
    out["baseline_dockq"] = out[["trunk_baseline", "diff_baseline"]].mean(axis=1)
    for key, _, _, _ in SELECTORS:
        for arm, _ in ARMS:
            o, s = out[f"{key}_{arm}_oracle_gain"], out[f"{key}_{arm}_selected_gain"]
            out[f"{key}_{arm}_capture"] = np.where(o > 1e-9, s / o.where(o > 1e-9, np.nan), np.nan)
    return out.sort_values("interface").reset_index(drop=True)


# ----------------------------------------------------------------------------------- the analyses

def pooled(d, key, arm):
    """Ratio-of-sums capture fraction, which is what the aggregate figure reports."""
    o = d[f"{key}_{arm}_oracle_gain"].sum()
    s = d[f"{key}_{arm}_selected_gain"].sum()
    return s / o if o > 1e-12 else np.nan


def residualise(y, x):
    """y with its OLS fit on x removed (an intercept-only model when x has no spread)."""
    A = np.column_stack([np.ones(len(x)), x])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


def _partial(x, y, c):
    """Partial Spearman and Pearson controlling for c, paying the control's degree of freedom.

    The partial SPEARMAN is Pearson on the residuals of the RANKS, which is algebraically the
    textbook (r_xy - r_xc r_yc) / sqrt((1 - r_xc^2)(1 - r_yc^2)). Re-ranking the residuals and
    taking a Spearman of those is a different estimator -- it reads about 0.02 lower here -- so
    it would not be the quantity the label claims. Controlling for one variable costs a degree
    of freedom, hence n - 3 rather than scipy's default n - 2.
    """
    out = []
    for a, b, ctrl in ((*(stats.rankdata(v) for v in (x, y, c)),), (x, y, c)):
        r = stats.pearsonr(residualise(a, ctrl), residualise(b, ctrl)).statistic
        df = len(x) - 3
        t = r * np.sqrt(df / max(1 - r * r, 1e-300))
        out += [r, 2 * stats.t.sf(abs(t), df)]
    return tuple(out)


def correlations(d, xcol, ycol, ctrl="baseline_dockq"):
    """Raw, ceiling-partialled and within-stratum Spearman/Pearson for two per-interface gains."""
    x, y, c = (d[xcol].to_numpy(), d[ycol].to_numpy(), d[ctrl].to_numpy())
    rows = [("all interfaces, raw", len(d), *_both(x, y)),
            ("all interfaces, baseline partialled out", len(d), *_partial(x, y, c))]
    q = pd.qcut(d[ctrl], 4, labels=False)
    for i in range(4):
        m = (q == i).to_numpy()
        lo, hi = d[ctrl][m].min(), d[ctrl][m].max()
        rows.append((f"baseline DockQ Q{i + 1} [{lo:.2f}, {hi:.2f}]", int(m.sum()),
                     *_both(x[m], y[m])))
    return pd.DataFrame(rows, columns=["subset", "n", "spearman_r", "spearman_p",
                                       "pearson_r", "pearson_p"])


def _both(x, y):
    sp, pe = stats.spearmanr(x, y), stats.pearsonr(x, y)
    return sp.statistic, sp.pvalue, pe.statistic, pe.pvalue


def quartile_table(d, by, label):
    """Per-quartile oracle gain, selected gain and pooled capture on BOTH arms, both selectors."""
    d = d.copy()
    d["q"] = pd.qcut(d[by], 4, labels=[f"Q{i}" for i in (1, 2, 3, 4)])
    rows = []
    for q, g in d.groupby("q", observed=True):
        for key, _, _, name in SELECTORS:
            for arm, arm_name in ARMS:
                rows.append({"split_by": label, "quartile": str(q), "n": len(g),
                             "selector": name, "arm": arm_name,
                             f"{by}_lo": g[by].min(), f"{by}_hi": g[by].max(),
                             "baseline_dockq": g.baseline_dockq.mean(),
                             "oracle_gain": g[f"{key}_{arm}_oracle_gain"].mean(),
                             "selected_gain": g[f"{key}_{arm}_selected_gain"].mean(),
                             "capture": pooled(g, key, arm)})
    return pd.DataFrame(rows)


def coexistence(d, key):
    """The earlier 'both gains large' count, redone here, with the independence expectation.

    The original pass counted interfaces that were large on trunk SELECTED gain and large on
    diffusion ORACLE gain, so that pairing is kept; the expectation is the product of the two
    marginals on this cohort, which is what independence predicts.
    """
    a = d[f"{key}_trunk_selected_gain"] >= BIG
    b = d[f"{key}_diff_oracle_gain"] >= BIG
    n = len(d)
    return {"selector": key, "n": n, "trunk_selected_large": int(a.sum()),
            "diff_oracle_large": int(b.sum()), "both_large": int((a & b).sum()),
            "expected_if_independent": a.mean() * b.mean() * n}


def concentration(d, key, arm):
    """Where an arm's selected gain comes from, and how much of it is given back.

    A selector that works on a few interfaces and nowhere else concentrates its winnings; one
    that is uniformly mediocre spreads them. The top-share is taken over the POSITIVE total, not
    the net total: on the diffusion axis the net is small because the losses nearly cancel the
    wins, and dividing by it would put shares above 1 and read as concentration that is not
    there. Selecting worse than a random candidate is what a negative entry means.
    """
    v = np.sort(d[f"{key}_{arm}_selected_gain"].to_numpy())[::-1]
    pos = v[v > 0].sum()
    out = {"selector": key, "arm": arm, "net_selected_gain": v.sum(),
           "sum_of_wins": pos, "sum_of_losses": v[v < 0].sum(),
           "frac_interfaces_positive": float((v > 1e-6).mean()),
           "frac_interfaces_negative": float((v < -1e-6).mean())}
    for frac in (0.10, 0.20):
        k = max(1, int(round(frac * len(v))))
        out[f"top_{int(frac * 100)}pct_share_of_wins"] = v[:k].sum() / pos if pos > 0 else np.nan
    return out


def capture_by_baseline(d):
    """Pooled capture on both arms inside each baseline-DockQ quartile, for both selectors.

    This is the 'concentrated or uniform' question for DeepRank asked along the one axis that
    could plausibly define an easy subset: how good the candidates already are.
    """
    q = pd.qcut(d.baseline_dockq, 4, labels=[f"Q{i}" for i in (1, 2, 3, 4)])
    rows = []
    for name, g in d.groupby(q, observed=True):
        rec = {"baseline_quartile": str(name), "n": len(g),
               "baseline_dockq": g.baseline_dockq.mean(),
               "trunk_oracle_gain": g.iptm_trunk_oracle_gain.mean(),
               "diff_oracle_gain": g.iptm_diff_oracle_gain.mean()}
        for key, _, _, _ in SELECTORS:
            for arm, _ in ARMS:
                rec[f"{key}_{arm}_capture"] = pooled(g, key, arm)
        rows.append(rec)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- the figures

def fig_quartiles(qt, path):
    """2 x 2 bars: rows are selectors, columns are arms, x is the diffusion-headroom quartile.

    Both columns use the SAME split -- quartiles of the interface's diffusion oracle gain -- so
    the trunk column answers "are these the interfaces the trunk axis also works on".
    """
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(8.6, 6.8), layout="constrained")
    fig.get_layout_engine().set(h_pad=.05, w_pad=.08, hspace=.0)
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.42, 5.9, 1.05])
    rows = body.subfigures(2, 1, hspace=.0)

    top = qt.oracle_gain.max() * 1.42
    quarts = [f"Q{i}" for i in (1, 2, 3, 4)]
    xs = np.arange(4)
    for rowfig, (key, _, letter, name) in zip(rows, SELECTORS):
        axes = rowfig.subplots(1, 2)
        last = name == SELECTORS[-1][3]
        for c, (ax, (arm, arm_name)) in enumerate(zip(axes, ARMS)):
            d = qt[qt.selector.eq(name) & qt.arm.eq(arm_name)].set_index("quartile").loc[quarts]
            color = COLORS[arm_name]
            ax.bar(xs - .19, d.oracle_gain, .36, color=color, alpha=.28, lw=.7,
                   edgecolor=color, zorder=2)
            ax.bar(xs + .19, d.selected_gain, .36, color=color, lw=0, zorder=3)
            for x, (_, row) in zip(xs, d.iterrows()):
                ax.text(x, max(row.oracle_gain, row.selected_gain) + top * .035,
                        f"{100 * row.capture:.0f}%", ha="center", va="bottom", fontsize=7.2,
                        color="#2A2A2A")
            ax.set_title(f"{arm_name} (vary {'the seed' if c == 0 else 'the pose'})",
                         loc="left", fontsize=8.8, pad=5)
            if c == 0:
                ax.set_ylabel("DockQ gain over one candidate", fontsize=8.2)
            if last:
                ax.set_xlabel("Interface quartile by its own diffusion oracle gain")
            ax.axhline(0, lw=.6, color="#9A9A9A", zorder=1)
            ax.set_xticks(xs)
            ax.set_xticklabels(quarts)
            # The auto locator hands back a label just below zero, which on a two-row stack
            # lands on the next row's topmost tick label, and labels past the view limit, which
            # assert_clean still sees. in_range_ticks is the reference script's fix for both.
            ax.set_yticks(in_range_ticks(top, nbins=4))
            ax.set_ylim(min(-.012, qt.selected_gain.min() * 1.4), top)
            ax.set_xlim(-.55, 3.55)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(width=.6, length=2.5, pad=3)
        rowfig.suptitle(f"{letter}    {name} as the selector", x=.006, ha="left", weight="bold",
                        fontsize=9.6)

    head.text(.006, .5, "Where the diffusion headroom is largest, is it taken?", ha="left",
              va="center", weight="bold", fontsize=11)
    handles = [Patch(facecolor="#BBBBBB", edgecolor="#8A8A8A", lw=.7, alpha=.5, label="oracle"),
               Patch(facecolor="#6A6A6A", lw=0, label="selected")]
    head.legend(handles=handles, loc="center right", bbox_to_anchor=(.997, .5), ncol=2,
                frameon=False, fontsize=8.2, handlelength=1.5, columnspacing=1.2)
    foot.text(.006, .9,
              "Quartiles are of each interface's own diffusion oracle gain at pool 15, the same "
              "split in all four panels, so the left column shows how the\n"
              "trunk axis behaves on those very interfaces. Percentages are the pooled capture "
              "fraction, summed selected gain over summed oracle gain.\n"
              "A heterogeneity explanation needs the right column's Q4 percentage to be large; "
              "a per-interface failure keeps it small everywhere.",
              ha="left", va="top", fontsize=7.05, linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def fig_ceiling(d, corr, path, key="iptm"):
    """Left: the two oracle gains against each other, shaded by baseline. Right: what survives.

    The headline states the direction found rather than the direction expected: on this cohort
    the two headrooms turn out POSITIVELY correlated, so a figure captioned "how much of the
    anticorrelation survives" would be describing something that is not in the data.
    """
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(9.2, 4.8), layout="constrained")
    fig.get_layout_engine().set(h_pad=.05, w_pad=.10)
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.40, 3.6, 1.05])
    ax1, ax2 = body.subplots(1, 2, width_ratios=[1.0, 1.25])

    shades = ["#2E1B50", "#4B2E83", "#7C6BB0", "#5FA8DC"]
    q = pd.qcut(d.baseline_dockq, 4, labels=False)
    for i, color in enumerate(shades):
        m = (q == i).to_numpy()
        ax1.plot(d[f"{key}_trunk_oracle_gain"][m], d[f"{key}_diff_oracle_gain"][m], "o", ms=3.4,
                 color=color, alpha=.85, mew=0, zorder=3)
    lim = max(d[f"{key}_trunk_oracle_gain"].max(), d[f"{key}_diff_oracle_gain"].max()) * 1.06
    ax1.plot([0, lim], [0, lim], lw=.7, color="#9A9A9A", ls=(0, (1.6, 1.8)), zorder=1)
    ax1.set_xlabel("Trunk oracle gain")
    ax1.set_ylabel("Diffusion oracle gain")
    ax1.set_title("One point per interface", loc="left", fontsize=9, pad=5)
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_aspect("equal", adjustable="box")

    c = corr[corr.selector.eq(key)]
    labels = ["raw", "baseline\npartialled", "Q1", "Q2", "Q3", "Q4"]
    vals = c.spearman_r.to_numpy()
    ys = np.arange(len(labels))[::-1]
    colors = ["#4B2E83", "#4B2E83"] + ["#5FA8DC"] * 4
    ax2.barh(ys, vals, .62, color=colors, lw=0, zorder=3)
    ax2.axvline(0, lw=.6, color="#6A6A6A", zorder=2)
    for y, v, n in zip(ys, vals, c.n.to_numpy()):
        off = 4 if v >= 0 else -4
        ax2.annotate(f"{v:+.2f}  (n={n})", xy=(v, y), xytext=(off, 0),
                     textcoords="offset points", ha="left" if v >= 0 else "right",
                     va="center", fontsize=7.2, color="#2A2A2A")
    ax2.set_yticks(ys)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlabel("Spearman r, trunk oracle gain vs diffusion oracle gain")
    ax2.set_title("Raw, ceiling removed, and inside each baseline stratum", loc="left",
                  fontsize=9, pad=5)
    ax2.set_xlim(min(vals.min(), 0) - .06, max(vals.max(), 0) + .30)
    ax2.set_ylim(-.7, len(labels) - .3)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)

    # Read the verdict off the numbers rather than typing it in, so a rerun on a grown cohort
    # cannot leave the caption asserting a sign the bars no longer show.
    neg = int((vals < 0).sum())
    verdict = ("nothing negative survives here, and the positive association holds inside every "
               "baseline stratum" if neg == 0 else
               f"{neg} of these {len(vals)} readings are still negative")
    head.text(.006, .5, "Both kinds of headroom sit on the same interfaces", ha="left",
              va="center", weight="bold", fontsize=10.8)
    handles = [Line2D([], [], ls="", marker="o", ms=3.6, mew=0, color=c,
                      label=f"baseline Q{i + 1}") for i, c in enumerate(shades)]
    head.legend(handles=handles, loc="center right", bbox_to_anchor=(.997, .5), ncol=4,
                frameon=False, fontsize=7.4, handletextpad=.25, columnspacing=1.0)
    foot.text(.006, .88,
              "Oracle gain is a property of the pool, not of the selector, so the left panel is "
              "identical for either selector; ipTM's pools are shown. An interface\n"
              "already near DockQ 1.0 cannot gain on either axis, which pushes both gains "
              "towards zero together, so the right panel partials the one-candidate\n"
              "baseline out of both ranks and recomputes the correlation inside each baseline "
              "quartile. An earlier pass on a larger, differently built cohort\n"
              f"of 946 interfaces reported r = -0.265; {verdict}.",
              ha="left", va="top", fontsize=7.05, linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------------------------------- main

def main(a):
    # PROVENANCE, because the pinned tables are still being appended to by a live fold job: the
    # cohort is whatever had all 15 seeds x 5 pinned indices when this ran, and it grows. A
    # rerun days later on a larger cohort is a different measurement, so stamp the inputs.
    print("INPUTS")
    for p in (a.pinned_dockq, a.pinned_iptm, a.master, a.pinned_deeprank, a.roles):
        st = Path(p).stat()
        print(f"  {str(p):70s} {st.st_size:>12,} B  "
              f"{pd.Timestamp(st.st_mtime, unit='s', tz='UTC').tz_convert('America/Los_Angeles'):%Y-%m-%d %H:%M:%S}")

    frames_raw = load(a.pinned_dockq, a.pinned_iptm, a.master, a.pinned_deeprank, a.roles)
    cohorts = {k: set(cohort_of(*v)) for k, v in frames_raw.items()}
    for key, _, _, name in SELECTORS:
        print(f"  {name:12s} own cohort: {len(cohorts[key])} interfaces")
    cohort = sorted(set.intersection(*cohorts.values()))
    print(f"COHORT: {len(cohort)} interfaces, {len({i.split('_')[0] for i in cohort})} structures")

    per = {k: per_interface(*v, cohort) for k, v in frames_raw.items()}
    d = widen(per, cohort)
    d.to_csv(HERE / f"{a.stem}.csv", index=False)

    # Oracle gain cannot depend on the selector; if these drift, the two selectors are no longer
    # reading the same candidates and nothing below compares like with like. ASSERTED, not just
    # printed: the pinned tables are appended to while this analysis runs, and the first-15-seed
    # lists are taken per selector, so one selector gaining a seed first would silently split
    # the pools. baseline_dockq and the quartile split are likewise taken from ipTM alone.
    for arm, _ in ARMS:
        gap = (d[f"iptm_{arm}_oracle_gain"] - d[f"deeprank_{arm}_oracle_gain"]).abs().max()
        print(f"  max per-interface |oracle gain difference between selectors|, {arm}: {gap:.2e}")
        assert gap < 1e-9, (f"the two selectors' {arm} pools have drifted apart (max {gap:.2e}); "
                            "they are no longer the same candidates")

    print("\n(1) COHORT MEANS of the per-interface gains (these must match the reference figure)")
    for key, _, _, name in SELECTORS:
        for arm, arm_name in ARMS:
            o = d[f"{key}_{arm}_oracle_gain"].mean()
            s = d[f"{key}_{arm}_selected_gain"].mean()
            print(f"  {name:12s} {arm_name:20s} oracle {o:+.4f}  selected {s:+.4f}  "
                  f"capture {100 * pooled(d, key, arm):5.1f}%")

    print("\n(2) ARE THE TWO KINDS OF HEADROOM ON DIFFERENT INTERFACES?")
    # Three pairings. The first is the headroom question itself; the second is the exact pairing
    # the earlier pass reported a negative correlation for, kept so the two are comparable; the
    # third asks whether what each selector actually WINS is split across interfaces.
    pairs = [("trunk oracle vs diffusion oracle", "trunk_oracle_gain", "diff_oracle_gain"),
             ("trunk selected vs diffusion oracle", "trunk_selected_gain", "diff_oracle_gain"),
             ("trunk selected vs diffusion selected", "trunk_selected_gain",
              "diff_selected_gain")]
    corr = pd.concat([correlations(d, f"{k}_{x}", f"{k}_{y}").assign(selector=k, pair=lbl)
                      for k, _, _, _ in SELECTORS for lbl, x, y in pairs], ignore_index=True)
    corr = corr[["selector", "pair", "subset", "n", "spearman_r", "spearman_p", "pearson_r",
                 "pearson_p"]]
    corr.to_csv(HERE / f"{a.stem}_correlations.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 50):
        for lbl, _, _ in pairs:
            print(f"\n  {lbl}")
            print(corr[corr.pair.eq(lbl)].drop(columns=["pair"]).round(4).to_string(index=False))
    print("\n  the earlier 'both gains large' count, redone on this cohort "
          f"(threshold {BIG})")
    print(pd.DataFrame([coexistence(d, k) for k, _, _, _ in SELECTORS]).round(2).to_string(
        index=False))

    print("\n(3) THE DECISIVE TEST: quartiles by the interface's own diffusion oracle gain")
    # ONE split, not one per selector: the oracle gains are identical between the selectors
    # (asserted above), so splitting twice would write two identical halves into the csv and
    # invite a reader to take them for two independent splits.
    qt = quartile_table(d, "iptm_diff_oracle_gain", "diffusion oracle gain")
    qt.to_csv(HERE / f"{a.stem}_quartiles.csv", index=False)
    for key, _, _, name in SELECTORS:
        sub = qt[qt.selector.eq(name)]
        print(f"\n  {name}")
        print(sub[["quartile", "n", "arm", "baseline_dockq", "oracle_gain", "selected_gain",
                   "capture"]].round(4).to_string(index=False))
    # THE MATCHED READING. In the top quartile the two arms happen to offer the same oracle
    # headroom on the SAME interfaces, which is the cleanest possible version of the comparison:
    # no interpolation, no reweighting, nothing left for heterogeneity to explain.
    print("\n  top quartile, same interfaces, near-identical headroom on the two arms")
    for key, _, _, name in SELECTORS:
        e = qt[qt.selector.eq(name) & qt.quartile.eq("Q4")].set_index("arm")
        t, b = e.loc["Trunk diversity"], e.loc["Diffusion diversity"]
        print(f"    {name:12s} oracle trunk {t.oracle_gain:.4f} vs diffusion {b.oracle_gain:.4f}"
              f" | selected {t.selected_gain:.4f} vs {b.selected_gain:.4f}"
              f" | capture {100 * t.capture:.1f}% vs {100 * b.capture:.1f}%")

    print("\n(4) DEEPRANK: where does its selected gain come from?")
    conc = pd.DataFrame([concentration(d, k, arm) for k, _, _, _ in SELECTORS
                         for arm, _ in ARMS])
    conc.to_csv(HERE / f"{a.stem}_win_loss.csv", index=False)
    print(conc.round(4).to_string(index=False))
    cbb = capture_by_baseline(d)
    cbb.to_csv(HERE / f"{a.stem}_capture_by_baseline.csv", index=False)
    print("\n  pooled capture inside each baseline-DockQ quartile")
    print(cbb.round(4).to_string(index=False))
    big = d[d.iptm_diff_oracle_gain >= HEADROOM]
    print(f"\n  interfaces with diffusion oracle gain >= {HEADROOM}: {len(big)} of {len(d)}")
    for key, _, _, name in SELECTORS:
        ok = big[big[f"{key}_diff_capture"] >= .5]
        rest = big[big[f"{key}_diff_capture"] < .5]
        # Trunk capture here is POOLED, not a mean of the per-interface ratios: a per-interface
        # ratio with a near-zero denominator runs to -1.9, and averaging those is the mistake
        # this script exists to avoid.
        print(f"  {name:12s} capture >= 50% on {len(ok)} of {len(big)}; "
              f"their mean baseline {ok.baseline_dockq.mean():.3f} vs {rest.baseline_dockq.mean():.3f}"
              f", mean diffusion oracle gain {ok[f'{key}_diff_oracle_gain'].mean():.3f} vs "
              f"{rest[f'{key}_diff_oracle_gain'].mean():.3f}, pooled trunk capture "
              f"{pooled(ok, key, 'trunk'):.3f} vs {pooled(rest, key, 'trunk'):.3f}")
    agree = (d.iptm_diff_selected_gain > 1e-6) & (d.deeprank_diff_selected_gain > 1e-6)
    print(f"  both selectors positive on the diffusion axis: {int(agree.sum())} interfaces; "
          f"ipTM only {int(((d.iptm_diff_selected_gain > 1e-6) & ~agree).sum())}, DeepRank only "
          f"{int(((d.deeprank_diff_selected_gain > 1e-6) & ~agree).sum())}")

    fig_quartiles(qt, HERE / f"{a.stem}_quartiles")
    fig_ceiling(d, corr[corr.pair.eq(pairs[0][0])], HERE / f"{a.stem}_ceiling")
    print(f"\nwrote {a.stem}{{.csv,_correlations,_quartiles,_capture_by_baseline,_win_loss}} and two figures")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pinned-dockq", type=Path, required=True)
    ap.add_argument("--pinned-iptm", type=Path, required=True)
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--pinned-deeprank", type=Path, required=True,
                    help="collect_deeprank_scores.py output covering samples 200-204")
    ap.add_argument("--roles", type=Path,
                    default=Path("../extra_training/training/fold/chain_roles_all.csv"))
    ap.add_argument("--stem", default="interface_heterogeneity_selector_gap")
    main(ap.parse_args())
