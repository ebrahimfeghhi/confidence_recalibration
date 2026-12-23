#!/usr/bin/env python
"""Is the within-trunk failure a RESOLUTION failure? Two read-outs that are not summaries.

THE QUESTION. Four selectors now rank poses inside one trunk at Spearman +0.07 to +0.10 while
ranking across trunks at +0.20 to +0.26: ipTM, DeepRank-Ab, ridge on AFilter physics and
gradient boosting on the same physics. They are an attention head, a graph network and Rosetta,
so a shared blind spot is not a coincidence they can all have had independently -- but they do
share one thing. Every one of them reports the interface as a SUMMARY: a scalar, a pooled graph
embedding, a table of per-interface energies. What varies inside a trunk is fine placement under
a fixed binding mode, and a summary may simply not resolve it. This script asks whether a read-
out that keeps spatial detail does better, using the coordinates pose_geometry_readouts.py
extracted.

PROBE 1, ENSEMBLE CENTRALITY -- scorer-free, parameter-free, untrained. Superpose on the antibody
chains, measure each pose's antigen CA placement against the other 14 poses of its comparison
set, and use MINUS the mean distance as the score, so a positive Spearman means "the pose the
rest of the ensemble agrees with is the better pose" and a negative one means the opposite.
Within a trunk the comparison set is that trunk's other 14 poses; across trunks it is one pose
drawn from each of 15 trunks. Both arms are read off the one 225 x 225 matrix, in one frame.
A sign is as informative as a magnitude here, so both are reported.

PROBE 2, A PER-RESIDUE CONTACT VECTOR -- 48 numbers, listed in pose_geometry_readouts.FEATURES:
order statistics of the per-residue minimum heavy-atom distance to the partner chain, counts of
residues inside a ladder of thresholds, a histogram of every cross-chain heavy-atom pair distance
under 10 A, and each residue's deviation from its own trunk's ensemble mean. Fitted with the same
two learners the physics got -- ridge for readable capacity, boosting so a negative cannot be
blamed on linearity -- in the same two arms (RAW features -> absolute DockQ, WITHIN-interface
standardized features -> interface-centred DockQ).

THE CONTROL THAT MAKES IT A RESOLUTION TEST. SUMMARY-4 is the same geometry averaged into four
interface-level numbers (mean per-residue distance each side, log contact-pair count, mean
absolute ensemble deviation) and fitted exactly the same way. The 48-vector and the 4-vector come
from one pass over one set of coordinates by one pipeline, so a gap between them cannot be a
difference in information source, pose set, cohort or fitting procedure. It can only be
resolution. If both land at the same within-trunk rho, resolution is not what is missing.

CROSS-VALIDATION AND THE LEAKAGE GUARD. GROUP K-FOLD ON `structure`, never row-wise: the 225 poses
of one complex are near-copies and a row split reports memorisation as skill. --shuffle-control
permutes DockQ inside each interface, which destroys every within-interface ordering while leaving
the between-interface structure and the whole feature pipeline intact; both arms of every model
must then read ~0.

WHAT WOULD FALSIFY THE RESOLUTION HYPOTHESIS. Centrality and the 48-vector landing at the same
within-trunk rho as the four summarising scorers (~0.08), or the 48-vector failing to beat its own
SUMMARY-4 control. What would confirm it: |rho| > 0.2 within a trunk from a read-out that keeps
spatial detail, stable across the two disjoint halves of the cohort, with the shuffle control at
zero -- which would mean the ordering is in the coordinates and every scorer built so far throws
it away.

READ THE SIGNS, NOT JUST THE SIZES. Every number here is a mean over interfaces of a Spearman
computed INSIDE one interface, equal weight per interface, with the standard error over
interfaces. The two disjoint halves (split by STRUCTURE, fixed at extraction) are reported beside
the headline so a reader can see whether the number is a cohort or a finding.
"""
import argparse
import os
from pathlib import Path

# THREADS CAPPED BEFORE NUMPY AND SKLEARN LOAD. Unset, RidgeCV and the boosting fits take every
# core on the box -- measured at 248 of 288 on the first run -- and this box is simultaneously
# running a GPU generation job and two hourly scoring loops. The ceiling is enforced here, not
# documented in a comment somewhere, because an env var the caller forgets is a 248-core job.
MAX_THREADS = "8"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = MAX_THREADS

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from layout_check import assert_clean
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

from pose_geometry_readouts import FEATURES, FEATURE_BLOCKS, N, POSE_IDS, SUMMARY_FEATURES

HERE = Path(__file__).resolve().parent
COLORS = {"Same seed": "#5FA8DC", "Different seeds": "#4B2E83"}
N_SPLITS = 5
ALPHAS = np.logspace(-2, 5, 22)
CALLOUT = 0.15
DRAWS = N                      # across-seed draws per interface, as in the earlier probes


# ------------------------------------------------------------------ spearman bookkeeping

def _spearman_rows(a, b):
    """Spearman per row of two [k, N] matrices; nan where a row of either side is constant."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / den, np.nan)


def _nanmean(v):
    """nanmean that returns nan for an all-nan input instead of warning about it."""
    v = np.asarray(v, float)
    m = np.isfinite(v)
    return float(v[m].mean()) if m.any() else np.nan


def picks(rng):
    """[DRAWS, 15] pose index per seed: one pose drawn from each trunk, DRAWS times."""
    return rng.integers(N, size=(DRAWS, N))


def rho_within_across(q, s, pick):
    """(within-trunk, across-trunk) Spearman for one interface's [seed, pose] grids."""
    within = _nanmean(_spearman_rows(q, s))
    rows = np.arange(N)[None, :]
    across = _nanmean(_spearman_rows(q[rows, pick], s[rows, pick]))
    return within, across


# ------------------------------------------------------------- probe 1: ensemble centrality

def centrality_scores(d, pick):
    """(within[seed, pose], across[draw, seed]) MINUS mean distance to the comparison set.

    Within: inside each trunk's own 15x15 block, mean distance to the other 14. Across: for one
    pose per trunk, the 15x15 submatrix of the same full-ensemble matrix, mean distance to the
    other 14 trunks' chosen poses. Negated so that larger = more central = "the ensemble agrees",
    which puts the sign on the same footing as a scorer where larger = better.
    """
    off = ~np.eye(N, dtype=bool)
    within = np.array([d[s * N:(s + 1) * N, s * N:(s + 1) * N][off].reshape(N, N - 1).mean(1)
                       for s in range(N)])
    across = np.empty((len(pick), N))
    for k, p in enumerate(pick):
        idx = np.arange(N) * N + p
        sub = d[np.ix_(idx, idx)]
        across[k] = sub[off].reshape(N, N - 1).mean(1)
    return -within, -across


def centrality_correlations(frame, dmats, dmats_own, seed=20261130):
    """Per-interface within/across Spearman for both antibody frames, plus pose-spread stats."""
    rng = np.random.default_rng(seed)
    rows, spread, ranks = [], [], []
    for interface, g in frame.groupby("interface", sort=True):
        q = g.dockq.to_numpy(float).reshape(N, N)
        pick = picks(rng)
        for label, mats in (("Ensemble centrality (Fv frame)", dmats),
                            ("Ensemble centrality (own Ab chain)", dmats_own)):
            cw, ca = centrality_scores(mats[interface], pick)
            w = _nanmean(_spearman_rows(q, cw))
            r = np.arange(N)[None, :]
            a = _nanmean(_spearman_rows(q[r, pick], ca))
            rows.append((interface, label, w, a))
        d = dmats[interface]
        off = ~np.eye(N, dtype=bool)
        wd = np.concatenate([d[s * N:(s + 1) * N, s * N:(s + 1) * N][off] for s in range(N)])
        ad = np.concatenate([d[np.ix_(np.arange(N) * N + p, np.arange(N) * N + p)][off]
                             for p in pick])
        spread.append((interface, float(np.median(wd)), float(np.median(ad))))
        # The shape of the effect, not just its correlation: DockQ relative to the trunk mean,
        # ordered by how central the pose is. Rank 1 is the most central pose of its trunk.
        cw, ca = centrality_scores(d, pick)
        order = np.argsort(-cw, axis=1)
        dev = q - q.mean(axis=1, keepdims=True)
        ranks.append(("Same seed", interface,
                      np.take_along_axis(dev, order, axis=1).mean(axis=0)))
        qa = q[np.arange(N)[None, :], pick]
        da = qa - qa.mean(axis=1, keepdims=True)
        oa = np.argsort(-ca, axis=1)
        ranks.append(("Different seeds", interface,
                      np.take_along_axis(da, oa, axis=1).mean(axis=0)))
    corr = pd.DataFrame(rows, columns=["interface", "selector", "within_seed", "across_seed"])
    spread = pd.DataFrame(spread, columns=["interface", "within_seed_median_rmsd",
                                           "across_seed_median_rmsd"])
    byrank = pd.DataFrame([(arm, i, k + 1, v) for arm, i, vec in ranks
                           for k, v in enumerate(vec)],
                          columns=["arm", "interface", "centrality_rank", "dockq_minus_mean"])
    return corr, spread, byrank


# ---------------------------------------------------- probe 2: the per-residue contact vector

def design(frame, features, arm):
    """(X, y) for one model arm; mirrors afilter_within_trunk_resolution.design.

    arm "raw"    : features as extracted -> absolute DockQ, which is what a deployable selector
                   would be: one model, every complex, no per-target calibration.
    arm "within" : features standardized inside each interface -> DockQ centred on its
                   interface's mean, so the fit can only use within-structure contrast. The
                   held-out interface's own FEATURES set its mean and spread, which carry no
                   labels, and within/across Spearman are both computed inside one interface and
                   so are invariant to a per-interface offset in the target.
    """
    x = frame[features].to_numpy(float)
    y = frame.dockq.to_numpy(float)
    if arm == "within":
        g = frame.groupby("interface")[features]
        sd = g.transform("std").to_numpy(float)
        x = np.where(sd > 0, (x - g.transform("mean").to_numpy(float)) / np.where(sd > 0, sd, 1),
                     0.0)
        y = y - frame.groupby("interface").dockq.transform("mean").to_numpy(float)
    return x, y


def oof_predictions(frame, features, kind, arm):
    """Out-of-fold DockQ predictions, CROSS-VALIDATED BY STRUCTURE.

    GroupKFold on `structure` holds out every interface, trunk and pose of a complex together.
    Boosting runs with early stopping OFF because its internal validation split is drawn by row
    and would stop on a leaked within-complex signal.
    """
    x, y = design(frame, features, arm)
    out, notes = np.full(len(frame), np.nan), []
    for tr, te in GroupKFold(n_splits=N_SPLITS).split(x, y, groups=frame.structure):
        if kind == "ridge":
            mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0)
            sd = np.where(sd > 0, sd, 1)
            model = RidgeCV(alphas=ALPHAS).fit((x[tr] - mu) / sd, y[tr])
            out[te] = model.predict((x[te] - mu) / sd)
            notes.append(f"{model.alpha_:g}")
        else:
            model = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=200,
                l2_regularization=1.0, early_stopping=False,
                random_state=0).fit(x[tr], y[tr])
            out[te] = model.predict(x[te])
            notes.append(f"{model.n_iter_}it")
    assert np.isfinite(out).all(), "a row was never held out"
    print(f"  {kind}[{arm}] {len(features)}f: folds {', '.join(notes)} | pooled out-of-fold "
          f"Spearman(pred, target) = {spearmanr(out, y).statistic:+.4f}")
    return out


def column_correlations(frame, columns, seed=20261201):
    """Per-interface within/across Spearman for each named score column."""
    rng = np.random.default_rng(seed)
    rows = []
    for interface, g in frame.groupby("interface", sort=True):
        q = g.dockq.to_numpy(float).reshape(N, N)
        pick = picks(rng)
        for c in columns:
            s = g[c].to_numpy(float).reshape(N, N)
            if not np.isfinite(s).all():
                continue
            w, a = rho_within_across(q, s, pick)
            rows.append((interface, c, w, a))
    return pd.DataFrame(rows, columns=["interface", "selector", "within_seed", "across_seed"])


def summarise(corr, labels=None):
    """Mean within/across Spearman per selector, equal weight per interface, with SEs."""
    t = corr.groupby("selector").agg(
        within_seed=("within_seed", "mean"), across_seed=("across_seed", "mean"),
        within_sd=("within_seed", "std"), across_sd=("across_seed", "std"),
        interfaces=("within_seed", "size")).reset_index()
    t["within_se"] = t.within_sd / np.sqrt(t.interfaces)
    t["across_se"] = t.across_sd / np.sqrt(t.interfaces)
    t["ratio"] = t.across_seed / t.within_seed.replace(0, np.nan)
    if labels is not None:
        t["order"] = t.selector.map({k: i for i, k in enumerate(labels)})
        t = t.sort_values("order").drop(columns="order")
    return t.drop(columns=["within_sd", "across_sd"]).reset_index(drop=True)


# ------------------------------------------------------------------------------- figure

def clip_ticks(ax, which="both"):
    """Drop locator ticks outside the view limits; their label artists collide with the title."""
    for name in ("x", "y"):
        if which not in ("both", name):
            continue
        axis = ax.xaxis if name == "x" else ax.yaxis
        lo, hi = sorted(ax.get_xlim() if name == "x" else ax.get_ylim())
        axis.set_ticks([v for v in axis.get_majorticklocs() if lo - 1e-12 <= v <= hi + 1e-12])


def plot(summary, feats, byrank, n_interfaces, n_structures, stem):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(13.2, 5.5), layout="constrained")
    fig.get_layout_engine().set(h_pad=.06, w_pad=.14)
    # THE FOOTNOTE BLOCK GETS ITS OWN HEIGHT. assert_clean catches text that overlaps text, not
    # text that falls off the canvas; at 0.82 the fifth caption line was clipped by the figure
    # edge and nothing complained.
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.52, 5.4, 1.08])
    ax1, ax2, ax3 = body.subplots(1, 3, width_ratios=[1.42, 1.05, 1.0])

    # A: every selector, within beside across.
    yy = np.arange(len(summary))
    h = .36
    for off, (col, se, arm) in zip((h / 2, -h / 2),
                                   [("within_seed", "within_se", "Same seed"),
                                    ("across_seed", "across_se", "Different seeds")]):
        ax1.barh(yy + off, summary[col], height=h, color=COLORS[arm], lw=0)
        ax1.errorbar(summary[col], yy + off, xerr=1.96 * summary[se], fmt="none",
                     ecolor="#2A2A2A", elinewidth=.7, capsize=1.3)
    ax1.axvline(0, color="#9A9A9A", lw=.7)
    ax1.set_yticks(yy)
    ax1.set_yticklabels(summary.label, fontsize=7.2)
    ax1.invert_yaxis()
    ax1.set_title("A   Does the read-out track DockQ?", loc="left", fontsize=9, pad=7,
                  weight="bold")
    ax1.set_xlabel("Mean Spearman with DockQ per interface")
    hi = (summary[["within_seed", "across_seed"]].to_numpy()
          + 1.96 * summary[["within_se", "across_se"]].to_numpy()).max()
    lo = (summary[["within_seed", "across_seed"]].to_numpy()
          - 1.96 * summary[["within_se", "across_se"]].to_numpy()).min()
    ax1.set_xlim(min(-.03, lo * 1.25), hi * 1.26)
    # The label is placed past the END of its own 95% whisker, not at the bar tip: at this bar
    # width the whisker is longer than the gap and the two would sit on top of each other.
    vals = summary[["within_seed", "across_seed"]].to_numpy()
    errs = 1.96 * summary[["within_se", "across_se"]].to_numpy()
    for y, (w, a), (ew, ea) in zip(yy, vals, errs):
        for off, v, e in zip((h / 2, -h / 2), (w, a), (ew, ea)):
            tip = v + (e if v >= 0 else -e)
            ax1.annotate(f"{v:+.3f}", xy=(tip, y + off), xytext=(3 if v >= 0 else -3, 0),
                         textcoords="offset points", va="center",
                         ha="left" if v >= 0 else "right", fontsize=6.5, color="#2A2A2A")

    # B: the shape of the centrality effect -- DockQ against the trunk mean, by centrality rank.
    for arm, color in COLORS.items():
        d = byrank[byrank.arm == arm].groupby("centrality_rank").dockq_minus_mean.agg(
            ["mean", "std", "size"])
        se = d["std"] / np.sqrt(d["size"])
        ax2.fill_between(d.index, d["mean"] - 1.96 * se, d["mean"] + 1.96 * se, color=color,
                         alpha=.20, lw=0)
        ax2.plot(d.index, d["mean"], color=color, lw=1.7, marker="o", ms=3)
    ax2.axhline(0, color="#9A9A9A", lw=.7)
    ax2.set_title("B   Is the central pose the better pose?", loc="left", fontsize=9, pad=7,
                  weight="bold")
    ax2.set_xlabel("Centrality rank in its pool (1 = most central)")
    ax2.set_ylabel("DockQ − pool mean DockQ")
    ax2.set_xlim(.4, N + .6)
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))

    # C: the individual per-residue features, ranked by within-trunk strength.
    top = feats.head(12).iloc[::-1]
    yy = np.arange(len(top))
    h = .38
    ax3.barh(yy - h / 2, top.across_seed, height=h, color=COLORS["Different seeds"], lw=0)
    ax3.barh(yy + h / 2, top.within_seed, height=h, color=COLORS["Same seed"], lw=0)
    ax3.errorbar(top.within_seed, yy + h / 2, xerr=1.96 * top.within_se, fmt="none",
                 ecolor="#2A2A2A", elinewidth=.7, capsize=1.3)
    lim = max(CALLOUT * 1.2,
              float(top[["within_seed", "across_seed"]].abs().to_numpy().max()) * 1.3)
    for sign in (-1, 1):
        ax3.axvline(sign * CALLOUT, color="#9A9A9A", lw=.7, ls=(0, (2.2, 2.0)))
    ax3.axvline(0, color="#9A9A9A", lw=.7)
    ax3.set_yticks(yy)
    ax3.set_yticklabels(top.selector, fontsize=7.0)
    ax3.set_xlim(-lim, lim)
    ax3.set_title("C   Strongest single geometry features", loc="left", fontsize=9, pad=7,
                  weight="bold")
    ax3.set_xlabel("Spearman with DockQ")
    ax3.annotate("|ρ| = 0.15", xy=(CALLOUT, 1.0), xycoords=("data", "axes fraction"),
                 xytext=(3, -8), textcoords="offset points", fontsize=6.6, color="#8A8A8A",
                 ha="left", va="top")

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    clip_ticks(ax1, "x")
    clip_ticks(ax2)
    clip_ticks(ax3, "x")

    head.text(0.005, .45, "Higher spatial resolution does not rescue within-trunk pose selection",
              ha="left", va="center", weight="bold", fontsize=11)
    head.legend(handles=[Line2D([], [], lw=2.4, color=c, label=k) for k, c in COLORS.items()],
                loc="center right", bbox_to_anchor=(.998, .45), ncol=2, frameon=False,
                fontsize=8.2, handlelength=1.8, columnspacing=1.5)
    foot.text(
        0.005, .92,
        f"SAbDab: {n_interfaces} interfaces over {n_structures} structures with a complete 15 trunks × 15 poses grid of DockQ, ipTM and DeepRank-Ab. Centrality: −mean antigen CA RMSD to the\n"
        f"other 14 poses of the pool, in a frame superposed on the antibody chains; the pool is one trunk's 15 poses (same seed) or one pose from each of 15 trunks (different seeds).\n"
        f"Per-residue: {len(FEATURES)} contact-geometry numbers per pose; SUMMARY-4 is the same geometry averaged to four interface-level numbers, each of them nested in the {len(FEATURES)}, fitted identically.\n"
        f"Models cross-validated by GROUP K-FOLD ON STRUCTURE. Equal weight per interface throughout — B averages an interface's 15 trunks first, then weights interfaces equally — with\n"
        f"95% intervals over interfaces. C shows the 12 single features with the largest within-trunk |ρ|.",
        ha="left", va="top", fontsize=6.9, linespacing=1.5)
    assert_clean(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------------- main

# FOUR ARMS EACH, NOT FOUR AND THREE. The control has to be fitted with the same learners in the
# same arms as the thing it controls -- and the 49-vector's strongest arm is boosting on raw
# features, which is exactly the one the summary was previously not given.
MODELS = [("per-residue 49", FEATURES, "ridge", "within"),
          ("per-residue 49", FEATURES, "ridge", "raw"),
          ("per-residue 49", FEATURES, "gbm", "within"),
          ("per-residue 49", FEATURES, "gbm", "raw"),
          ("SUMMARY-4", SUMMARY_FEATURES, "ridge", "within"),
          ("SUMMARY-4", SUMMARY_FEATURES, "ridge", "raw"),
          ("SUMMARY-4", SUMMARY_FEATURES, "gbm", "within"),
          ("SUMMARY-4", SUMMARY_FEATURES, "gbm", "raw")]
LABELS = {
    "iptm": "ipTM",
    "deeprank_dockq": "DeepRank-Ab",
    "Ensemble centrality (Fv frame)": "Ensemble centrality (Fv frame)",
    "Ensemble centrality (own Ab chain)": "Ensemble centrality (own Ab chain)",
    "per-residue 49 ridge[within]": "Per-residue 49: ridge, within-std",
    "per-residue 49 ridge[raw]": "Per-residue 49: ridge, raw",
    "per-residue 49 gbm[within]": "Per-residue 49: boosting, within-std",
    "per-residue 49 gbm[raw]": "Per-residue 49: boosting, raw",
    "SUMMARY-4 ridge[within]": "SUMMARY-4: ridge, within-std",
    "SUMMARY-4 ridge[raw]": "SUMMARY-4: ridge, raw",
    "SUMMARY-4 gbm[within]": "SUMMARY-4: boosting, within-std",
    "SUMMARY-4 gbm[raw]": "SUMMARY-4: boosting, raw",
}


def run(frame, dmats, dmats_own, skip_features=False):
    """Every selector's per-interface within/across Spearman on one frame of poses."""
    corr_c, spread, byrank = centrality_correlations(frame, dmats, dmats_own)
    cols = ["iptm", "deeprank_dockq"]
    for name, features, kind, arm in MODELS:
        col = f"{name} {kind}[{arm}]"
        frame[col] = oof_predictions(frame, features, kind, arm)
        cols.append(col)
    corr_s = column_correlations(frame, cols)
    feats = column_correlations(frame, FEATURES) if not skip_features else pd.DataFrame(
        columns=["interface", "selector", "within_seed", "across_seed"])
    return pd.concat([corr_c, corr_s], ignore_index=True), feats, spread, byrank


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--readouts", type=Path, default=HERE / "pose_geometry_readouts.csv.gz")
    ap.add_argument("--distances", type=Path,
                    default=HERE / "pose_geometry_readouts_distance_matrices.npz")
    ap.add_argument("--distances-own", type=Path,
                    default=HERE / "pose_geometry_readouts_distance_matrices_abchain.npz",
                    help="the same matrices with the superposition restricted to the "
                         "interface's own antibody chain, so the frame choice is testable")
    ap.add_argument("--shuffle-control", action="store_true",
                    help="permute DockQ inside each interface; every arm must read ~0")
    ap.add_argument("--stem", default="spatial_resolution_within_vs_across_seed")
    a = ap.parse_args()

    d = pd.read_csv(a.readouts)
    d = d.sort_values(["interface", "seed", "pose"]).reset_index(drop=True)
    assert (d.groupby("interface").pose.apply(
        lambda s: (s.to_numpy().reshape(N, N) == POSE_IDS).all())).all(), "grid order broke"
    z = np.load(a.distances)
    dmats = {k: z[k] for k in z.files}
    zo = np.load(a.distances_own)
    dmats_own = {k: zo[k] for k in zo.files}
    # ONE COHORT FOR EVERY ROW OF EVERY TABLE. DeepRank-Ab is missing on some interfaces, and
    # without this its bar is a mean over a different set of complexes from the bars beside it --
    # which is how it came to read +0.155 across-trunk here against +0.201 on the 350-interface
    # cohort. Dropped up front, so the models train on the same interfaces they are read on too.
    cover = d.groupby("interface")[["iptm", "deeprank_dockq"]].apply(
        lambda g: bool(np.isfinite(g.to_numpy(float)).all()))
    if (~cover).any():
        print(f"dropping {int((~cover).sum())} of {len(cover)} interface(s) without a complete "
              f"ipTM and DeepRank-Ab grid, so every selector is read on one cohort")
        d = d[d.interface.isin(cover[cover].index)].reset_index(drop=True)
    n_i, n_s = d.interface.nunique(), d.structure.nunique()
    print(f"{n_i} interfaces, {n_s} structures, {len(d):,} poses")
    print(f"frame antibody CA RMSD after superposition: median "
          f"{d.groupby('interface').frame_ab_ca_rmsd.first().median():.3f} A")

    if a.shuffle_control:
        rng = np.random.default_rng(7)
        d["dockq"] = d.groupby("interface").dockq.transform(
            lambda s: rng.permutation(s.to_numpy()))
        print("SHUFFLE CONTROL: DockQ permuted inside each interface")

    # The per-feature table is skipped under the shuffle control: 48 permuted correlations are
    # 48 ways to read noise, and the arm-level numbers already answer whether anything leaked.
    corr, feats, spread, byrank = run(d, dmats, dmats_own, skip_features=a.shuffle_control)
    summary = summarise(corr, list(LABELS))
    assert summary.interfaces.nunique() == 1, "selectors are not on one cohort"
    summary["label"] = summary.selector.map(LABELS)
    halves = []
    for half, g in d.groupby("half"):
        # THE MODELS ARE REFIT INSIDE EACH HALF. Reading one global fit on half the interfaces
        # would share folds between the halves and understate the variation being checked.
        c, _, _, _ = run(g.reset_index(drop=True), dmats, dmats_own, skip_features=True)
        s = summarise(c, list(LABELS))
        s["half"] = half
        s["interfaces_in_half"] = g.interface.nunique()
        halves.append(s)
    halves = pd.concat(halves, ignore_index=True)

    stem = a.stem + ("_shuffled" if a.shuffle_control else "")
    corr.to_csv(HERE / f"{stem}_per_interface.csv", index=False, float_format="%.6g")
    summary.to_csv(HERE / f"{stem}_summary.csv", index=False, float_format="%.6g")
    halves.to_csv(HERE / f"{stem}_halves.csv", index=False, float_format="%.6g")
    spread.to_csv(HERE / f"{stem}_pose_spread.csv", index=False, float_format="%.6g")
    byrank.to_csv(HERE / f"{stem}_dockq_by_centrality_rank.csv", index=False,
                  float_format="%.6g")
    ftab = None
    if not a.shuffle_control:
        ftab = summarise(feats)
        ftab["abs_within"] = ftab.within_seed.abs()
        ftab = ftab.sort_values("abs_within", ascending=False).reset_index(drop=True)
        ftab["block"] = ftab.selector.map(
            {f: b for b, fs in FEATURE_BLOCKS.items() for f in fs})
        ftab.to_csv(HERE / f"{stem}_features.csv", index=False, float_format="%.6g")
        half_of = d.groupby("interface").half.first()
        feats["half"] = feats.interface.map(half_of)
        feats.to_csv(HERE / f"{stem}_features_per_interface.csv.gz", index=False,
                     float_format="%.6g")

    pd.set_option("display.width", 200)
    print("\n== within vs across, equal weight per interface ==")
    print(summary[["label", "within_seed", "within_se", "across_seed", "across_se", "ratio",
                   "interfaces"]].to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
    print("\n== the two disjoint halves (split by structure) ==")
    print(halves.pivot(index="selector", columns="half",
                       values=["within_seed", "across_seed"]).to_string(
                           float_format=lambda v: f"{v:+.4f}"))
    print("\n== antigen placement spread, median pairwise CA RMSD (A) ==")
    print(spread[["within_seed_median_rmsd", "across_seed_median_rmsd"]].describe().loc[
        ["mean", "50%"]].to_string(float_format=lambda v: f"{v:.3f}"))
    if ftab is not None:
        print("\n== strongest single features within a trunk ==")
        print(ftab.head(12)[["selector", "block", "within_seed", "within_se",
                             "across_seed"]].to_string(index=False,
                                                       float_format=lambda v: f"{v:+.4f}"))
        top5 = list(ftab.selector.head(5))
        print("\n== those features on the two disjoint halves ==")
        print(feats[feats.selector.isin(top5)].pivot_table(
            index="selector", columns="half", values=["within_seed", "across_seed"],
            aggfunc="mean").to_string(float_format=lambda v: f"{v:+.4f}"))
        plot(summary, ftab, byrank, n_i, n_s, stem)
        print(f"\nwrote {stem}.png / .pdf and seven csvs")


if __name__ == "__main__":
    main()
