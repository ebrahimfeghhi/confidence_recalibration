"""Do physics features resolve pose quality within one trunk, where both scorers fail?

THE QUESTION. Two independent selectors fail to rank poses that share a trunk. ipTM barely
moves within a seed at all; DeepRank-Ab moves nearly as much within a seed as across it
(|Dscore| ratio 0.59-0.86) and still converts only ~20% of the diffusion headroom. Two stories
fit that. Either both scorers happen to be blind in the same place -- an unlikely coincidence
for an ipTM head and a GNN trained on DockQ -- or the fault is in the POSES: within one trunk
the binding mode is fixed and what varies is fine placement, which DockQ punishes hard but
which interface-level features may not resolve in a quality-predictive way.

THE INDEPENDENT PROBE. AFilter's REF2015 per-residue terms plus the InterfaceAnalyzer
descriptors are computed from the coordinates by Rosetta. They share no parameters, no training
data and no architecture with either scorer, so they are not a third opinion from the same
family. If the physics ALSO fails to resolve within-trunk quality, the pose explanation holds.
If the physics succeeds where both scorers fail, the pose explanation is dead and the finding
is that two scorers are leaving recoverable signal on the table.

THREE MEASUREMENTS, each contrasting WITHIN one seed against ACROSS seeds.

  1. DO THE FEATURES MOVE? Mirrors score_sensitivity_within_vs_across_seed on pairs of poses:
     x = |DDockQ|, y = distance in feature space. Every feature is standardized WITHIN its
     interface first, so a large complex's raw Rosetta energies cannot set the scale for
     everyone, and a feature that is constant across an interface's 225 poses contributes
     nothing rather than exploding. Equal pair counts per arm per interface, equal weight per
     interface, MEDIANS -- several REF2015 terms are heavy-tailed and a mean would be one pose.
     A same-seed curve far below the different-seed curve at matched |DDockQ| means the features
     genuinely do not see within-trunk variation.

  2. ARE THEY PREDICTIVE? Ridge, chosen over boosting because its coefficients are readable and
     because 47 features on 15 poses per trunk is a regime where a flexible learner would mostly
     fit the between-structure axis. Cross-validated by GROUP K-FOLD ON `structure`, never by
     row: poses of one complex are 225 near-copies and a row split would report memorisation.
     Two arms, because the honest test of "is the signal there" has to give the features their
     best shot:
       RAW      globally standardized features -> absolute DockQ. What a deployable selector is.
       WITHIN   features standardized inside each interface -> DockQ centred on its interface
                mean. Throws away the between-structure axis so the fit can only use
                within-structure contrast. The centring uses TRAINING labels only; the feature
                standardization uses the held-out interface's own features but none of its
                labels, and Spearman within a seed is invariant to a per-interface offset, so
                neither step can leak a held-out DockQ into its own prediction.
     Scored the same way the scorers were: Spearman(prediction, DockQ) WITHIN one seed over its
     15 poses, and ACROSS seeds at one pose per seed, equal weight per interface. ipTM and
     DeepRank-Ab are recomputed on this same cohort so the comparison is not against numbers
     from a different set of interfaces.

  3. WHICH FEATURES? Per-feature within-seed Spearman with DockQ, equal weight per interface,
     ranked. Ab_fa_rep / Ag_fa_rep are the prior favourites: AFilter's own top features, and
     strictly repulsive and capped, so they should fire exactly on the fine-placement clashes a
     fixed binding mode leaves behind.

THE LEAKAGE GUARD. The WITHIN arm standardizes a held-out interface's features using that
interface's own rows, so the obvious objection is that it has seen the test set. --shuffle-
control answers it by permuting DockQ inside each interface, which destroys every within-
interface ordering while leaving the between-interface structure and the whole feature pipeline
untouched. Both models must then score ~0 within AND ~0 across; anything else is a held-out
label finding its way back. Measured: ridge +0.004 / +0.004, boosting -0.007 / -0.010.

WHAT WOULD FALSIFY THE POSE HYPOTHESIS. A ridge within-seed Spearman comfortably above ipTM's
and DeepRank's on this cohort, or any single feature with |rho| > 0.15 within a seed, would say
the within-trunk ordering IS recoverable from the coordinates and that both scorers are the
problem. A within-seed rho that collapses to ipTM's level while the across-seed rho stays high
reproduces the scorers' own failure with a completely independent probe and supports it.

JOIN. AFilter is keyed by (pdb, antigen) like DeepRank, not by interface: one antigen chain
covers both the heavy-antigen and the light-antigen interface. The mapping is the one
trunk_vs_diffusion_selectability.deeprank_by_interface uses, so the same score lands on both
interfaces here as it does there. Rows whose Ab_*/Ag_* terms are blank have no residue pair
within 6 A; they are dropped, never imputed, and the 15x15 completeness requirement is applied
AFTER the drop so no grid is half physics and half nothing.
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
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
FOLD = Path("../extra_training/training/fold")
POSE_IDS = np.array([*range(5), *range(100, 110)])
N = len(POSE_IDS)
EDGES = np.array([0, .05, .10, .15, .20, .30, .40, .60, 1.01])
EXTRA_FEATURES = ["sc_value", "packstat", "dG_separated", "dSASA_int", "nres_int",
                  "delta_unsatHbonds", "n_ab_iface", "n_ag_iface", "total_score"]
COLORS = {"Same seed": "#5FA8DC", "Different seeds": "#4B2E83"}
N_SPLITS = 5
ALPHAS = np.logspace(-2, 5, 22)
CALLOUT = .15          # the brief's threshold for "this feature tracks within-trunk quality"


# ---------------------------------------------------------------------------- data

def afilter_by_interface(afilter_csv, roles_csv, interfaces):
    """AFilter rows keyed by interface, with the blank-interface rows dropped.

    Same (pdb, antigen) -> interface expansion as trunk_vs_diffusion_selectability's
    deeprank_by_interface: a role starting with "ag" marks the antigen model_chain, and an
    interface "<pdb><chain1><chain2>" claims the score of whichever of its two chains is that
    antigen. One antigen serving two interfaces duplicates the row, exactly as the master
    already duplicates DeepRank's.
    """
    r = pd.read_csv(roles_csv, usecols=["pdb", "model_chain", "role"])
    ag = r[r.role.str.startswith("ag")].set_index(["pdb", "model_chain"]).index
    pairs = []
    for interface in interfaces:
        pdb, chains = interface.split("_")
        for c in chains:
            if (pdb, c) in ag:
                pairs.append((pdb, c, interface))
    link = pd.DataFrame(pairs, columns=["pdb", "antigen", "interface"]).drop_duplicates()
    # EIGHT INTERFACES HAVE TWO ANTIGEN CHAINS AND NO ANTIBODY CHAIN (27uh_BC, 7stf_CD, ...).
    # They are antigen-antigen contacts, so AFilter's Ab_*/Ag_* split does not describe them and
    # there is no non-arbitrary way to pick which of the two antigens' rows they inherit. They
    # are dropped rather than silently duplicated into the grid, which is what a naive merge
    # does: it emits two rows per (interface, seed, pose) and the reshape then reads garbage.
    two = link.interface.duplicated(keep=False)
    if two.any():
        names = sorted(link.loc[two, "interface"].unique())
        print(f"dropping {len(names)} antigen-antigen interface(s) with no unique antigen "
              f"chain: {', '.join(names)}")
    link = link[~two]

    a = pd.read_csv(afilter_csv)
    features = [c for c in a.columns if c.startswith(("Ab_", "Ag_"))] + EXTRA_FEATURES
    blank = a[features].isna().any(axis=1)
    print(f"AFilter: {len(a):,} rows, dropping {blank.sum():,} ({blank.mean():.1%}) with no "
          f"residue pair within 6 A")
    a = a[~blank]
    a = a.merge(link, on=["pdb", "antigen"], how="inner")
    return a.rename(columns={"sample": "pose"}), features


def load(master_csv, afilter_csv, roles_csv):
    """One cohort: interfaces with a complete 15 seeds x 15 poses grid of DockQ AND physics."""
    cols = ["dataset", "structure", "interface", "seed", "pose", "pose_set", "dockq",
            "iptm", "deeprank_dockq"]
    m = pd.read_csv(master_csv, usecols=cols)
    keep = m.dataset.eq("sabdab") & (
        (m.pose_set.eq("orig") & m.pose.between(0, 4)) |
        (m.pose_set.eq("regen") & m.pose.between(100, 109)))
    m = m[keep].drop(columns=["dataset", "pose_set"]).dropna(subset=["dockq"])

    a, features = afilter_by_interface(afilter_csv, roles_csv, sorted(m.interface.unique()))
    d = m.merge(a[["interface", "seed", "pose", *features]], on=["interface", "seed", "pose"],
                how="inner")

    # Keep only (interface, seed) trunks with all 15 poses, THEN require 15 such trunks. Doing
    # it in this order stops a half-covered seed from being counted toward the 15 and then
    # reshaped into a grid full of the wrong poses.
    full = d.groupby(["interface", "seed"]).pose.transform("nunique").eq(N)
    d = d[full]
    complete = d.groupby("interface").seed.nunique()
    d = d[d.interface.isin(complete[complete >= N].index)]
    # An interface with MORE than 15 complete seeds would reshape wrongly; take the first 15,
    # the same truncation score_sensitivity_within_vs_across_seed applies.
    first = d.groupby("interface").seed.transform(lambda s: s.isin(np.sort(s.unique())[:N]))
    d = d[first].sort_values(["interface", "seed", "pose"])

    const = [f for f in features if d[f].std() == 0]
    if const:
        print(f"dropping {len(const)} globally constant feature(s): {', '.join(const)}")
    features = [f for f in features if f not in const]
    print(f"cohort: {d.interface.nunique():,} interfaces, {d.structure.nunique():,} structures, "
          f"{len(d):,} poses, {len(features)} features")
    assert len(d) == d.interface.nunique() * N * N, "cohort is not a stack of 15x15 grids"
    return d.reset_index(drop=True), features


def grids(frame, features):
    """Yield (interface, group frame, dockq[seed, pose], z[seed, pose, feature]).

    z standardizes each feature over the interface's own 225 poses. A feature with no variance
    inside this interface becomes exactly zero: it carries no within-interface information, and
    dividing by its zero spread would otherwise manufacture infinities out of nothing. The
    group frame is handed back so a caller reshaping another of its columns reads the rows in
    the SAME order the grid was built from.
    """
    for interface, g in frame.groupby("interface", sort=True):
        assert len(g) == N * N and (g.pose.to_numpy().reshape(N, N) == POSE_IDS).all()
        q = g.dockq.to_numpy().reshape(N, N)
        x = g[features].to_numpy(float).reshape(N, N, len(features))
        sd = x.std(axis=(0, 1))
        z = np.where(sd > 0, (x - x.mean(axis=(0, 1))) / np.where(sd > 0, sd, 1), 0.0)
        yield interface, g, q, z


# ------------------------------------------------------- 1. do the features move at all?

def pair_index(rng):
    """Same-seed and different-seed pose pairs, equal counts, as index arrays into [seed, pose].

    Lifted from score_sensitivity_within_vs_across_seed.pairs so the two measurements sample
    the same way; returned as indices rather than values because here each pair needs a
    47-vector difference, not a scalar.
    """
    iu = np.triu_indices(N, 1)
    si = np.repeat(np.arange(N), len(iu[0]))
    same = (si, np.tile(iu[0], N), si, np.tile(iu[1], N))

    n = same[0].size
    ai, bi = rng.integers(N, size=n), rng.integers(N, size=n)
    ok = ai != bi
    diff = (ai[ok], rng.integers(N, size=n)[ok], bi[ok], rng.integers(N, size=n)[ok])
    return {"Same seed": same, "Different seeds": diff}


def binned_median(dq, dist, idx):
    """Median distance per |DDockQ| bin; nan where this interface has no pair in the bin."""
    out = np.full(len(EDGES) - 1, np.nan)
    for b in range(len(out)):
        m = idx == b
        if m.any():
            out[b] = np.median(dist[m])
    return out


def movement(frame, features, seed=20261205):
    """Per-interface binned median feature distance, for the whole vector and per feature."""
    rng = np.random.default_rng(seed)
    euclid = {k: [] for k in COLORS}
    per_feature = {k: [] for k in COLORS}
    interfaces = []
    for interface, _, q, z in grids(frame, features):
        sel = pair_index(rng)
        interfaces.append(interface)
        for arm, (s1, p1, s2, p2) in sel.items():
            dq = np.abs(q[s1, p1] - q[s2, p2])
            dz = np.abs(z[s1, p1] - z[s2, p2])                       # [pair, feature]
            idx = np.digitize(dq, EDGES) - 1
            euclid[arm].append(binned_median(dq, np.linalg.norm(dz, axis=1), idx))
            per_feature[arm].append(
                np.stack([binned_median(dq, dz[:, j], idx) for j in range(len(features))]))
    return ({k: np.vstack(v) for k, v in euclid.items()},
            {k: np.stack(v) for k, v in per_feature.items()}, interfaces)


def tidy_movement(euclid, per_feature, features):
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    rows = []
    for arm, m in euclid.items():
        n = np.isfinite(m).sum(axis=0)
        mu, sd = np.nanmean(m, axis=0), np.nanstd(m, axis=0)
        for b in range(len(centres)):
            rows.append(("ALL (Euclidean)", arm, EDGES[b], EDGES[b + 1], centres[b],
                         mu[b], sd[b] / np.sqrt(max(n[b], 1)), int(n[b])))
    for arm, m in per_feature.items():
        n = np.isfinite(m).sum(axis=0)
        mu, sd = np.nanmean(m, axis=0), np.nanstd(m, axis=0)
        for j, f in enumerate(features):
            for b in range(len(centres)):
                rows.append((f, arm, EDGES[b], EDGES[b + 1], centres[b], mu[j, b],
                             sd[j, b] / np.sqrt(max(n[j, b], 1)), int(n[j, b])))
    return pd.DataFrame(rows, columns=["feature", "arm", "lo", "hi", "centre",
                                       "median_distance", "se", "interfaces"])


# -------------------------------------------------- 2/3. does the movement track quality?

def _spearman_rows(a, b):
    """Spearman per row of two [k, N] matrices; nan where a row of either side is constant."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / den, np.nan)


def _nanmean(v):
    """nanmean that returns nan for an all-nan input instead of warning about it.

    A feature that is constant across the 15 poses of every seed -- several REF2015 terms are,
    on interfaces with no proline or no disulfide -- has no defined rank correlation anywhere,
    and that is a fact about the feature, not an error to shout about once per interface.
    """
    v = np.asarray(v, float)
    m = np.isfinite(v)
    return float(v[m].mean()) if m.any() else np.nan


def rho_within_across(q, s, rng):
    """(within-seed, across-seed) Spearman(score, DockQ) for one interface's 15x15 grid.

    Within: the 15 poses of each seed in turn, averaged over the 15 seeds. Across: one pose
    drawn per seed, 15 seeds, averaged over 15 such draws -- the same construction
    score_sensitivity_within_vs_across_seed.correlations uses, so the two are comparable.
    """
    within = _nanmean(_spearman_rows(q, s))
    pick = rng.integers(N, size=(N, N))
    rows = np.arange(N)[None, :]
    across = _nanmean(_spearman_rows(q[rows, pick], s[rows, pick]))
    return within, across


def score_correlations(frame, features, columns, seed=20261206):
    """Per-interface within/across Spearman for each named score column and each feature."""
    rng = np.random.default_rng(seed)
    rows = []
    for interface, g, q, z in grids(frame, features):
        for c in columns:
            s = g[c].to_numpy(float).reshape(N, N)
            if np.isnan(s).any():          # DeepRank is short some poses; see cohort note below
                continue
            w, a = rho_within_across(q, s, rng)
            rows.append((interface, c, w, a))
        for j, f in enumerate(features):
            w, a = rho_within_across(q, z[:, :, j], rng)
            rows.append((interface, f, w, a))
    return pd.DataFrame(rows, columns=["interface", "feature", "within_seed", "across_seed"])


def design(frame, features, arm):
    """(X, y) for one model arm.

    arm "raw"    : features as Rosetta reports them -> absolute DockQ. What a deployable
                   selector would be: one model, every complex, no per-target calibration.
    arm "within" : features standardized inside each interface -> DockQ centred on its
                   interface's TRAINING mean. This throws the between-structure axis away so
                   the fit can only use within-structure contrast, which is the axis under
                   test. The held-out interface's feature mean and spread come from its own
                   FEATURES, which carry no labels; its target offset is never needed, because
                   within-seed and across-seed Spearman are both computed inside one interface
                   and so are invariant to a per-interface constant.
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


def oof_predictions(frame, features, kind, arm, n_splits=N_SPLITS):
    """Out-of-fold predictions of DockQ, CROSS-VALIDATED BY STRUCTURE.

    The grouping is the whole point. The 225 poses of one complex are near-copies of each
    other, so a row-wise split would put a pose of 7abc in train and another pose of 7abc in
    test and report memorisation as skill. GroupKFold on `structure` holds out every interface,
    seed and pose of a complex together.

    kind "ridge" is the headline model: linear, 43 readable coefficients, and the right
    capacity when the question is whether a signal exists at all rather than how to squeeze it.
    kind "gbm" is the backstop, present only so the negative result cannot be dismissed as the
    linear model's fault; if boosting also fails, the features really do not carry the ordering.
    """
    x, y = design(frame, features, arm)
    out, notes = np.full(len(frame), np.nan), []
    for tr, te in GroupKFold(n_splits=n_splits).split(x, y, groups=frame.structure):
        if kind == "ridge":
            mu, sd = x[tr].mean(axis=0), x[tr].std(axis=0)
            sd = np.where(sd > 0, sd, 1)
            model = RidgeCV(alphas=ALPHAS).fit((x[tr] - mu) / sd, y[tr])
            out[te] = model.predict((x[te] - mu) / sd)
            notes.append(f"{model.alpha_:g}")
        else:
            # EARLY STOPPING IS OFF ON PURPOSE. Its internal validation split is drawn by
            # ROW, so it would put poses of one complex on both sides and stop on a leaked
            # signal. The iteration count is fixed instead, and it is not a tuned knob: the
            # within-seed Spearman is +0.102 at 200 iterations, +0.102 at 400, +0.100 at 800
            # and +0.097 at 1600, so the arm sits on a plateau wherever it is cut.
            model = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=200,
                l2_regularization=1.0, early_stopping=False,
                random_state=0).fit(x[tr], y[tr])
            out[te] = model.predict(x[te])
            notes.append(f"{model.n_iter_}it")
    assert np.isfinite(out).all(), "a row was never held out"
    r = spearmanr(out, y).statistic
    print(f"  {kind}[{arm}]: folds {', '.join(notes)} | pooled out-of-fold "
          f"Spearman(pred, target) = {r:+.4f}")
    return out


def feature_table(corr, features):
    """Per-feature mean within/across Spearman, equal weight per interface, ranked by |within|."""
    t = corr[corr.feature.isin(features)].groupby("feature").agg(
        within_seed=("within_seed", "mean"), across_seed=("across_seed", "mean"),
        within_sd=("within_seed", "std"), interfaces=("within_seed", "size")).reset_index()
    t["abs_within"] = t.within_seed.abs()
    t["se_within"] = t.within_sd / np.sqrt(t.interfaces)
    return t.sort_values("abs_within", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------- figure

def clip_ticks(ax, which="both"):
    """Drop locator ticks that fall outside the view limits.

    MaxNLocator hands back ticks past the limit; matplotlib does not DRAW them, but the label
    artists still exist, still report visible, and still carry a window extent sitting outside
    the axes -- which is what layout_check sees colliding with the title band above. Same fix,
    and the same reason for it, as trunk_vs_diffusion_selectability.in_range_ticks.
    """
    for name in ("x", "y"):
        if which not in ("both", name):
            continue
        axis = ax.xaxis if name == "x" else ax.yaxis
        lo, hi = sorted(ax.get_xlim() if name == "x" else ax.get_ylim())
        axis.set_ticks([v for v in axis.get_majorticklocs()
                        if lo - 1e-12 <= v <= hi + 1e-12])


def plot(mov, summary, feats, n_interfaces, n_structures, n_shared, stem):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(12.6, 4.9), layout="constrained")
    fig.get_layout_engine().set(h_pad=.06, w_pad=.12)
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.52, 5.2, 0.76])
    ax1, ax2, ax3 = body.subplots(1, 3, width_ratios=[1.0, 1.06, 1.18])

    # A: does the physics move within a trunk?
    for arm, color in COLORS.items():
        d = mov.query("feature == 'ALL (Euclidean)' and arm == @arm").sort_values("centre")
        d = d[d.interfaces > 0]
        ax1.fill_between(d.centre, d.median_distance - 1.96 * d.se,
                         d.median_distance + 1.96 * d.se, color=color, alpha=.20, lw=0)
        ax1.plot(d.centre, d.median_distance, color=color, lw=1.7, marker="o", ms=3)
    ax1.set_title("A   Does the physics move?", loc="left", fontsize=9, pad=7, weight="bold")
    ax1.set_xlabel("|ΔDockQ| between two poses")
    ax1.set_ylabel("Feature-space distance (within-interface SD)")
    ax1.set_xlim(0, .62)
    ax1.set_ylim(bottom=0)
    ax1.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="upper"))

    # B: does it track quality? Paired bars, one pair per selector.
    labels = list(summary.label)
    yy = np.arange(len(labels))
    h = .36
    for off, (col, arm) in zip((h / 2, -h / 2), [("within_seed", "Same seed"),
                                                 ("across_seed", "Different seeds")]):
        ax2.barh(yy + off, summary[col], height=h, color=COLORS[arm], lw=0)
    ax2.axvline(0, color="#9A9A9A", lw=.7)
    ax2.set_yticks(yy)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_title("B   Does it track DockQ?", loc="left", fontsize=9, pad=7, weight="bold")
    ax2.set_xlabel("Mean Spearman with DockQ per interface")
    ax2.set_xlim(min(-.02, summary[["within_seed", "across_seed"]].min().min() * 1.35),
                 summary[["within_seed", "across_seed"]].max().max() * 1.30)
    for y, (w, a) in zip(yy, summary[["within_seed", "across_seed"]].to_numpy()):
        for off, v in zip((h / 2, -h / 2), (w, a)):
            ax2.annotate(f"{v:+.2f}", xy=(v, y + off), xytext=(3 if v >= 0 else -3, 0),
                         textcoords="offset points", va="center",
                         ha="left" if v >= 0 else "right", fontsize=6.6, color="#2A2A2A")

    # C: the individual features, ranked by within-seed strength, each paired with its own
    # across-seed value -- the contrast is the point, a feature that fires across trunks and
    # dies within one is the whole story in a single pair of bars.
    top = feats.head(12).iloc[::-1]
    yy = np.arange(len(top))
    h = .38
    ax3.barh(yy - h / 2, top.across_seed, height=h, color=COLORS["Different seeds"], lw=0)
    ax3.barh(yy + h / 2, top.within_seed, height=h, color=COLORS["Same seed"], lw=0)
    ax3.errorbar(top.within_seed, yy + h / 2, xerr=1.96 * top.se_within, fmt="none",
                 ecolor="#2A2A2A", elinewidth=.7, capsize=1.3)
    lim = max(CALLOUT * 1.18,
              float((top[["within_seed", "across_seed"]].abs().to_numpy().max())) * 1.25)
    for sign in (-1, 1):
        ax3.axvline(sign * CALLOUT, color="#9A9A9A", lw=.7, ls=(0, (2.2, 2.0)))
    ax3.axvline(0, color="#9A9A9A", lw=.7)
    ax3.set_yticks(yy)
    ax3.set_yticklabels(top.feature, fontsize=7.0)
    ax3.set_xlim(-lim, lim)
    ax3.set_title("C   Strongest features within a trunk", loc="left", fontsize=9, pad=7,
                  weight="bold")
    ax3.set_xlabel("Spearman with DockQ")
    ax3.annotate("within-seed call-out, |ρ| = 0.15", xy=(CALLOUT, 1.0),
                 xycoords=("data", "axes fraction"),
                 xytext=(3, -8), textcoords="offset points", fontsize=6.6, color="#8A8A8A",
                 ha="left", va="top")

    for ax in (ax1, ax2, ax3):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)
    clip_ticks(ax1)                       # B and C carry hand-set category labels on y
    clip_ticks(ax2, "x")
    clip_ticks(ax3, "x")

    head.text(0.005, .45, "AFilter physics features are as blind within a trunk as the two "
              "scorers are", ha="left", va="center", weight="bold", fontsize=11)
    # ONE legend for all three panels: the same two colours carry the same meaning in each.
    head.legend(handles=[Line2D([], [], lw=2.4, color=c, label=k) for k, c in COLORS.items()],
                loc="center right", bbox_to_anchor=(.998, .45), ncol=2, frameon=False,
                fontsize=8.2, handlelength=1.8, columnspacing=1.5)
    foot.text(
        0.005, .90,
        f"SAbDab2, {n_interfaces:,} interfaces across {n_structures:,} structures with a complete 15 seeds × 15 poses grid of DockQ and Rosetta physics. A: median distance over all\n"
        f"{len(feats)} features, each standardized inside its interface; equal pair counts per arm and equal weight per interface. B: ridge and gradient boosting on those features,\n"
        f"cross-validated by GROUP K-FOLD ON STRUCTURE, read on the {n_shared:,} interfaces all five scores cover so the five rows are the same interfaces. C: the 12 features with\n"
        f"the largest within-seed |ρ|, each shown beside its own across-seed value; equal weight per interface, 95% intervals on the within-seed bar.",
        ha="left", va="top", fontsize=6.9, linespacing=1.5)
    assert_clean(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------- main

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--master", type=Path, default=FOLD / "abag_all_results.csv")
    ap.add_argument("--afilter", type=Path, default=FOLD / "afilter_scores.csv")
    ap.add_argument("--roles", type=Path, default=FOLD / "chain_roles_all.csv")
    ap.add_argument("--stem", default="afilter_within_trunk_resolution")
    ap.add_argument("--shuffle-control", action="store_true",
                    help="permute DockQ inside each interface and re-fit; prints the negative "
                         "control for the within-interface arms and writes nothing")
    a = ap.parse_args()

    frame, features = load(a.master, a.afilter, a.roles)

    if a.shuffle_control:
        rng = np.random.default_rng(7)
        sh = frame.copy()
        sh["dockq"] = sh.groupby("interface").dockq.transform(
            lambda v: rng.permutation(v.to_numpy()))
        print("\n=== negative control: DockQ permuted inside each interface ===")
        for kind in ["ridge", "gbm"]:
            sh[f"{kind}_within"] = oof_predictions(sh, features, kind, "within")
            c = score_correlations(sh, [], [f"{kind}_within"])
            print(f"  {kind}: within {c.within_seed.mean():+.4f}  "
                  f"across {c.across_seed.mean():+.4f}   (both must be ~0)")
        raise SystemExit(0)
    n_iface, n_struct = frame.interface.nunique(), frame.structure.nunique()

    # (1) movement
    euclid, per_feature, interfaces = movement(frame, features)
    mov = tidy_movement(euclid, per_feature, features)
    mov.to_csv(HERE / f"{a.stem}_movement.csv", index=False)

    # (2) the fitted models, against both scorers on the same cohort
    MODELS = [("ridge", "raw"), ("ridge", "within"), ("gbm", "within")]
    for kind, arm in MODELS:
        frame[f"{kind}_{arm}"] = oof_predictions(frame, features, kind, arm)
    scores = ["iptm", "deeprank_dockq", "ridge_raw", "ridge_within", "gbm_within"]
    corr = score_correlations(frame, features, scores)
    corr.to_csv(HERE / f"{a.stem}_correlations.csv", index=False)

    NICE = {"iptm": "ipTM", "deeprank_dockq": "DeepRank-Ab",
            "ridge_raw": "Ridge on physics (raw)",
            "ridge_within": "Ridge on physics (within-interface)",
            "gbm_within": "Boosting on physics (within-interface)"}
    # ONE COHORT FOR THE FOUR SELECTORS. DeepRank-Ab is missing on some poses, so comparing its
    # mean against ipTM's over everything would compare two different sets of interfaces. The
    # bar panel uses only interfaces all four scores cover; the physics measurements above and
    # below keep the full cohort, since they need no scorer.
    sel = corr[corr.feature.isin(scores)]
    shared = sel.groupby("interface").feature.nunique().eq(len(scores))
    shared = set(shared[shared].index)
    print(f"selector panel cohort: {len(shared):,} of {n_iface:,} interfaces carry all "
          f"{len(scores)} scores")
    summary = sel[sel.interface.isin(shared)].groupby("feature").agg(
        within_seed=("within_seed", "mean"), across_seed=("across_seed", "mean"),
        within_se=("within_seed", lambda v: v.std() / np.sqrt(v.size)),
        across_se=("across_seed", lambda v: v.std() / np.sqrt(v.size)),
        interfaces=("within_seed", "size")).reindex(scores).reset_index()
    summary["label"] = summary.feature.map(NICE)
    summary.to_csv(HERE / f"{a.stem}_selectors.csv", index=False)

    # (3) per-feature ranking
    feats = feature_table(corr, features)
    feats.to_csv(HERE / f"{a.stem}_features.csv", index=False)

    plot(mov, summary, feats, n_iface, n_struct, len(shared), a.stem)

    print("\n=== (1) feature-space distance vs |dDockQ| (median, interface-weighted) ===")
    w = mov[mov.feature.eq("ALL (Euclidean)")].pivot_table(
        index="centre", columns="arm", values="median_distance")
    w["ratio same/diff"] = w["Same seed"] / w["Different seeds"]
    print(w.round(4).to_string())

    print("\n=== (2) Spearman with DockQ, equal weight per interface ===")
    for r in summary.itertuples():
        print(f"  {r.label:40s} within {r.within_seed:+.4f} (SE {r.within_se:.4f})   "
              f"across {r.across_seed:+.4f} (SE {r.across_se:.4f})   n={r.interfaces}")

    # PAIRED, because all five scores are read on the same 350 interfaces. An unpaired
    # comparison of two means with SE 0.009 each would understate what the shared interfaces
    # already cancel out.
    wide = sel[sel.interface.isin(shared)].pivot(index="interface", columns="feature",
                                                 values="within_seed")
    print("\n  paired within-seed differences vs the physics model "
          "(mean +- SE over the shared interfaces)")
    best = "gbm_within"
    for other in ["iptm", "deeprank_dockq", "ridge_within"]:
        d = (wide[best] - wide[other]).dropna()
        print(f"    {NICE[best]} - {NICE[other]:38s} {d.mean():+.4f} +- "
              f"{d.std() / np.sqrt(d.size):.4f}  (t = {d.mean() / (d.std() / np.sqrt(d.size)):+.2f})")

    print(f"\n=== (3) per-feature within-seed Spearman (top 15 of {len(feats)}) ===")
    print(feats.head(15)[["feature", "within_seed", "se_within", "across_seed",
                          "interfaces"]].round(4).to_string(index=False))
    hits = feats[feats.abs_within > CALLOUT]
    print(f"\nfeatures with |rho| > {CALLOUT} within a seed: {len(hits)}"
          + ("" if hits.empty else "\n" + hits[["feature", "within_seed"]].round(4)
             .to_string(index=False)))
    for f in ["Ab_fa_rep", "Ag_fa_rep"]:
        if f in set(feats.feature):
            r = feats[feats.feature.eq(f)].iloc[0]
            print(f"  prior favourite {f:12s} within {r.within_seed:+.4f} "
                  f"(rank {feats.index[feats.feature.eq(f)][0] + 1} of {len(feats)})   "
                  f"across {r.across_seed:+.4f}")
