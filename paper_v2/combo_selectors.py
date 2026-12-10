"""Do simple combinations of the signals we already have select better candidates than any one?

THE QUESTION AND THE BAR. Three signals sit on every candidate: the base score (ipTM, which mostly
reflects the blueprint), the second score (DeepRank-Ab, which reads only the candidate's own
structure) and agreement (a candidate's mean pairwise quality against the other 14 candidates of
its own blueprint). They read different things, so a combination may beat any of them alone. What
a plain least-squares fit on those three -- and a gradient-boosted fit on five -- recovers of the
best-available gain is the bar a trained fix has to clear, so this file is a floor rather than a
method: it has to be leak-free and it has to be fair, and nothing here is tuned.

NO FEATURE TOUCHES THE REFERENCE. Agreement is pose-to-pose quality, not pose-to-reference, so it
exists at inference time; the base and second scores are model outputs. Quality (DockQ) is the
target and appears nowhere on the input side. The folds are split BY EXAMPLE (structure), so every
group pair, blueprint and candidate of a structure lands in one fold -- a split by group pair would
put one interface of a complex in train and its sibling in test, and the two share a trunk.

THE SCALING EVALUATION IS figure1_controlled's, UNCHANGED, for settings 1 and 2. `draws` already
implements blueprint scaling (N blueprints, one candidate each) and candidate scaling (N candidates
from one blueprint) with a nested pool and a per-structure draw, and every selector sees the
identical pool in every draw. Setting 3 -- N blueprints with ALL 15 candidates, select one -- did
not exist, so `draws_full` adds it in the same style. At N=15 setting 3's pool is the entire 225-
candidate grid whatever the blueprint order is, so its band closes to zero there by construction;
settings 1 and 2 keep a live draw at N=15 and theirs do not.

WEIGHTING EVERY GROUP PAIR EQUALLY IN THE FIT IS A NO-OP HERE, and that is worth saying rather than
hiding behind a `sample_weight=` argument. The population is a complete 15 x 15 per group pair by
construction, so every group pair already contributes exactly 225 records. The weights are passed
anyway so the call stays correct if the population ever goes ragged.
"""
import argparse
import json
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
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figure1_controlled import COLORS, ORACLE, TITLES, draws, summarise  # noqa: E402
from layout_check import assert_clean  # noqa: E402
from paper_style import FS, panel, use  # noqa: E402

# Structures whose quality label is known to be mis-assigned: DockQ is a best-over-symmetry pick
# among the model chain pairs matching the interface's two reference chains, so with two
# sequence-identical antigen copies the pair it scored is chosen PER CANDIDATE while the features
# are always built on the one pair rank_loss.parse_iface names. See correction_head.load_label_pairs.
MISLABELLED = ("6fy3", "9o4n", "9ctu", "8ulf", "4o51", "7sk8", "7sk4")
# The second score is an unbounded regression output. Values just over 1.0 are genuine
# extrapolation past the label ceiling and are KEPT; a handful run to 1e8 because an unscaled
# Lennard-Jones edge feature blows up on clashing candidates, and those destroy any mean or linear
# fit while leaving Spearman untouched. Dropped, not clamped and not rescaled.
SECOND_MAX = 2.0

FEATURES = ["base_score", "second_score", "agreement", "bp_mean_base", "bp_mean_agreement"]
FEAT_LABEL = {"base_score": "base score", "second_score": "second score",
              "agreement": "agreement", "bp_mean_base": "blueprint mean base score",
              "bp_mean_agreement": "blueprint mean agreement"}
MODELS = {"A": FEATURES[:3], "B": FEATURES, "C": FEATURES}

RANDOM, BASE, SECOND, AGREE = "Random", "Base score", "Second score", "Agreement"
MODEL_SEL = {k: f"Model {k}" for k in MODELS}
SELECTORS = [RANDOM, BASE, SECOND, AGREE] + [MODEL_SEL[k] for k in MODELS]
COMBO_COLOR = "#3B2A6B"          # dark purple, the paper's partner to the light blue
SETTINGS = {
    "blueprint": dict(axis="seeds", xlabel="Number of blueprints (1 candidate each)",
                      title="Blueprint scaling, 1 candidate each",
                      what="fixes, per example, one random candidate for each blueprint and a "
                           "random blueprint order; the pool at N is that order's first N"),
    "candidate": dict(axis="poses", xlabel="Number of candidates (1 blueprint)",
                      title="Candidate scaling, 1 blueprint",
                      what="picks, per example, one random blueprint and a random order of its 15 "
                           "candidates; the pool at N is that order's first N"),
    "fullpool": dict(axis="full", xlabel="Number of blueprints (all 15 candidates each)",
                     title="Full pool, N blueprints x 15 candidates",
                     what="takes a random blueprint order per example; the pool at N is every "
                          "candidate of that order's first N blueprints, so at N=15 it is the "
                          "whole grid and the draw is exhausted"),
}


# ----------------------------------------------------------------- step 1: population
def population(grid, agree, keep_ambiguous=False, keep_unscorable=False):
    """-> (frame, exclusion table). One row per (candidate, group pair) with all four signals.

    EVERY EXCLUSION IS COUNTED TWICE, marginally and in sequence, because the reasons overlap
    heavily -- 62 of the 189 ambiguous-key group pairs also lose candidates to a missing second
    score -- and a single sequential column would make whichever reason ran first look dominant.
    """
    cols = ["split", "structure", "interface", "seed", "pose", "dockq", "iptm",
            "antigen", "deeprank_dockq"]
    d = pd.read_csv(grid, usecols=cols)
    a = pd.read_csv(agree, usecols=["split", "structure", "interface", "seed", "pose",
                                    "agreement"])
    d = d.merge(a, on=["split", "structure", "interface", "seed", "pose"], how="left")
    d["gp"] = d.split + "/" + d.interface

    # AMBIGUOUS LABEL MERGE KEY, at group-pair granularity. Both the quality label and the second
    # score are keyed on (example, antigen model chain, blueprint, candidate); the antigen is
    # resolved per candidate because DockQ lays the model over whichever copy of a multi-copy
    # antigen fits that candidate best. Where a group pair resolves to MORE THAN ONE antigen across
    # its 225 candidates, that key does not name one thing for the group pair, so the second score
    # is read off a different copy for different candidates of the same group pair.
    n_ant = d.groupby("gp").antigen.transform("nunique")
    flag = pd.DataFrame(index=d.index)
    flag["no agreement"] = d.agreement.isna()
    flag["no second score"] = d.deeprank_dockq.isna()
    flag[f"second score > {SECOND_MAX}"] = d.deeprank_dockq > SECOND_MAX
    flag["ambiguous label merge key (group pair)"] = (n_ant > 1) & (not keep_ambiguous)
    flag["known mis-assigned label (7 examples)"] = d.structure.isin(MISLABELLED)
    if keep_unscorable:
        # The 3,840 candidates with no second score are the ones where pdb2sql found NO
        # antibody-antigen contact at all, so no graph exists and no amount of compute scores them.
        # Ranking them last is what a real pipeline would do; it is a DIFFERENT population from the
        # one step 1 defines, and only the single-signal selectors can run on it.
        flag["no second score"] = False
    rows, seen = [], pd.Series(False, index=d.index)
    for name in flag.columns:
        rows.append(dict(reason=name, records=int(flag[name].sum()),
                         records_new=int((flag[name] & ~seen).sum()),
                         group_pairs_touched=int(d.loc[flag[name], "gp"].nunique()),
                         examples=int(d.loc[flag[name], "structure"].nunique())))
        seen |= flag[name]
    keep = d[~seen].copy()
    # COMPLETE 15 x 15 OR NOTHING. Every setting of step 6 draws from a group pair's 15 blueprints
    # and 15 candidates, and features 3-5 are defined over the full 15 siblings, so a group pair
    # that lost even one candidate cannot supply them. Dropping the group pair whole is the only
    # way to keep the three settings on one population.
    cnt = keep.groupby("gp").pose.size()
    full = set(cnt[cnt == 225].index)
    dropped = keep[~keep.gp.isin(full)]
    rows.append(dict(reason="group pair no longer a complete 15 x 15",
                     records=len(dropped), records_new=len(dropped),
                     group_pairs_touched=dropped.gp.nunique(),
                     examples=dropped.structure.nunique()))
    keep = keep[keep.gp.isin(full)].copy()
    if keep_unscorable:
        # Rank them last: below every real value, so they are never selected unless the pool holds
        # nothing else. No clamp, no imputation, no rescale.
        keep["deeprank_dockq"] = keep.deeprank_dockq.fillna(
            keep.deeprank_dockq.min() - 1.0)
    keep = keep.sort_values(["gp", "seed", "pose"]).reset_index(drop=True)
    keep = keep.rename(columns={"iptm": "base_score", "deeprank_dockq": "second_score",
                                "dockq": "quality"})
    # FEATURES 4 AND 5, over the full 15 siblings of the same blueprint AND group pair.
    gb = keep.groupby(["gp", "seed"])
    keep["bp_mean_base"] = gb.base_score.transform("mean")
    keep["bp_mean_agreement"] = gb.agreement.transform("mean")
    excl = pd.DataFrame(rows)
    excl.loc[len(excl)] = dict(reason="KEPT", records=len(keep), records_new=len(keep),
                               group_pairs_touched=keep.gp.nunique(),
                               examples=keep.structure.nunique())
    return keep, excl


# ----------------------------------------------------------------- step 3: folds
def folds(frame, n_folds, seed):
    """Fold id per record, assigned by EXAMPLE so a structure never straddles a fold."""
    ex = np.sort(frame.structure.unique())
    rng = np.random.default_rng(seed)
    fid = rng.permutation(len(ex)) % n_folds
    return pd.Series(dict(zip(ex, fid)))


# ----------------------------------------------------------------- step 4: models
def wr2(y, p, w):
    """Weighted R^2 against a weighted-mean baseline."""
    mu = np.average(y, weights=w)
    ss_res = np.sum(w * (y - p) ** 2)
    ss_tot = np.sum(w * (y - mu) ** 2)
    return 1.0 - ss_res / ss_tot


def fit_models(frame, fold_of, n_folds, seed):
    """-> (oof predictions per model, per-fold fit table, linear weights, model C importances).

    STANDARDISED ON THE TRAINING FOLDS ONLY, per fold. The held-out fold's mean and SD never enter
    its own standardisation, which is the only place a five-feature linear fit could leak.
    """
    y = frame.quality.to_numpy(float)
    f = frame.structure.map(fold_of).to_numpy()
    # Every group pair carries exactly 225 records, so equal-per-group-pair weights are uniform.
    w = np.ones(len(frame))
    oof = {k: np.full(len(frame), np.nan) for k in MODELS}
    fit_rows, wt_rows, imp_rows = [], [], []
    for k, feats in MODELS.items():
        X = frame[feats].to_numpy(float)
        for fold in range(n_folds):
            tr, te = f != fold, f == fold
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd = np.where(sd == 0, 1.0, sd)
            Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            if k == "C":
                m = GradientBoostingRegressor(max_depth=3, n_estimators=300,
                                              learning_rate=0.05, subsample=0.8,
                                              min_samples_leaf=50, random_state=seed)
            else:
                m = LinearRegression()
            m.fit(Xtr, y[tr], sample_weight=w[tr])
            ptr, pte = m.predict(Xtr), m.predict(Xte)
            oof[k][te] = pte
            fit_rows.append(dict(model=k, fold=fold, n_train=int(tr.sum()),
                                 n_test=int(te.sum()),
                                 r2_in_sample=wr2(y[tr], ptr, w[tr]),
                                 r2_out_of_fold=wr2(y[te], pte, w[te])))
            if k == "C":
                for name, v in zip(feats, m.feature_importances_):
                    imp_rows.append(dict(model=k, fold=fold, feature=name, importance=v))
            else:
                wt_rows.append(dict(model=k, fold=fold, feature="intercept",
                                    weight=float(m.intercept_)))
                for name, v in zip(feats, m.coef_):
                    wt_rows.append(dict(model=k, fold=fold, feature=name, weight=float(v)))
    return oof, pd.DataFrame(fit_rows), pd.DataFrame(wt_rows), pd.DataFrame(imp_rows)


# ----------------------------------------------------------------- step 6, setting 3
def draws_full(dq, scores, struct, n_draws, rng):
    """-> (oracle, selected) quality per (draw, N, group pair): N blueprints x ALL 15 candidates.

    THE SAME SHAPE AND THE SAME DRAW SCHEME as figure1_controlled.draws, so the three settings are
    one experiment: the blueprint order is drawn once per EXAMPLE and broadcast to its group pairs,
    the pool at N is nested inside the pool at N+1, and every selector sees the identical pool.
    The only difference is that a blueprint enters with all 15 of its candidates rather than one,
    so there is no candidate draw left to vary -- at N=15 every draw holds the whole 225 grid and
    the band closes to zero.
    """
    n_if, n_seed, n_pose = dq.shape
    n_struct = int(struct.max()) + 1
    i = np.arange(n_if)[:, None]
    r = np.arange(n_if)
    ora = np.empty((n_draws, n_seed, n_if))
    sel = {k: np.empty((n_draws, n_seed, n_if)) for k in scores}
    for d in range(n_draws):
        order = np.argsort(rng.random((n_struct, n_seed)), axis=1)[struct]
        q = dq[i, order]                                     # (group pair, blueprint, candidate)
        t = {k: v[i, order] for k, v in scores.items()}
        best_q = None
        best_t, best_t_q = {}, {}
        for j in range(n_seed):
            qj = q[:, j]
            mq = qj.max(axis=1)
            best_q = mq if j == 0 else np.maximum(best_q, mq)
            ora[d, j] = best_q
            for k, v in t.items():
                vj = v[:, j]
                am = vj.argmax(axis=1)
                cand_t, cand_q = vj[r, am], qj[r, am]
                if j == 0:
                    best_t[k], best_t_q[k] = cand_t.copy(), cand_q.copy()
                else:
                    better = cand_t > best_t[k]
                    best_t[k] = np.where(better, cand_t, best_t[k])
                    best_t_q[k] = np.where(better, cand_q, best_t_q[k])
                sel[k][d, j] = best_t_q[k]
    return ora, sel


def arrays(frame, score_cols):
    """(quality, {selector: score}, example codes) as (group pair, blueprint, candidate) arrays."""
    n_if = frame.gp.nunique()
    shape = (n_if, 15, 15)
    assert len(frame) == n_if * 225, f"{len(frame)} rows is not {shape}"
    dq = frame.quality.to_numpy(float).reshape(shape)
    scores = {k: v.reshape(shape) for k, v in score_cols.items()}
    struct = frame.structure.to_numpy().reshape(shape)[:, 0, 0]
    return dq, scores, pd.Categorical(struct).codes, n_if, frame.structure.nunique()


# ----------------------------------------------------------------- step 8: figure
def plot(data, setting, n_if, n_struct, n_draws, combo, out, neutral=True):
    """Three lines only -- best available, base score, best combination -- on three metrics."""
    use()
    oracle_label = "Best available" if neutral else ORACLE
    titles = TITLES if not neutral else [
        "Mean quality", "Acceptable or better (quality ≥ 0.23)",
        "Medium or better (quality ≥ 0.49)"]
    lines = [(ORACLE, oracle_label, COLORS[ORACLE]),
             (BASE, BASE, COLORS["ipTM-selected"]),
             (combo, f"{combo} (best combination)", COMBO_COLOR)]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.6))
    fig.subplots_adjust(left=.068, right=.985, top=.74, bottom=.33, wspace=.3)
    for col, (ax, metric, title) in enumerate(zip(axes, TITLES, titles)):
        for key, _lab, color in lines:
            g = data.query("metric == @metric and selector == @key").sort_values("pool")
            x, y, lo, hi = (g[c].to_numpy() for c in ["pool", "mean", "lo", "hi"])
            ax.fill_between(x, lo, hi, color=color, alpha=.17, lw=0, zorder=0)
            ax.plot(x, y, color=color, lw=1.7, zorder=2)
        ax.set(xlabel=SETTINGS[setting]["xlabel"], xlim=(1, 15), xticks=[1, 5, 10, 15])
        if col:
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        panel(ax)
        ax.set_title(title, loc="left", fontsize=FS["col_title"], pad=6)
    handles = [Line2D([], [], lw=1.9, color=c, label=lab) for _k, lab, c in lines]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, 1.0), ncol=3,
               frameon=False, handlelength=2.2, columnspacing=1.4, fontsize=FS["label"])
    fig.text(.068, .915, SETTINGS[setting]["title"], weight="bold", fontsize=FS["fig_title"])
    d = data.query("metric == 'Mean DockQ'").set_index(["selector", "pool"])["mean"]
    cap = textwrap.fill(
        f"{n_if:,} group pairs across {n_struct} examples, every group pair weighted equally, "
        f"every random choice made once per example. Each of {n_draws:,} draws "
        f"{SETTINGS[setting]['what']}. Lines are the mean over draws and bands span the middle "
        f"95% of them. Mean quality of the best available rises "
        f"{d[(ORACLE, 15)] - d[(ORACLE, 1)]:+.3f}, the base score "
        f"{d[(BASE, 15)] - d[(BASE, 1)]:+.3f} and {combo} "
        f"{d[(combo, 15)] - d[(combo, 1)]:+.3f}. Combination predictions are out-of-fold: five "
        f"folds split by example, standardised on the training folds only, no feature reads the "
        f"reference.", width=134)
    fig.text(.068, .022, cap, fontsize=FS["caption"], va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=HERE / "controlled_grid_15x15_free15_v2.csv.gz")
    ap.add_argument("--agree", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--keep-ambiguous", action="store_true",
                    help="sensitivity: do NOT exclude group pairs whose label merge key is "
                         "ambiguous")
    ap.add_argument("--unscorable-last", action="store_true",
                    help="sensitivity: keep the candidates with no second score and rank them "
                         "last instead of dropping them. Only the single-signal selectors run.")
    ap.add_argument("--stem", default="combo_selectors")
    a = ap.parse_args()
    out = Path(a.stem) if Path(a.stem).is_absolute() else HERE / a.stem

    frame, excl = population(a.grid, a.agree, a.keep_ambiguous, a.unscorable_last)
    excl.to_csv(f"{out}_exclusions.csv", index=False)
    print(excl.to_string(index=False))
    print(f"\npopulation: {len(frame):,} records | {frame.gp.nunique():,} group pairs | "
          f"{frame.structure.nunique()} examples | "
          f"{frame.groupby('gp').seed.nunique().unique()} blueprints each")

    score_cols = {}
    rng = np.random.default_rng(a.seed)
    score_cols[RANDOM] = rng.random(len(frame))       # argmax of fixed noise = a uniform pick
    score_cols[BASE] = frame.base_score.to_numpy(float)
    score_cols[SECOND] = frame.second_score.to_numpy(float)
    score_cols[AGREE] = frame.agreement.to_numpy(float)

    if not a.unscorable_last:
        fold_of = folds(frame, a.n_folds, a.seed)
        fold_of.rename("fold").rename_axis("example").to_frame().to_csv(f"{out}_folds.csv")
        oof, fit, wt, imp = fit_models(frame, fold_of, a.n_folds, a.seed)
        for k, v in oof.items():
            frame[f"oof_{k}"] = v
            score_cols[MODEL_SEL[k]] = v
        frame[["gp", "structure", "seed", "pose", "quality"]
              + [f"oof_{k}" for k in MODELS]].to_csv(f"{out}_oof.csv.gz", index=False)
        fit.to_csv(f"{out}_fit.csv", index=False)
        g = fit.groupby("model")[["r2_in_sample", "r2_out_of_fold"]].agg(["mean", "std"])
        print("\nweighted R^2, in sample (4 training folds) vs out of fold")
        print(g.to_string())
        wt.to_csv(f"{out}_weights.csv", index=False)
        print("\nlinear weights (standardised features), mean +- sd over the 5 folds")
        print(wt.groupby(["model", "feature"]).weight.agg(["mean", "std"]).to_string())
        imp.to_csv(f"{out}_importances.csv", index=False)
        print("\nmodel C feature importances, mean +- sd over the 5 folds")
        print(imp.groupby("feature").importance.agg(["mean", "std"])
              .sort_values("mean", ascending=False).to_string())

    dq, scores, struct, n_if, n_struct = arrays(frame, score_cols)
    curves, table = [], []
    for setting, cfg in SETTINGS.items():
        r = np.random.default_rng(a.seed)
        if cfg["axis"] == "full":
            ora, sel = draws_full(dq, scores, struct, a.draws, r)
        else:
            ora, sel = draws(dq, scores, struct, a.draws, r, cfg["axis"])
        data = summarise(ora, sel)
        data["setting"] = setting
        curves.append(data)
        d = data.set_index(["metric", "selector", "pool"])["mean"]
        for metric in TITLES:
            o1, o15 = d[(metric, ORACLE, 1)], d[(metric, ORACLE, 15)]
            for s in [ORACLE] + [k for k in SELECTORS if k in sel]:
                v1, v15 = d[(metric, s, 1)], d[(metric, s, 15)]
                table.append(dict(setting=setting, metric=metric, selector=s,
                                  at_n1=v1, at_n15=v15, gain=v15 - v1,
                                  share_of_best_available_gain=(v15 - v1) / (o15 - o1)))
        combos = {k: d[(TITLES[0], MODEL_SEL[k], 15)] for k in MODELS if MODEL_SEL[k] in sel}
        if combos:
            best = MODEL_SEL[max(combos, key=combos.get)]
            plot(data, setting, n_if, n_struct, a.draws, best, f"{out}_{setting}")
            print(f"-> {out}_{setting}.png   (best combination: {best})")
    pd.concat(curves).to_csv(f"{out}_curves.csv", index=False)
    tab = pd.DataFrame(table)
    tab.to_csv(f"{out}_table.csv", index=False)
    print("\n" + tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
