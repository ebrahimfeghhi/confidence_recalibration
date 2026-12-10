"""Does ipTM reward a pose for agreeing with its siblings, beyond rewarding it for being good?

THE MODEL
    iptm_pose  ~  ns(dockq_pose)  +  agreement_pose

`agreement_pose` is the mean of the 28 directional entries of the 15 x 15 pose-to-pose DockQ
matrix that involve this pose -- its 14 as reference plus its 14 as model -- so it is "how much
this pose looks like the other poses of its own seed", measured with no reference structure
anywhere in it. The spline on the pose's own true DockQ is the control, and the single coefficient
on agreement is the whole answer.

WHY THE CONTROL HAS TO BEND. Forcing a straight line through a curved ipTM-vs-DockQ relationship
leaves the unmodelled curvature in the residual, and agreement correlates with DockQ strongly
enough to absorb it and be credited for quality it did not explain. The spline exists only to stop
that leak; its coefficients are nuisance.

KNOTS ARE SET BY MEANING, NOT BY QUANTILE. Interior knots at 0.23, 0.49 and 0.80 -- the
acceptable, medium and high DockQ thresholds -- with boundary knots at 0 and 1. Quantile placement
is the usual default and is wrong here: most poses sit near DockQ 0, so quantile knots bunch into
the failed-dock region and leave the range anyone cares about underfit, which is exactly where the
leak into the agreement term would happen.

FOUR CHECKS, because one coefficient from one specification is not a result.
    plain cubic     x, x^2, x^3 instead of the spline. If the agreement coefficient barely moves,
                    the spline is not earning its extra terms and the simpler fit is the one to
                    report.
    corr            the correlation between agreement and DockQ, printed first, because the
                    coefficient only means something relative to how entangled the two are.
    spline on both  agreement as its own natural spline. If its fitted curve is near-linear, a
                    single linear coefficient is an adequate summary and stays interpretable.
    per structure   a structure-level intercept, via the within transformation. The pooled fit can
                    be driven by easy targets differing from hard ones rather than by poses of the
                    same target differing from each other, and those are different claims.

CLUSTERED BY STRUCTURE. A structure contributes up to 2 interfaces x 15 seeds x 15 poses = 450
rows that share an antigen, a difficulty and a trunk family. Treating them as independent would
shrink the standard error by roughly the square root of that. Effect size is reported alongside
regardless, as the change in ipTM across the interquartile range of agreement.
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cohort import COHORT, read_paper_table, source_cohort  # noqa: E402

KNOTS = [0.0, 0.23, 0.49, 0.80, 1.0]


def ns_basis(x, knots):
    """Natural cubic spline basis, truncated-power form with linear tails."""
    k = np.asarray(knots, float)
    K = len(k)

    def d(j):
        num = np.clip(x - k[j], 0, None) ** 3 - np.clip(x - k[-1], 0, None) ** 3
        return num / (k[-1] - k[j])
    return np.column_stack([x] + [d(j) - d(K - 2) for j in range(K - 2)])


def cluster_ols(X, y, groups):
    """OLS with cluster-robust (CR0) standard errors."""
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in np.unique(groups):
        m = groups == g
        u = X[m].T @ resid[m]
        meat += np.outer(u, u)
    G = len(np.unique(groups))
    V = XtX_inv @ meat @ XtX_inv * (G / max(G - 1, 1))
    r2 = 1 - resid.var() / y.var()
    return beta, np.sqrt(np.diag(V)), r2


def agreement_column(matrix_dir, grid):
    """Mean of the 28 directional matrix entries involving each pose (14 as ref, 14 as model)."""
    rows = []
    for p in sorted(glob.glob(os.path.join(matrix_dir, "*.npz"))):
        z = np.load(p, allow_pickle=True)
        M, poses = z["dockq"], z["poses"]
        n = len(poses)
        # Row i is pose i AS REFERENCE, column i is pose i AS MODEL. Both directions are used
        # because the matrix is not symmetric -- fnat divides by the reference's contact count --
        # and a pose is equally "typical" whichever side of the comparison it is on.
        #
        # SUBTRACT THE DIAGONAL, do not mask it to NaN: np.sum propagates NaN rather than ignoring
        # it, so masking made every agreement value NaN and the merge returned an empty frame.
        diag = np.diag(M)
        agree = ((M.sum(1) - diag) + (M.sum(0) - diag)) / (2 * (n - 1))
        split, iface, seed = os.path.basename(p)[:-4].split("__")
        rows.append(pd.DataFrame({COHORT: source_cohort(split), "interface": iface, "seed": int(seed),
                                  "pose": poses, "agreement": agree}))
    a = pd.concat(rows, ignore_index=True)
    return grid.merge(a, on=[COHORT, "interface", "seed", "pose"], how="inner")


def report(name, beta, se, r2, idx, iqr):
    b, s = beta[idx], se[idx]
    print(f"  {name:<34} agreement {b:+.4f} +/- {s:.4f}   "
          f"(t {b/s:+.1f}, IQR effect {b*iqr:+.4f} ipTM)   R2 {r2:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=HERE.parents[1] / "paper_v2" / "controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--matrices", default=HERE.parents[1] / "paper_v2" / "pose_pair_matrices_free15")
    a = ap.parse_args()

    g = read_paper_table(a.grid, usecols=[COHORT, "structure", "interface", "seed", "pose",
                                     "dockq", "iptm"])
    d = agreement_column(str(a.matrices), g).dropna(subset=["dockq", "iptm", "agreement"])
    print(f"{len(d):,} poses | {d.groupby([COHORT,'interface']).ngroups:,} interfaces | "
          f"{d.structure.nunique()} structures | "
          f"{d.groupby([COHORT,'interface','seed']).ngroups:,} seeds\n")

    y = d.iptm.to_numpy(float)
    x = d.dockq.to_numpy(float)
    z = d.agreement.to_numpy(float)
    grp = d.structure.to_numpy()
    one = np.ones(len(d))
    iqr = float(np.percentile(z, 75) - np.percentile(z, 25))

    print(f"corr(agreement, dockq) = {np.corrcoef(z, x)[0,1]:+.4f}   "
          f"(spearman {pd.Series(z).corr(pd.Series(x), method='spearman'):+.4f})")
    print(f"agreement: median {np.median(z):.3f}, IQR {np.percentile(z,25):.3f}"
          f"-{np.percentile(z,75):.3f} (width {iqr:.3f})")
    print(f"ipTM:      median {np.median(y):.3f}, IQR {np.percentile(y,25):.3f}"
          f"-{np.percentile(y,75):.3f}\n")

    S = ns_basis(x, KNOTS)
    print(f"knots {KNOTS} -> {S.shape[1]} spline column(s) + intercept\n")

    print("MAIN AND CHECKS (coefficient on a linear agreement term unless noted)")
    X = np.column_stack([one, S, z])
    b, se, r2 = cluster_ols(X, y, grp)
    report("natural spline on dockq", b, se, r2, X.shape[1] - 1, iqr)

    Xc = np.column_stack([one, x, x**2, x**3, z])
    bc, sec, r2c = cluster_ols(Xc, y, grp)
    report("plain cubic on dockq", bc, sec, r2c, Xc.shape[1] - 1, iqr)

    Xn = np.column_stack([one, S, z])
    bn, sen, r2n = cluster_ols(Xn, y, grp)          # no agreement spline: reference for the next
    Sz = ns_basis(z, list(np.quantile(z, [0, .25, .5, .75, 1])))
    Xs = np.column_stack([one, S, Sz])
    bs, ses, r2s = cluster_ols(Xs, y, grp)
    print(f"  {'spline on agreement too':<34} R2 {r2s:.4f} vs {r2n:.4f} linear "
          f"(delta {r2s-r2n:+.5f}) -- linear is adequate if this is ~0")

    # WITHIN TRANSFORMATION, algebraically identical to a dummy per group for the slopes and far
    # cheaper than building 16,314 of them. The intercept is absorbed, so it is dropped from X.
    def demean(v, by):
        return v - pd.DataFrame(v).groupby(by).transform("mean").to_numpy().reshape(v.shape)

    seed_id = (d[COHORT] + "/" + d.interface + "/" + d.seed.astype(str)).to_numpy()
    for label, by in (("+ per-structure intercept", grp), ("+ per-seed intercept", seed_id)):
        Xw = np.column_stack([demean(S, by), demean(z, by)])
        bw, sew, r2w = cluster_ols(Xw, demean(y, by), grp)
        report(label, bw, sew, r2w, Xw.shape[1] - 1, iqr)
        if by is grp:
            b_struct = bw[-1]
        else:
            b_seed = bw[-1]

    # THE STAIRCASE IS THE RESULT, not any one rung. Pooled mixes easy targets with hard ones;
    # the structure intercept removes that; the seed intercept additionally removes everything the
    # 15 poses of one seed share, which is the trunk's entire state. What survives the last rung
    # can only come from poses of the SAME seed differing from each other, so it is the pose-level
    # claim. A collapse toward zero there would mean the opposite: tight seeds score high as a
    # block, and agreement says little about which pose inside a seed is scored higher.
    print(f"\n  STAIRCASE   pooled {b[-1]:+.4f}  ->  per-structure {b_struct:+.4f} "
          f"({b_struct/b[-1]:.0%})  ->  per-seed {b_seed:+.4f} ({b_seed/b[-1]:.0%})")

    # HOW MUCH OF THE WITHIN-SEED ipTM VARIATION DOES AGREEMENT ACTUALLY EXPLAIN. Comparing a
    # predicted shift (coefficient x the agreement IQR) against the observed ipTM IQR does NOT
    # answer this, and can return a number above 100% -- which is impossible as an explanation and
    # is how an earlier version of this script overstated the result. The two IQRs are not aligned
    # pose by pose and the coefficient is partialled on the DockQ spline, so they are not
    # commensurate. Variance shares are, so these are fitted directly on the seed-demeaned data.
    print("\nWITHIN-SEED VARIANCE EXPLAINED (all variables demeaned per seed)")
    yw = demean(y, seed_id)
    Sw, zw = demean(S, seed_id), demean(z, seed_id)
    for label, X_ in (("agreement alone", zw.reshape(-1, 1)),
                      ("dockq spline alone", Sw),
                      ("dockq spline + agreement", np.column_stack([Sw, zw]))):
        _, _, r2_ = cluster_ols(X_, yw, grp)
        print(f"  {label:<28} R2 {r2_:.4f}")
    _, _, r2_s = cluster_ols(Sw, yw, grp)
    _, _, r2_sz = cluster_ols(np.column_stack([Sw, zw]), yw, grp)
    print(f"  {'-> agreement adds':<28} {r2_sz - r2_s:+.4f} over the spline alone")


if __name__ == "__main__":
    main()
