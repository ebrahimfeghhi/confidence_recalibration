"""At the SAME oracle gain, does the arm a pool came from still predict what a selector captures?

THE QUESTION. The trunk arm offers more headroom than the diffusion arm, and the share a
selector converts rises steeply with headroom. Those two facts alone could manufacture the
whole arm difference: an arm that lands in high-headroom pools would show a higher share for
that reason and nothing else.

WHY NOT BINS. Bucketing oracle gain and comparing arms within a bucket does not control for it,
because the arms need not sit at the same place INSIDE a bucket -- trunk pools could cluster at
0.148 and diffusion pools at 0.102 and the bucket would call them equal. This uses each pool's
own oracle gain as a continuous predictor instead, so a pool at 0.148 is read against the fitted
curve at 0.148.

WHY A SPLINE AND NOT A QUADRATIC. A quadratic forces the curve to turn; capture looks monotone
and saturating, so the quadratic would buy curvature in the wrong shape and charge it to the arm
term. A natural cubic spline at quantile knots lets the curve be whatever it is. The spline is
not the finding -- it is there so the ARM term is not absorbing misfit.

THE UNIT IS A POOL OF 15, not an interface. A selector acts on a pool, and an interface's pools
differ in headroom as much as interfaces do. Pools from one structure are not independent, so
standard errors are clustered by structure.

WHAT IT CANNOT DO. It says whether the arms differ at equal oracle gain. It does not say why,
and it assumes two pools with the same oracle gain pose equally hard selection problems -- which
is an assumption, not a fact: the arms could differ in how the headroom is distributed over the
15 candidates, and that would show up here as an arm effect.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from layout_check import assert_clean

ARM = {"trunk": "#4B2E83", "diffusion": "#5FA8DC"}


def ns_basis(x, knots):
    """Natural cubic spline basis, truncated-power form with linear tails."""
    k = np.asarray(knots, float)
    K = len(k)
    def d(j):
        num = np.clip(x - k[j], 0, None) ** 3 - np.clip(x - k[-1], 0, None) ** 3
        return num / (k[-1] - k[j])
    cols = [x] + [d(j) - d(K - 2) for j in range(K - 2)]
    return np.column_stack(cols)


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
    scale = G / max(G - 1, 1)
    V = XtX_inv @ meat @ XtX_inv * scale
    return beta, np.sqrt(np.diag(V)), V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="capture_vs_headroom.csv",
                    help="one row per pool, written by capture_vs_headroom.py")
    ap.add_argument("--knots", type=int, default=4)
    a = ap.parse_args()

    d = pd.read_csv(Path(__file__).resolve().parent / a.pools)
    d = d.dropna(subset=["headroom", "ipTM", "DeepRank-Ab"])
    d["structure"] = d.interface.str.split("_").str[0]
    diff = (d.arm == "Diffusion diversity").to_numpy(float)
    x = d.headroom.to_numpy(float)
    kn = np.quantile(x, np.linspace(0, 1, a.knots))
    S = ns_basis(x, kn)

    print(f"{len(d):,} pools, {d.interface.nunique()} interfaces, {d.structure.nunique()} "
          f"structures   ({int((1-diff).sum()):,} trunk, {int(diff.sum()):,} diffusion)")
    print(f"knots at {np.round(kn, 4)}\n")

    fits = {}
    for sel in ("ipTM", "DeepRank-Ab"):
        y = d[sel].to_numpy(float)
        # intercept, spline in oracle gain, arm dummy, arm x spline
        X = np.column_stack([np.ones(len(d)), S, diff, S * diff[:, None]])
        beta, se, V = cluster_ols(X, y, d.structure.to_numpy())
        fits[sel] = (beta, V)
        ns = S.shape[1]
        print(f"{sel}")
        print(f"  arm (intercept shift)   {beta[1+ns]:+.4f} +- {1.96*se[1+ns]:.4f}")
        # individual spline coefficients are not interpretable here and are omitted; the
        # contrast below is what the model actually estimates well.
        # the quantity that matters: predicted capture of each arm at common headroom values
        print(f"  {'headroom':>9} {'trunk pred':>11} {'diffusion pred':>15} {'difference (95%)':>20}")
        for h in (0.05, 0.10, 0.15, 0.20, 0.30):
            s = ns_basis(np.array([h]), kn)
            xt = np.concatenate([[1.0], s[0], [0.0], np.zeros(ns)])
            xd = np.concatenate([[1.0], s[0], [1.0], s[0]])
            pt, pd_ = float(xt @ beta), float(xd @ beta)
            # delta-method SE on the difference
            # DELTA METHOD ON THE CONTRAST, not on the coefficients. The spline basis is
            # badly scaled, so individual arm x spline terms have enormous standard errors
            # while the PREDICTED DIFFERENCE they imply is tight -- reporting the coefficients
            # alone would read as "no effect" when the contrast is the estimable quantity.
            c = xd - xt
            sed = float(np.sqrt(c @ V @ c))
            print(f"  {h:9.2f} {pt:11.4f} {pd_:15.4f} {pd_-pt:9.4f} +- {1.96*sed:.4f}")
        print()
    plot(d, diff, x, kn, fits)


def plot(d, diff, x, kn, fits, stem="arm_effect_at_matched_headroom"):
    """Fitted curves with their data, and the arm difference with its interval underneath."""
    grid = np.linspace(x.min(), np.quantile(x, .995), 200)
    S = ns_basis(grid, kn)
    ns = S.shape[1]
    fig = plt.figure(figsize=(11.2, 6.4))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.30, 4.6, 0.80])
    top.text(.008, .4, "What each selector captures at the same oracle gain",
             fontsize=12.5, fontweight="bold", ha="left", va="center")
    axes = mid.subplots(2, 2, sharex=True, height_ratios=[1.9, 1])
    mid.subplots_adjust(left=.085, right=.965, top=.93, bottom=.09, wspace=.22, hspace=.30)

    for col, (sel, (beta, V)) in enumerate(fits.items()):
        ax, axd = axes[0][col], axes[1][col]
        y = d[sel].to_numpy(float)
        for lab, m in (("trunk", diff == 0), ("diffusion", diff == 1)):
            ax.scatter(x[m], y[m], s=2, color=ARM[lab], alpha=.10, lw=0, zorder=1)
        preds = {}
        for lab, isd in (("trunk", 0.0), ("diffusion", 1.0)):
            X = np.column_stack([np.ones(len(grid)), S, np.full(len(grid), isd),
                                 S * isd])
            pr = X @ beta
            se = np.sqrt(np.einsum("ij,jk,ik->i", X, V, X))
            preds[lab] = (pr, se, X)
            ax.plot(grid, pr, color=ARM[lab], lw=2.4, zorder=3, label=f"{lab} diversity")
            ax.fill_between(grid, pr - 1.96 * se, pr + 1.96 * se, color=ARM[lab],
                            alpha=.22, lw=0, zorder=2)
        C = preds["diffusion"][2] - preds["trunk"][2]
        dlt = C @ beta
        sed = np.sqrt(np.einsum("ij,jk,ik->i", C, V, C))
        axd.plot(grid, dlt, color="#111111", lw=2, zorder=3)
        axd.fill_between(grid, dlt - 1.96 * sed, dlt + 1.96 * sed, color="#999999",
                         alpha=.35, lw=0, zorder=2)
        axd.axhline(0, color="#444444", lw=1, zorder=1)
        # STACKED PANELS SHARING AN X: the top panel's lowest y label and the bottom panel's
        # highest sit in the same strip of the figure and collide. Pinning both sets of ticks
        # inside their own range keeps them apart whatever the data does.
        lo = float(min((dlt - 1.96 * sed).min(), -0.02))
        axd.set_ylim(lo * 1.15, 0.04)
        # AT MOST FOUR TICKS. The difference panel is short, and a 0.05 step over a range
        # reaching -0.15 crowds five labels into its height until they overlap.
        step = 0.05 if lo > -0.12 else 0.10
        axd.set_yticks([round(v, 2) for v in np.arange(np.ceil(lo / step) * step, 0.041, step)])
        ax.set_title(sel, loc="left", fontsize=10.5)
        # DeepRank's selected gain has a long right tail, and its 99th percentile pushes the
        # top tick past the canvas edge on the right-hand panel. Cap the view instead.
        top_y = min(max(.22, float(np.percentile(y, 99))), 0.60)
        ax.set_ylim(-.015, top_y)
        tstep = .05 if top_y <= .30 else .10
        ax.set_yticks([round(v, 2) for v in np.arange(0, top_y, tstep)])
        axd.set_xlabel("Oracle gain the pool offers")
        for a_ in (ax, axd):
            a_.spines[["top", "right"]].set_visible(False)
            a_.set_xlim(0, grid[-1])
            # KEEP TICKS ON THE LEFT. One panel was rendering its y labels on the right, past
            # the canvas edge, which the overlap check cannot see because nothing is out there
            # to collide with -- only the bounds check catches it.
            a_.yaxis.set_ticks_position("left")
            a_.yaxis.set_label_position("left")
        if col == 0:
            ax.set_ylabel("Selected gain")
            axd.set_ylabel("diffusion\nminus trunk")
            ax.legend(frameon=False, fontsize=9, loc="upper left")

    bot.text(.008, .95, "\n".join([
        f"SAbDab2, {len(d):,} pools of 15 over {d.interface.nunique()} interfaces. One dot per pool. Curves are a natural cubic spline in the pool's own oracle gain, fitted separately per arm, with",
        "standard errors clustered by structure. A spline rather than a quadratic because capture looks monotone and saturating, and a quadratic would force a turn and charge the misfit to the arm",
        "term. Bins were rejected: two arms can sit at different places inside one bin, so a bucket does not hold headroom fixed. The lower panel is the fitted difference with its delta-method 95%",
        "interval -- where it excludes zero, the arm still matters after headroom is accounted for.",
    ]), fontsize=6.9, ha="left", va="top")
    # FINAL SWEEP: drop any tick whose value lies outside its own axis limits. matplotlib does
    # not DRAW those, but their label artists still exist with a window extent, and one of them
    # was sitting past the right edge of the canvas. Clipping to the view is the general fix and
    # it costs nothing where the ticks are already inside.
    for a_ in fig.get_axes():
        for setter, getter, lim in ((a_.set_xticks, a_.get_xticks, a_.get_xlim()),
                                    (a_.set_yticks, a_.get_yticks, a_.get_ylim())):
            lo, hi = sorted(lim)
            keep = [v for v in getter() if lo - 1e-9 <= v <= hi + 1e-9]
            if keep:
                setter(keep)

    # Identify anything still outside the canvas before refusing, so the fix is informed.
    from layout_check import outside
    for txt, box, canvas in outside(fig):
        print(f"  OFFCANVAS {txt!r} at {tuple(round(v) for v in box)} canvas {canvas}")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")


if __name__ == "__main__":
    main()
