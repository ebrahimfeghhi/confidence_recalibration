"""Is the within-trunk signal absent, or present with a direction that differs per interface?

THE QUESTION THIS SETTLES. afilter_within_trunk_resolution fits ONE ridge across every complex
and finds it ranks poses within a trunk at Spearman +0.066 against +0.226 across trunks, the
same ~3.4x collapse the neural scorers show. Two very different worlds produce that number.
Either the physics genuinely does not order poses that share a trunk -- in which case nothing
built on these features will select within a seed -- or it does, but along a direction that is
specific to the interface, so that pooling 366 interfaces into one set of 43 coefficients
averages opposing rules into nothing. The global "within" arm does NOT test this: standardizing
features inside each interface removes the between-structure axis but still fits one shared
direction for everybody.

THE TEST. Fit a separate ridge on each interface's own 225 poses and let it find that
interface's own direction. If the within-seed Spearman climbs towards the across-trunk +0.226,
the signal was there and the global model was averaging it away -- a solvable problem, and one
that says what to build. If it stays near +0.066, the features do not resolve within-trunk
quality and no amount of per-target calibration will make them.

LEAVE ONE SEED OUT, NOT ONE POSE OUT. The 15 poses of a seed share a trunk and are near-copies;
holding out one of them while training on its 14 siblings would let the model memorise that
trunk and return the memory as skill -- exactly the leak GroupKFold on `structure` exists to
prevent in the global fit, reappearing one level down. Each fold therefore holds out a whole
seed: train on 14 seeds (210 poses), predict the held-out seed's 15. The within-seed Spearman
is then read on a seed the model never saw, and the across-seed arm draws one pose per seed
from those same held-out predictions, so both arms are out-of-fold in the same sense.

THE TARGET IS CENTRED ON THE TRAINING SEEDS' MEAN, never the held-out seed's, and the feature
standardization uses training rows only. Spearman within one seed is invariant to a constant
offset, so neither step can move the number it is scored by; they are there so the fit is
honest rather than because the metric would notice.

THREE CONTROLS, because "a per-interface fit does better" is the kind of result that is true
for the wrong reason more often than not:
  GLOBAL      the pooled ridge, scored on the SAME cohort and the SAME held-out poses, so the
              comparison is not against a number from a different set of interfaces.
  SHUFFLE     DockQ permuted inside each interface before fitting. 43 features on 210 training
              poses is enough capacity to invent structure; if the shuffled arm also rises, the
              rise is capacity, not signal.
  SEED-MEAN   predict each pose by its own seed's TRAINING-mean DockQ, which carries no
              within-seed information at all by construction. It is the floor the within-seed
              number has to clear to mean anything.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from afilter_within_trunk_resolution import (ALPHAS, FOLD, N, _nanmean, _spearman_rows, design,
                                             grids, load, oof_predictions, rho_within_across)

HERE = Path(__file__).resolve().parent


def per_interface_oof(q, z, alphas=ALPHAS, shuffle=None):
    """Leave-one-seed-out ridge inside ONE interface. Returns predictions shaped [seed, pose].

    q is [seed, pose] DockQ, z is [seed, pose, feature] already standardized over this
    interface's 225 poses. `shuffle` is a Generator for the control arm, which permutes DockQ
    over all 225 poses before fitting and leaves everything else identical.
    """
    y = q.reshape(-1).copy()
    if shuffle is not None:
        y = shuffle.permutation(y)
    y = y.reshape(N, N)
    x = z.reshape(N * N, z.shape[-1])
    pred = np.full((N, N), np.nan)
    alpha_used = []
    for s in range(N):
        tr = np.ones(N, bool)
        tr[s] = False
        xtr = x.reshape(N, N, -1)[tr].reshape(-1, z.shape[-1])
        ytr = y[tr].reshape(-1)
        mu, sd = xtr.mean(axis=0), xtr.std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        m = RidgeCV(alphas=alphas).fit((xtr - mu) / sd, ytr - ytr.mean())
        pred[s] = m.predict((z[s] - mu) / sd)
        alpha_used.append(m.alpha_)
    return pred, float(np.median(alpha_used))


def seed_mean_floor(q):
    """Each pose predicted by the mean DockQ of the OTHER seeds -- no within-seed information."""
    pred = np.full((N, N), np.nan)
    for s in range(N):
        tr = np.ones(N, bool)
        tr[s] = False
        pred[s] = q[tr].mean()
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", type=Path, default=FOLD / "abag_all_results.csv")
    ap.add_argument("--afilter", type=Path, default=FOLD / "afilter_scores.csv")
    ap.add_argument("--roles", type=Path, default=FOLD / "chain_roles_all.csv")
    ap.add_argument("--stem", default="per_interface_ridge_within_trunk")
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()

    frame, features = load(a.master, a.afilter, a.roles)

    # The pooled model, on this same cohort, to be scored on the same grids below.
    print("\nglobal pooled ridge (the comparison):")
    frame = frame.assign(global_pred=oof_predictions(frame, features, "ridge", "within"))

    rng = np.random.default_rng(a.seed)
    shuf = np.random.default_rng(a.seed + 1)
    rows, alphas = [], []
    for interface, g, q, z in grids(frame, features):
        pred, alpha = per_interface_oof(q, z)
        alphas.append(alpha)
        sh, _ = per_interface_oof(q, z, shuffle=shuf)
        arms = {"per-interface ridge": pred,
                "per-interface ridge [DockQ shuffled]": sh,
                "seed-mean floor": seed_mean_floor(q),
                "global pooled ridge": g.global_pred.to_numpy(float).reshape(N, N)}
        for label, s in arms.items():
            w, ac = rho_within_across(q, s, rng)
            rows.append((interface, g.structure.iloc[0], label, w, ac))

    per = pd.DataFrame(rows, columns=["interface", "structure", "arm", "within_seed",
                                      "across_seed"])
    per.to_csv(HERE / f"{a.stem}_per_interface.csv", index=False)

    out = (per.groupby("arm")[["within_seed", "across_seed"]]
              .agg(["mean", "sem"]).round(4))
    out.columns = ["_".join(c) for c in out.columns]
    out["ratio"] = (out.within_seed_mean / out.across_seed_mean).round(3)
    order = ["per-interface ridge", "global pooled ridge",
             "per-interface ridge [DockQ shuffled]", "seed-mean floor"]
    print(f"\nmedian ridge alpha per interface: {np.median(alphas):g}")
    print(f"\n{per.interface.nunique()} interfaces, {per.structure.nunique()} structures, "
          f"leave-one-seed-out inside each interface")
    print(out.reindex(order).to_string())

    pi = per[per.arm.eq("per-interface ridge")].set_index("interface").within_seed
    gl = per[per.arm.eq("global pooled ridge")].set_index("interface").within_seed
    d = (pi - gl).dropna()
    print(f"\nper-interface minus global, within-seed Spearman: mean {d.mean():+.4f}, "
          f"better on {int((d > 0).sum())} of {len(d)} interfaces")
    out.reindex(order).to_csv(HERE / f"{a.stem}_summary.csv")
    print(f"\nwrote {a.stem}_{{per_interface,summary}}.csv")


if __name__ == "__main__":
    main()
