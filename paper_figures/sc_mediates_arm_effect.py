"""Does shape complementarity account for DeepRank-Ab's arm difference?

THE QUESTION. At equal oracle gain the diffusion arm still yields less selected gain, for
DeepRank-Ab as well as ipTM. Separately, DeepRank tracks shape complementarity more closely than
it tracks DockQ (rho 0.291 against 0.191 across trunks, 0.166 against 0.053 within a seed). If
the first fact is a consequence of the second, then telling the model what sc_value WOULD have
captured in each pool should absorb the arm term.

THE TEST. Two models of the same outcome, on the same pools:
  M1  DeepRank selected gain ~ spline(oracle gain) + arm + arm x spline
  M2  the same, plus the gain sc_value alone would have captured in that pool
If the arm contrast in M2 collapses toward zero, the arm difference runs through the physics.
If it survives, DeepRank is losing something on the diffusion axis that shape complementarity
does not account for.

sc_value AS A COVARIATE, NOT AS A SCORE. The regressor is not the descriptor's value -- that is
not comparable between pools -- but the DockQ an sc_value-argmax would have realised in that
pool, measured in the same units as the outcome. A pool where the physics would have picked
well and one where it would not are then on one scale.

ipTM IS FITTED TOO, as a control. It reads the physics less within a seed, so if the covariate
absorbs DeepRank's arm term and not ipTM's, that asymmetry is the finding rather than an
artefact of adding any correlated regressor.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from arm_effect_at_matched_headroom import cluster_ols, ns_basis
from sc_value_as_selector import antigen_per_pose
from trunk_vs_diffusion_selectability import (MASTER_POSES, N, PINNED_IDS,
                                              deeprank_by_interface)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afilter", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--pinned-deeprank", required=True)
    ap.add_argument("--knots", type=int, default=4)
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    # THE FIVE DESCRIPTORS THAT CLEAR |rho| = 0.15 ON THE TRUNK AXIS, each entered as the gain
    # its own argmax would have realised. The four where a LOW value means a better interface
    # are negated so "argmax" means "best pose" for all five.
    FEATS = [("sc_value", 1), ("Ab_fa_rep", -1), ("Ag_fa_rep", -1),
             ("dG_separated", -1), ("total_score", -1)]
    af = pd.read_csv(a.afilter, usecols=["pdb", "antigen", "seed", "sample",
                                         *[f for f, _ in FEATS]]).rename(
        columns={"sample": "pose"})
    for f, sgn in FEATS:
        af[f] = sgn * af[f]
    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "iptm", "deeprank_dockq"])
    # FREE-GRID POSES ONLY. The master now also carries the pinned poses, with deeprank_dockq
    # null on them, so concatenating it whole gave every pinned key a second row whose DeepRank
    # score was NaN. The all-columns-present test then rejected the pool, and the trunk arm
    # collapsed from 3,500 pools to ONE while the fit reported itself fine.
    m = m[m.dataset.eq("sabdab") & m.pose.isin(MASTER_POSES)][
        ["interface", "seed", "pose", "iptm", "deeprank_dockq"]]
    it = pd.read_csv(a.pinned_iptm, usecols=["iface", "seed", "sample", "iptm"]).rename(
        columns={"iface": "interface", "sample": "pose"})
    # THE PER-POSE ANTIGEN MAPPING, not a raw (pdb, antigen) merge. A first version joined
    # DeepRank's pinned scores on the antigen column directly and left deeprank_dockq null on
    # almost every pinned pool, so the trunk arm collapsed to ONE pool out of 13,432 and the
    # fit silently described the diffusion arm against nothing.
    dq_pin = pd.read_csv([q for q in a.dockq if "poses_pinned" in q][0],
                         usecols=["iface", "seed", "sample", "dockq", "model_chains"]).rename(
        columns={"iface": "interface"})
    dq_pin = dq_pin[dq_pin["sample"].isin(PINNED_IDS)]
    drp = deeprank_by_interface(a.pinned_deeprank, a.roles, dq_pin).rename(
        columns={"score": "deeprank_dockq", "sample": "pose"})
    pin = it.merge(drp, on=["interface", "seed", "pose"], how="inner")
    d = link.merge(af, on=["pdb", "antigen", "seed", "pose"], how="inner").merge(
        pd.concat([m, pin[["interface", "seed", "pose", "iptm", "deeprank_dockq"]]],
                  ignore_index=True), on=["interface", "seed", "pose"], how="left")

    rows = []
    for interface, g in d.groupby("interface", sort=True):
        p, f = g[g.pose.isin(PINNED_IDS)], g[g.pose.isin(MASTER_POSES)]
        pools = ([("Trunk diversity", s) for _, s in p.groupby("pose") if len(s) >= N] +
                 [("Diffusion diversity", s) for _, s in f.groupby("seed") if len(s) >= N])
        for arm, s in pools:
            if s[["iptm", "deeprank_dockq", *[f for f, _ in FEATS]]].isna().any().any():
                continue
            base = s.dockq.mean()
            r = {"interface": interface, "structure": interface.split("_")[0],
                 "arm": arm, "headroom": s.dockq.max() - base,
                 "ipTM": s.loc[s.iptm.idxmax(), "dockq"] - base,
                 "DeepRank-Ab": s.loc[s.deeprank_dockq.idxmax(), "dockq"] - base}
            for f, _ in FEATS:
                r[f + "_gain"] = s.loc[s[f].idxmax(), "dockq"] - base
            # POOL SHAPE. Two pools with the same oracle gain are not the same problem: one may
            # hold a lone standout and the other a gradual ladder. These two numbers say which.
            q = np.sort(s.dockq.to_numpy())[::-1]
            r["gap12"] = q[0] - q[1]                 # how far the best stands clear
            r["rest_sd"] = float(q[1:].std(ddof=1))  # how spread the others are
            rows.append(r)
    w = pd.DataFrame(rows)
    w.to_csv(Path(__file__).resolve().parent / "sc_mediates_arm_effect.csv", index=False)
    diff = (w.arm == "Diffusion diversity").to_numpy(float)
    x = w.headroom.to_numpy(float)
    kn = np.quantile(x, np.linspace(0, 1, a.knots))
    S = ns_basis(x, kn)
    ns = S.shape[1]
    print(f"{len(w):,} pools, {w.interface.nunique()} interfaces, {w.structure.nunique()} "
          f"structures  ({int((1-diff).sum()):,} trunk, {int(diff.sum()):,} diffusion)\n")

    for sel in ("DeepRank-Ab", "ipTM"):
        y = w[sel].to_numpy(float)
        print(f"{sel}")
        FG = [f + "_gain" for f, _ in FEATS]
        for label, extra in (("M1  no physics        ", None),
                             ("M2  + sc_value        ", w[["sc_value_gain"]].to_numpy(float)),
                             ("M3  + all 5 features  ", w[FG].to_numpy(float)),
                             ("M4  + pool shape      ", w[["gap12", "rest_sd"]].to_numpy(float)),
                             ("M5  + physics + shape ",
                              w[FG + ["gap12", "rest_sd"]].to_numpy(float))):
            cols = [np.ones(len(w)), S, diff[:, None], S * diff[:, None]]
            if extra is not None:
                cols.append(extra)
            X = np.column_stack(cols)
            beta, se, V = cluster_ols(X, y, w.structure.to_numpy())
            out = []
            for h in (0.10, 0.20, 0.30):
                s_ = ns_basis(np.array([h]), kn)[0]
                xt = np.concatenate([[1.0], s_, [0.0], np.zeros(ns)])
                xd = np.concatenate([[1.0], s_, [1.0], s_])
                if extra is not None:
                    z = np.zeros(extra.shape[1])
                    xt = np.concatenate([xt, z]); xd = np.concatenate([xd, z])
                c = xd - xt
                out.append(f"{float(c @ beta):+.4f}+-{1.96*float(np.sqrt(c @ V @ c)):.4f}")
            if extra is None:
                tail = ""
            elif extra.shape[1] == 1:
                tail = f"   sc coef {beta[-1]:+.3f}+-{1.96*se[-1]:.3f}"
            else:
                n_ex = extra.shape[1]
                names = (FG if n_ex == len(FG) else
                         ["gap12", "rest_sd"] if n_ex == 2 else FG + ["gap12", "rest_sd"])
                tail = "   coefs " + ", ".join(
                    f"{n.replace('_gain','')[:9]} {beta[-n_ex+i]:+.2f}"
                    for i, n in enumerate(names))
            print(f"  {label}   arm effect at 0.10 / 0.20 / 0.30 headroom: "
                  f"{out[0]}  {out[1]}  {out[2]}{tail}")
        print()


if __name__ == "__main__":
    main()
