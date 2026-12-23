"""Rank correlation on ONE cohort with ONE contrast, for both selectors.

WHY THIS EXISTS. Two measurements of the same thing disagreed. Figure 5's capture fractions
say DeepRank-Ab is relatively ~3x better than ipTM inside a trunk (0.43 vs 0.14 of its own
across-trunk rate), while rank correlations computed earlier said the two degrade identically
(0.34 vs 0.33). The earlier correlations were not comparable: they used the FREE 15x15 grid,
where "across seeds" moves the trunk AND the diffusion noise together, and a different 892-
interface cohort. This recomputes them on the pinned cohort with the pinned contrast, so the
two numbers finally describe the same experiment.

THE TWO AXES, both 15 candidates, both on the same interfaces:
    trunk      15 seeds at ONE pinned pose index -- diffusion noise identical across seeds
    diffusion  15 poses within ONE seed          -- trunk identical across poses

WHAT WOULD FALSIFY WHAT. If ipTM's within-trunk failure were purely its own architecture --
the trunk dominating a score whose pose pathway is weak -- then DeepRank, which never sees a
trunk, should rank the diffusion axis as well as the trunk axis. If instead poses that share a
trunk are intrinsically harder to tell apart, every scorer should lose the same FRACTION on
the diffusion axis. The ratio diffusion/trunk is therefore the diagnostic: ~1 for DeepRank
means ipTM-specific, equal ratios mean pose-intrinsic, and anything between is a mixture whose
split these numbers quantify.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
PINNED_IDS = np.arange(200, 205)
MASTER_POSES = np.array([*range(5), *range(100, 110)])
N = 15


def deeprank_by_interface(path, roles_csv, interfaces):
    r = pd.read_csv(roles_csv, usecols=["pdb", "model_chain", "role"])
    ag = set(r[r.role.str.startswith("ag")].set_index(["pdb", "model_chain"]).index)
    pairs = [(i.split("_")[0], c, i) for i in interfaces for c in i.split("_")[1]
             if (i.split("_")[0], c) in ag]
    link = pd.DataFrame(pairs, columns=["pdb", "antigen", "interface"]).drop_duplicates()
    d = pd.read_csv(path, usecols=["pdb", "antigen", "seed", "sample", "predicted_dockq"])
    d = d[d["sample"].isin(PINNED_IDS)]
    return d.merge(link, on=["pdb", "antigen"])[["interface", "seed", "sample",
                                                 "predicted_dockq"]]


def main(a):
    dq = pd.read_csv(a.pinned_dockq, usecols=["iface", "seed", "sample", "dockq"])
    dq = dq[dq["sample"].isin(PINNED_IDS)].rename(columns={"iface": "interface"})
    it = pd.read_csv(a.pinned_iptm, usecols=["iface", "seed", "sample", "iptm"]).rename(
        columns={"iface": "interface"})
    dr = deeprank_by_interface(a.pinned_deeprank, a.roles, set(dq.interface.unique()))
    pin = dq.merge(it, on=["interface", "seed", "sample"]).merge(
        dr, on=["interface", "seed", "sample"]).dropna()

    m = pd.read_csv(a.master, usecols=["dataset", "interface", "seed", "pose", "pose_set",
                                       "dockq", "iptm", "deeprank_dockq"])
    m = m[m.dataset.eq("sabdab") & ((m.pose_set.eq("orig") & m.pose.between(0, 4)) |
                                    (m.pose_set.eq("regen") & m.pose.between(100, 109)))]
    m = m.dropna(subset=["dockq", "iptm", "deeprank_dockq"])

    ca = pin.groupby(["interface", "seed"])["sample"].nunique().eq(5).groupby("interface").sum()
    cb = m.groupby(["interface", "seed"]).pose.nunique().eq(N).groupby("interface").sum()
    cohort = sorted(set(ca[ca >= N].index) & set(cb[cb >= N].index))
    if not cohort:
        raise SystemExit("empty cohort")

    rows = []
    for iface in cohort:
        p = pin[pin.interface.eq(iface)]
        seeds = np.sort(p.seed.unique())[:N]
        f = m[m.interface.eq(iface)]
        fseeds = np.sort(f.seed.unique())[:N]
        for score, label in [("iptm", "ipTM"), ("predicted_dockq", "DeepRank-Ab")]:
            # TRUNK: one pinned pose index, 15 seeds. Averaged over the five indices.
            g = p.pivot_table(index="sample", columns="seed", values="dockq").reindex(
                index=PINNED_IDS, columns=seeds)
            h = p.pivot_table(index="sample", columns="seed", values=score).reindex(
                index=PINNED_IDS, columns=seeds)
            tr = np.nanmean([spearmanr(g.to_numpy()[i], h.to_numpy()[i]).statistic
                             for i in range(len(PINNED_IDS))])
            # DIFFUSION: one seed, 15 poses. Averaged over the 15 seeds.
            mc = "iptm" if score == "iptm" else "deeprank_dockq"
            gq = f.pivot_table(index="seed", columns="pose", values="dockq").reindex(
                index=fseeds, columns=MASTER_POSES).to_numpy()
            gs = f.pivot_table(index="seed", columns="pose", values=mc).reindex(
                index=fseeds, columns=MASTER_POSES).to_numpy()
            di = np.nanmean([spearmanr(gq[i], gs[i]).statistic for i in range(N)])
            rows.append((iface, label, tr, di))

    d = pd.DataFrame(rows, columns=["interface", "selector", "trunk_rho", "diffusion_rho"])
    d.to_csv(HERE / "rank_correlation_by_axis.csv", index=False)
    print(f"cohort {len(cohort)} interfaces, "
          f"{len({i.split('_')[0] for i in cohort})} structures\n")
    for label, g in d.groupby("selector"):
        t, f_ = np.nanmean(g.trunk_rho), np.nanmean(g.diffusion_rho)
        print(f"{label:12s} trunk rho {t:+.4f}   diffusion rho {f_:+.4f}   "
              f"diffusion/trunk {f_/t:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pinned-dockq", required=True)
    ap.add_argument("--pinned-iptm", required=True)
    ap.add_argument("--pinned-deeprank", required=True)
    ap.add_argument("--master", required=True)
    ap.add_argument("--roles",
                    default="../extra_training/training/fold/chain_roles_all.csv")
    main(ap.parse_args())
