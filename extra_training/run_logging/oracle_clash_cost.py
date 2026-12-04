#!/usr/bin/env python
"""DOES THE EXTRA POSES' BETTER ORACLE COME WITH MORE INTERFACE CLASH?

THE QUESTION. Going from 1 pose per seed to 15 raises the oracle DockQ, but no selector captures
much of that gain. One explanation is that the newly-reachable good poses are packed harder
against the antigen, so a clash-sensitive scorer penalises exactly the poses it should pick. This
compares, per interface, the oracle pose of the FULL pose set against the oracle pose of the
1-per-seed set, on clash and on DeepRank's own score.

WHY NOT COMPARE THE TWO SETS' MEAN CLASH. The 1-per-seed set is a SUBSET of the full set, so if
pose index carries no information both means are equal in expectation and the comparison measures
only the batch effect between the original samples 0-4 and the regenerated 100-109 -- which is
real (mean DockQ -0.0076, t -2.94) and has nothing to do with the oracle. The oracle gain is a
statement about the MAXIMUM, so the contrast has to be between the two maxima.

THE CLASH STATISTICS ARE DELIBERATELY NOT MEANS. DeepRank's edge `vdw` is an uncapped
Lennard-Jones term: on a sample pose its median is -0.079 (attractive), 78% of edges are
attractive, and the max is 1.8e9, so a mean is either one diverging atom pair or 78% attraction
cancelling the repulsion. Rosetta's fa_rep, which AFilter uses, is strictly repulsive AND capped,
which is why ITS mean behaves. Reported here instead:
  frac_out   fraction of edges outside the training p01-p99 vdw bounds. This is exactly the
             quantity DeepRank's own vdw_clash_flag thresholds at 0.05.
  p90, p99   high quantiles, robust to the divergent tail
  pos_sum    sum of the positive (repulsive) part only, the closest analogue to fa_rep
  pos_mean   that sum per edge, so interface size is divided out

Reads the master for DockQ, deeprank_scores.csv for the model's score, and only the TWO poses per
interface that the comparison needs out of the graph files -- not all 126,294.
"""
import argparse
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

STATS = ("frac_out", "p90", "p99", "pos_sum", "pos_mean")


def clash_stats(vdw, lo, hi):
    import numpy as np
    v = np.asarray(vdw, dtype=np.float64).ravel()
    if v.size == 0:
        return None
    pos = v[v > 0]
    return {
        "frac_out": float(((v < lo) | (v > hi)).mean()),
        "p90": float(np.percentile(v, 90)),
        "p99": float(np.percentile(v, 99)),
        "pos_sum": float(pos.sum()) if pos.size else 0.0,
        "pos_mean": float(pos.sum() / v.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=f"{ROOT}/training/fold/abag_all_results.csv")
    ap.add_argument("--features-dir", default=f"{ROOT}/training/fold/deeprank_features")
    ap.add_argument("--dr-scores", default=f"{ROOT}/training/fold/deeprank_scores.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv")
    ap.add_argument("--bounds", default=f"{ROOT}/training/runs/deeprank_ab_cpu/source/src/"
                                       f"weights/vdw_energy_bounds.json")
    ap.add_argument("--split", default="train")
    ap.add_argument("--baseline-sample", type=int, default=0,
                    help="the pose each seed contributes to the 1-per-seed arm")
    ap.add_argument("--limit", type=int, default=0, help="interfaces, for a quick look")
    a = ap.parse_args()

    import glob
    import json
    import h5py
    import numpy as np
    from scipy import stats as sps
    import merge_all_results as M

    lo = hi = None
    with open(a.bounds) as fh:
        b = json.load(fh)
        lo, hi = float(b["vdw_energy_p01"]), float(b["vdw_energy_p99"])

    ag_chains = M.load_antigen_chains(a.roles)

    # ---- DockQ per (interface, seed, pose) ------------------------------------------------
    dq = collections.defaultdict(dict)
    for r in csv.DictReader(open(a.master)):
        if r["dataset"] != "sabdab" or r["split"] != a.split or not r["dockq"]:
            continue
        dq[r["interface"]][(int(r["seed"]), int(r["pose"]))] = float(r["dockq"])

    drs = {}
    if os.path.exists(a.dr_scores):
        for r in csv.DictReader(open(a.dr_scores)):
            try:
                drs[(r["pdb"], r["antigen"], int(r["seed"]), int(r["sample"]))] = \
                    float(r["predicted_dockq"])
            except (KeyError, TypeError, ValueError):
                continue

    # ---- which graph file holds a given (pdb, antigen, sample) ----------------------------
    index = collections.defaultdict(list)
    for f in glob.glob(os.path.join(a.features_dir, "*_graph.hdf5")):
        stem = os.path.basename(f)[:-len("_graph.hdf5")]
        pair, _, batch = stem.partition("__")
        index[pair].append((batch, f))

    def graph_for(pdb, ag, sample):
        for batch, f in index.get(f"{pdb}_{ag}", ()):
            for part in batch.split("_"):
                if "-" in part:
                    s, e = part.split("-")
                    if int(s) <= sample <= int(e):
                        return f
        return None

    ifaces = sorted(dq)
    if a.limit:
        ifaces = ifaces[:a.limit]

    rows, missing = [], collections.Counter()
    cache = {}
    for iface in ifaces:
        pdb = iface.split("_", 1)[0]
        ag = M.antigen_model_chain(ag_chains, pdb, iface)
        if ag is None:
            missing["no_antigen"] += 1
            continue
        poses = dq[iface]
        base = {k: v for k, v in poses.items() if k[1] == a.baseline_sample}
        if len(base) < 2 or len(poses) <= len(base):
            missing["no_extra_poses"] += 1
            continue
        o_full = max(poses, key=lambda k: poses[k])
        o_base = max(base, key=lambda k: base[k])

        got = {}
        for tag, key in (("full", o_full), ("base", o_base)):
            f = graph_for(pdb, ag, key[1])
            if f is None:
                missing["no_graph_file"] += 1
                break
            h = cache.get(f)
            if h is None:
                if len(cache) > 24:
                    for _k, _v in cache.items():
                        _v.close()
                    cache.clear()
                h = cache[f] = h5py.File(f, "r")
            ent = f"pose{key[0]}s{key[1]}"
            if ent not in h:
                missing["pose_not_in_graph"] += 1
                break
            st = clash_stats(h[ent]["edge_data"]["vdw"][()], lo, hi)
            if st is None:
                missing["empty_graph"] += 1
                break
            st["dockq"] = poses[key]
            st["dr"] = drs.get((pdb, ag, key[0], key[1]), float("nan"))
            st["n_edge"] = int(np.asarray(h[ent]["edge_data"]["vdw"][()]).ravel().size)
            got[tag] = st
        if len(got) == 2:
            rows.append((iface, got["full"], got["base"], o_full != o_base))

    for h in cache.values():
        h.close()

    if not rows:
        print(f"nothing comparable: {dict(missing)}")
        return

    changed = [r for r in rows if r[3]]
    print(f"{len(rows)} interface(s) compared"
          + (f"   (skipped: {dict(missing)})" if missing else ""))
    print(f"the full-set oracle is a DIFFERENT pose on {len(changed)} of them "
          f"({len(changed) / len(rows):.1%}); the rest already had their best pose in the "
          f"1-per-seed arm and contribute a zero difference to every column below")
    print()

    def table(sel, label):
        if not sel:
            print(f"{label}: none")
            return
        print(f"{label}  n={len(sel)}")
        print(f"  {'quantity':<12}{'full-set oracle':>17}{'1-per-seed oracle':>19}"
              f"{'delta':>11}{'t':>8}{'p':>11}")
        for name in ("dockq", "dr") + STATS:
            x = np.array([r[1][name] for r in sel], dtype=float)
            y = np.array([r[2][name] for r in sel], dtype=float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 2:
                continue
            t = sps.ttest_rel(x[m], y[m])
            print(f"  {name:<12}{x[m].mean():17.4f}{y[m].mean():19.4f}"
                  f"{(x[m] - y[m]).mean():+11.4f}{t.statistic:+8.2f}{t.pvalue:11.2e}")
        print()

    table(rows, "ALL INTERFACES")
    table(changed, "ONLY WHERE THE EXTRA POSES MOVED THE ORACLE")

    if changed:
        # DOES THE MODEL RANK THE BETTER POSE BELOW THE OLD ONE? That is the claim being tested.
        d_dq = np.array([r[1]["dockq"] - r[2]["dockq"] for r in changed])
        d_dr = np.array([r[1]["dr"] - r[2]["dr"] for r in changed])
        ok = np.isfinite(d_dr)
        print(f"on the {int(ok.sum())} moved interfaces with DeepRank scores for both poses:")
        print(f"  DockQ really improved on   {(d_dq[ok] > 0).sum()}/{int(ok.sum())}")
        print(f"  DeepRank scored it LOWER   {(d_dr[ok] < 0).sum()}/{int(ok.sum())}"
              f"   ({(d_dr[ok] < 0).mean():.1%})")
        print(f"  correlation of d(DockQ) with d(DeepRank): "
              f"{np.corrcoef(d_dq[ok], d_dr[ok])[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
