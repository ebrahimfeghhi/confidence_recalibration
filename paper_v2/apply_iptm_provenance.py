#!/usr/bin/env python
"""Replace the cohort's poses 0-4 ipTM with the recomputed, control-verified values.

WHY THESE ROWS AND ONLY THESE. The 15 poses behind Figures 1 and 2 are two different things: poses
0-4 are the trunk's OWN diffusion samples (pose_kind 'original', 81,600 rows) and poses 100-109 are
the regenerated batches (pose_kind 'rediffuse', 163,200 rows). Only the first group was rescored,
because only the first group's stored ipTM was in doubt.

THE RECOMPUTE IS VERIFIED, NOT ASSUMED. The plan behind it carries 810 kind='control' rows -- poses
whose ipTM was already stored -- precisely so the recompute can be checked against them. On
2026-12-05 those controls returned 810 of 810 with a maximum absolute difference of 1e-06 against a
1e-05 threshold, so the recompute is keyed correctly. (They did not come back on the first attempt:
cohort_iptm_forward filtered the plan to kind=='forward' and dropped every control row, which its
--kinds flag now makes explicit.)

NOTHING IS DROPPED AND NOTHING IS LOST. Every input row appears in the output; the superseded value
is kept in `iptm_pre_provenance` and the source is recorded in `iptm_source`, the same contract
apply_copy_repair.py follows. Coverage is REQUIRED to be total: a missing recompute for a row this
script claims to fix would leave a stale number wearing a new label, so a single uncovered
'original' row is a refusal rather than a skip.
"""
import argparse
import csv
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KEY = ["structure", "interface", "seed", "pose"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=os.path.join(HERE, "controlled_grid_15x15_free15.csv.gz"))
    ap.add_argument("--provenance", default=os.path.join(
        ROOT, "extra_training/analysis/iptm_provenance/provenance_card*.csv"),
        help="glob; the *_control.csv files are EXCLUDED, they are the verification not the payload")
    ap.add_argument("--out", default=os.path.join(HERE, "controlled_grid_15x15_free15_prov.csv.gz"))
    ap.add_argument("--report", default="")
    ap.add_argument("--orig-poses", default="0,1,2,3,4",
                    help="WHICH POSE IDS ARE THE TRUNK'S OWN, used only when the table carries no "
                         "pose_kind column. pose_agreement_free15.csv.gz is such a table -- figure2 "
                         "takes its ipTM from there and not from the grid, so correcting the grid "
                         "alone leaves figure 2 drawing the old numbers while appearing to be "
                         "regenerated. Measured: the two differ by nothing at all until this is "
                         "applied to both.")
    a = ap.parse_args()

    files = [f for f in sorted(glob.glob(a.provenance)) if not f.endswith("_control.csv")]
    if not files:
        raise SystemExit(f"STOP: no provenance csv matched {a.provenance}")
    rows = []
    for f in files:
        rows.append(pd.read_csv(f))
        print(f"  read {len(rows[-1]):,} row(s) from {os.path.basename(f)}")
    pv = pd.concat(rows, ignore_index=True)
    if pv.duplicated(KEY).any():
        raise SystemExit(f"STOP: the provenance rows hold {int(pv.duplicated(KEY).sum())} duplicate "
                         f"key(s); one pose would have two values and which one won would be file order")
    pv = pv[KEY + ["iptm"]].rename(columns={"iptm": "_iptm_new"})

    g = pd.read_csv(a.grid, low_memory=False)
    if g.duplicated(KEY).any():
        raise SystemExit(f"STOP: the grid holds {int(g.duplicated(KEY).sum())} duplicate key(s)")
    for c in KEY:
        g[c] = g[c].astype(str)
        pv[c] = pv[c].astype(str)
    n_orig = None  # resolved after the merge, where the selector is decided
    m = g.merge(pv, on=KEY, how="left")
    if len(m) != len(g):
        raise SystemExit(f"STOP: the merge changed the row count, {len(g)} -> {len(m)}")

    if "pose_kind" in m.columns:
        is_orig = (m.pose_kind == "original").to_numpy()
        how = "pose_kind == 'original'"
    else:
        _ids = {t.strip() for t in str(a.orig_poses).split(",") if t.strip()}
        is_orig = m["pose"].astype(str).isin(_ids).to_numpy()
        how = f"pose in {sorted(_ids, key=int)}"
    print(f"  rows to replace selected by {how}")
    have = m["_iptm_new"].notna().to_numpy()
    n_orig = int(is_orig.sum())
    uncovered = int((is_orig & ~have).sum())
    if uncovered:
        raise SystemExit(
            f"STOP: {uncovered:,} of {n_orig:,} pose_kind='original' row(s) have no recomputed ipTM. "
            f"Replacing the rest would leave those carrying their old value under a table that says "
            f"its 0-4 ipTM is the verified recompute.")
    stray = int((~is_orig & have).sum())

    m["iptm_pre_provenance"] = m["iptm"]
    m["iptm_source"] = np.where(is_orig, "provenance_2026_12_05", "as_scored")
    old = pd.to_numeric(m["iptm"], errors="coerce").to_numpy()
    new = pd.to_numeric(m["_iptm_new"], errors="coerce").to_numpy()
    m["iptm"] = np.where(is_orig, new, old)
    m = m.drop(columns=["_iptm_new"])

    d = np.abs(new[is_orig] - old[is_orig])
    d = d[np.isfinite(d)]
    print(f"  grid rows {len(g):,}; pose_kind='original' {n_orig:,} (all covered); "
          f"'rediffuse' left untouched {len(g) - n_orig:,}")
    if stray:
        print(f"  NOTE {stray:,} recomputed row(s) matched a 'rediffuse' row and were NOT applied; "
              f"the recompute is defined for poses 0-4 only")
    print(f"  |new - old| on the replaced rows: median {np.median(d):.5f}  mean {d.mean():.5f}  "
          f"p90 {np.percentile(d, 90):.5f}  max {d.max():.5f}")
    for t in (1e-5, 0.001, 0.01, 0.05, 0.1):
        print(f"    moved by more than {t:<7g}: {int((d > t).sum()):>6,} ({(d > t).mean():6.2%})")
    m.to_csv(a.out, index=False, compression="gzip")
    print(f"  wrote {a.out}")
    if a.report:
        with open(a.report, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["metric", "value"])
            w.writerow(["grid_rows", len(g)])
            w.writerow(["rows_replaced", n_orig])
            w.writerow(["median_abs_change", f"{np.median(d):.6f}"])
            w.writerow(["max_abs_change", f"{d.max():.6f}"])
            w.writerow(["frac_moved_gt_0.01", f"{(d > 0.01).mean():.6f}"])
        print(f"  wrote {a.report}")


if __name__ == "__main__":
    main()
