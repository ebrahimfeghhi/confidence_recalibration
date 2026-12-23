#!/usr/bin/env python
"""Build the three inputs apply_copy_repair.py needs, against the PROVENANCE-CORRECTED cohort.

ORDER MATTERS AND THIS IS WHY. The copy repair has two halves. A `relabel` row takes the dockq and
iptm of its resolved interface from a row that is itself in the cohort; a `pending` row's resolved
interface was never scored, so it needs fresh numbers. If the relabel half reads its values from the
ORIGINAL grid, it hands poses 0-4 their pre-recompute ipTM and quietly undoes the provenance fix on
exactly the rows the resolver touches. So new_iptm/new_dockq are looked up in the corrected grid --
a self-join on (structure, resolved_interface, seed, pose) -- not in the grid as first written.

THE FRESH ipTM IS NOT ONE FILE. plan_repair.csv settles every changed row: 20,200 rows it marks
`reuse`, carrying the value inline, and 3,530 it marks `forward`, which were computed as a head-only
pass into repair_card{4,7}.csv. Both are keyed by the row's OWN interface -- the plan answers "what
should THIS row read", not "what is the resolved pair worth" -- which is the join that makes all
5,855 pending rows come out covered where joining on the resolved name finds almost none.
"""
import argparse
import csv
import os

import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
KEY = ["structure", "interface", "seed", "pose"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=os.path.join(HERE, "controlled_grid_15x15_free15_prov.csv.gz"))
    ap.add_argument("--changed", default=os.path.join(
        ROOT, "extra_training/analysis/cohort_flips/changed_resolved.csv"))
    ap.add_argument("--plan", default=os.path.join(
        ROOT, "extra_training/analysis/cohort_flips/plan_repair.csv"))
    ap.add_argument("--forward", default=os.path.join(
        ROOT, "extra_training/analysis/iptm_provenance/repair_card*.csv"))
    ap.add_argument("--dockq", default=os.path.join(
        ROOT, "extra_training/analysis/cohort_dockq_repair/cohort_dockq_repair.csv"))
    ap.add_argument("--out-dir", default=HERE)
    a = ap.parse_args()

    g = pd.read_csv(a.grid, low_memory=False)
    for c in KEY:
        g[c] = g[c].astype(str)
    sc = g.set_index(KEY)[["dockq", "iptm"]]

    ch = pd.read_csv(a.changed)
    for c in KEY:
        ch[c] = ch[c].astype(str)
    ch["resolved"] = ch["resolved"].astype(str)
    look = pd.MultiIndex.from_arrays(
        [ch.structure, ch.resolved, ch.seed, ch.pose])
    hit = sc.reindex(look)
    ch["new_dockq"] = hit["dockq"].to_numpy()
    ch["new_iptm"] = hit["iptm"].to_numpy()
    n_rel = int(ch["new_dockq"].notna().sum())
    p1 = os.path.join(a.out_dir, "changed_rows_prov.csv")
    ch[KEY + ["resolved", "new_dockq", "new_iptm"]].to_csv(p1, index=False)
    print(f"  changed rows {len(ch):,}: resolved pair already scored (relabel) {n_rel:,}; "
          f"never scored (pending) {len(ch) - n_rel:,}")

    # fresh ipTM: the plan's own reuse values, then the forwarded pass overriding them
    pl = pd.read_csv(a.plan)
    for c in KEY:
        pl[c] = pl[c].astype(str)
    fi = pl[pl.kind == "reuse"][KEY + ["iptm"]].dropna(subset=["iptm"])
    import glob
    fw = [pd.read_csv(f) for f in sorted(glob.glob(a.forward))]
    if fw:
        fw = pd.concat(fw, ignore_index=True)
        for c in KEY:
            fw[c] = fw[c].astype(str)
        fi = pd.concat([fi[~fi.set_index(KEY).index.isin(fw.set_index(KEY).index)],
                        fw[KEY + ["iptm"]]], ignore_index=True)
    p2 = os.path.join(a.out_dir, "fresh_iptm.csv")
    fi.drop_duplicates(subset=KEY).to_csv(p2, index=False)
    print(f"  fresh ipTM rows {len(fi):,} (reuse + forwarded)")

    dq = pd.read_csv(a.dockq)
    for c in KEY:
        dq[c] = dq[c].astype(str)
    dq = dq[["structure", "interface", "seed", "pose", "dockq"]].dropna(subset=["dockq"])
    p3 = os.path.join(a.out_dir, "fresh_dockq.csv")
    dq.drop_duplicates(subset=KEY).to_csv(p3, index=False)
    print(f"  fresh DockQ rows {len(dq):,}")
    for p in (p1, p2, p3):
        print(f"  wrote {os.path.basename(p)}")


if __name__ == "__main__":
    main()
