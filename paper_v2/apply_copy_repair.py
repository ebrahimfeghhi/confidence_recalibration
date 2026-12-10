"""Apply the copy resolver's arrangement to the cohort behind Figures 1 and 2.

WHAT MOVES AND WHY. The cohort is keyed by interface NAME. Where a structure has two chemically
identical chains, which copy's truth feeds which model chain is undetermined by sequence, so the
name can denote a different physical interface once the resolver fixes the assignment by fit
error. Measured over all 15,750 poses of the 1,050 affected blueprints: 6,913 poses flip, and
20,991 of the 244,800 cohort rows (8.57%) therefore describe a different interface than their
name says.

TWO KINDS OF REPAIR, AND THE SECOND IS NOT DONE HERE.
  relabel  15,136 rows whose resolved interface is itself a scored (structure, interface, seed,
           pose) -- DockQ and ipTM already exist and simply trade names. Applied here.
  fresh     5,855 rows over 3,883 poses whose resolved interface was never scored. DockQ is a
           CPU job (OST with the arrangement forced); ipTM needs one head-only forward per pose
           on the cached trunk. NOT applied here -- those rows are marked `repair=pending` so a
           figure built on this table can say exactly what it is still missing.

NOTHING IS DROPPED AND NOTHING IS OVERWRITTEN. Every input row appears in the output with a
`repair` column saying what happened to it, and the original dockq/iptm are kept alongside the
repaired ones. A row is never silently removed for being hard to repair: losing 3.5% of the
cohort non-randomly would bias every number computed from it.
"""
import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=os.path.join(HERE, "controlled_grid_15x15_free15.csv.gz"))
    ap.add_argument("--changed", required=True, help="changed_rows3.csv from the flip pass")
    ap.add_argument("--fresh-dockq", default="", help="forced-map DockQ for the fresh rows")
    ap.add_argument("--fresh-iptm", default="", help="head-only ipTM for the fresh rows")
    ap.add_argument("--out", default=os.path.join(HERE, "controlled_grid_15x15_free15_repaired.csv.gz"))
    a = ap.parse_args()

    g = pd.read_csv(a.grid, low_memory=False)
    ch = pd.read_csv(a.changed)
    key = ["structure", "interface", "seed", "pose"]
    if g.duplicated(key).any():
        raise SystemExit(f"STOP: the grid has {int(g.duplicated(key).sum())} duplicate key(s); "
                         f"a repair keyed on it would be ambiguous")

    g["repair"] = "unchanged"
    g["dockq_orig"] = g.dockq
    g["iptm_orig"] = g.iptm
    g["resolved_interface"] = g.interface

    ch = ch.drop_duplicates(subset=key)
    idx = g.set_index(key).index
    cm = ch.set_index(key)
    pos = idx.isin(cm.index)
    sub = cm.reindex(idx[pos])

    g.loc[pos, "resolved_interface"] = sub.resolved.to_numpy()
    rel = sub.new_dockq.notna().to_numpy()
    # THE RELABEL. Keyed by (structure, resolved interface, seed, pose) in the flip table's own
    # new_dockq/new_iptm columns, which were taken from the scored table rather than recomputed.
    gi = g.index[pos]
    g.loc[gi[rel], "dockq"] = sub.new_dockq.to_numpy()[rel]
    g.loc[gi[rel], "iptm"] = sub.new_iptm.to_numpy()[rel]
    g.loc[gi[rel], "repair"] = "relabel"
    # A PENDING ROW IS BLANKED, NOT LEFT HOLDING ITS OLD VALUE. Its name now denotes a different
    # interface, so the stored dockq and iptm describe something else; leaving them in place let
    # the promotion below read "not null" as "repaired" and relabel 5,855 stale rows as
    # recomputed. The originals are still in dockq_orig/iptm_orig, so nothing is lost.
    g.loc[gi[~rel], "repair"] = "pending"
    g.loc[gi[~rel], ["dockq", "iptm"]] = float("nan")

    for src, c in ((a.fresh_dockq, "dockq"), (a.fresh_iptm, "iptm")):
        if not src:
            continue
        f = pd.read_csv(src).drop_duplicates(subset=key)
        fm = f.set_index(key)
        hit = idx.isin(fm.index) & (g.repair == "pending").to_numpy()
        got = fm.reindex(idx[hit])
        g.loc[g.index[hit], c] = got[c].to_numpy()
        print(f"{os.path.basename(src)}: filled {c} on {int(hit.sum()):,} pending row(s)")

    # PROMOTED ONLY WHEN BOTH NUMBERS ARE ACTUALLY PRESENT, which after the blanking above can
    # only happen because a fresh source supplied them.
    full = (g.repair == "pending") & g.dockq.notna() & g.iptm.notna()
    g.loc[full, "repair"] = "recomputed"
    still = int((g.repair == "pending").sum())

    print(f"rows: {len(g):,}")
    for k, v in g.repair.value_counts().items():
        print(f"  {k:12s} {v:8,d}  ({100 * v / len(g):.2f}%)")
    moved = (g.dockq != g.dockq_orig) | (g.iptm != g.iptm_orig)
    print(f"rows whose dockq or iptm actually moved: {int(moved.sum()):,}")
    if still:
        print(f"\nINTERIM TABLE: {still:,} row(s) still awaiting the head-only ipTM pass; any "
              f"figure built on this file must be labelled interim.")
    g.to_csv(a.out, index=False, compression="gzip")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
