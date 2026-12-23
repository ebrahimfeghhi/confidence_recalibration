#!/usr/bin/env python
"""Add the RESOLVED interface name to each changed cohort row.

WHY THIS FILE HAS TO BE BUILT. cohort_dockq_repair.py needs `--changed` to carry a `resolved`
column -- the interface a row's name actually denotes once the copy resolver has fixed the chain
assignment -- and analysis/cohort_flips/changed.csv does not have one: it carries only the row's own
`interface`. The resolved name lives in cohort_flips.csv instead, one row per POSE rather than per
(pose, interface).

THE JOIN IS POSITIONAL, AND THAT IS NOT AN ASSUMPTION ABOUT ORDERING. cohort_flips.csv stores
`iface_static` and `iface_resolved` as `|`-separated lists written from the same arrangement in the
same pass -- '2bse_BD|2bse_CD' against '2bse_CD|2bse_BD' -- so entry k of the second is what entry k
of the first resolves to. A changed row names one of the static entries, so its resolved name is the
same-index entry of the resolved list. Matching by NAME instead would be circular: the names are
exactly what the resolver permutes.

ROWS WHOSE NAME DOES NOT MOVE ARE DROPPED, because cohort_dockq_repair refuses them by design -- a
row whose resolved name equals its own is not a changed row and its DockQ needs no recomputation.
They are counted rather than silently discarded.
"""
import argparse
import csv
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--changed", default=os.path.join(HERE, "analysis/cohort_flips/changed.csv"))
    ap.add_argument("--flips", default=os.path.join(HERE, "analysis/cohort_flips/cohort_flips.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "analysis/cohort_flips/changed_resolved.csv"))
    a = ap.parse_args()

    KEY = ("split", "structure", "seed", "root", "pose")
    fl = {}
    for r in csv.DictReader(open(a.flips)):
        k = tuple(r.get(c, "") for c in KEY)
        if k in fl:
            raise SystemExit(f"STOP: cohort_flips.csv has two rows for {k}; which arrangement "
                             f"applies would be file order")
        fl[k] = (str(r["iface_static"]).split("|"), str(r["iface_resolved"]).split("|"),
                 r.get("arrangement", ""))

    out, unmoved, nokey, ragged = [], 0, [], 0
    for r in csv.DictReader(open(a.changed)):
        k = tuple(r.get(c, "") for c in KEY)
        if k not in fl:
            nokey.append(k)
            continue
        stat, res, arr = fl[k]
        if len(stat) != len(res):
            ragged += 1
            continue
        if r["interface"] not in stat:
            nokey.append(k + (r["interface"],))
            continue
        rv = res[stat.index(r["interface"])]
        if rv == r["interface"]:
            unmoved += 1
            continue
        out.append({"split": r.get("split", ""), "structure": r["structure"], "seed": r["seed"],
                    "root": r.get("root", ""), "pose": r["pose"], "interface": r["interface"],
                    "resolved": rv, "arrangement": arr})

    if nokey:
        raise SystemExit(f"STOP: {len(nokey)} changed row(s) have no matching flip row, e.g. "
                         f"{nokey[:3]}. Writing the rest would quietly narrow the repair.")
    if ragged:
        raise SystemExit(f"STOP: {ragged} flip row(s) have static/resolved lists of different "
                         f"length; the positional join would pair the wrong names")
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "structure", "seed", "root", "pose",
                                           "interface", "resolved", "arrangement"])
        w.writeheader()
        w.writerows(out)
    print(f"  changed rows read {len(out) + unmoved}; name moves {len(out)}; "
          f"name unchanged (dropped, needs no DockQ) {unmoved}")
    print(f"  distinct poses {len({(r['structure'], r['seed'], r['pose']) for r in out})}, "
          f"structures {len({r['structure'] for r in out})}")
    print(f"  wrote {os.path.relpath(a.out, HERE)}")


if __name__ == "__main__":
    main()
