#!/usr/bin/env python
"""ONE AFILTER TABLE PER SPLIT, out of the per-case csvs.

WHY. afilter_features.py writes one csv per (pdb, antigen, batch) because that is the unit it can
resume, which leaves 996 + 85 files nobody wants to join against. This is the same consolidation
collect_deeprank_scores.py does for DeepRank: read them all, refuse to write if a pose shows up
twice under different batch tags, and emit <fold>/afilter_scores.csv.

A ROW IS A (pdb, antigen, seed, sample), NOT AN INTERFACE. AFilter, like DeepRank, scores a whole
complex, so the H-antigen and L-antigen rows of one antigen get the same numbers -- the join onto
the master has to go through antigen_model_chain, not the interface letters.
"""
import argparse
import collections
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

KEY = ("pdb", "antigen", "seed", "sample")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-dir", default=f"{ROOT}/training/fold/afilter_features")
    ap.add_argument("--out", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(os.path.dirname(a.features_dir.rstrip("/")),
                                "afilter_scores.csv")

    files = sorted(glob.glob(os.path.join(a.features_dir, "*_afilter.csv")))
    if not files:
        print(f"NO per-case csvs under {a.features_dir}")
        return 1

    rows, header, batch_of, dupes = {}, None, {}, collections.Counter()
    for f in files:
        stem = os.path.basename(f)[:-len("_afilter.csv")]
        _pair, _, batch = stem.partition("__")
        with open(f) as fh:
            rd = csv.DictReader(fh)
            if header is None:
                header = list(rd.fieldnames)
            elif list(rd.fieldnames) != header:
                print(f"REFUSING: {f} has a different header than the first file")
                return 1
            for r in rd:
                try:
                    k = (r["pdb"], r["antigen"], int(r["seed"]), int(r["sample"]))
                except (KeyError, TypeError, ValueError):
                    continue
                if k in rows and batch_of[k] != batch:
                    dupes[k] += 1
                rows[k] = r
                batch_of[k] = batch

    if dupes:
        print(f"REFUSING to write: {len(dupes)} pose(s) appear under two batch tags, e.g. "
              f"{list(dupes)[:3]}")
        return 1

    tmp = out + ".partial"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header + ["batch"])
        w.writeheader()
        for k in sorted(rows, key=lambda x: (x[0], x[1], x[2], x[3])):
            r = dict(rows[k])
            r["batch"] = batch_of[k]
            w.writerow(r)
    os.replace(tmp, out)
    print(f"{len(files)} case csv(s) -> {len(rows)} pose(s) -> {out}")

    if a.report:
        pairs = {(k[0], k[1]) for k in rows}
        no_iface = sum(1 for r in rows.values() if r.get("Ab_fa_rep", "") == "")
        samples = collections.Counter(k[3] for k in rows)
        print(f"  {len(pairs)} (pdb, antigen) pair(s), "
              f"{len({(k[0], k[1], k[2]) for k in rows})} (pair, seed) unit(s)")
        print(f"  {no_iface} pose(s) ({no_iface / len(rows):.1%}) have no residue pair within 6 A "
              f"on one side -- no antibody-antigen contact at all, so no Ab_*/Ag_* means")
        print(f"  samples: {sorted(samples)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
