"""The four cases: quality high or low, agreement high or low, and what ipTM says about each.

THE QUESTION. If ipTM read quality it would be high in cases 1 and 2 and low in 3 and 4. If it
read agreement it would be high in 1 and 3 and low in 2 and 4. The table separates those.

    case 1   high quality, high agreement    right, and the seed agrees
    case 2   high quality, low agreement     right, but the odd one out
    case 3   low quality, high agreement     wrong, and the seed agrees -- confidently wrong
    case 4   low quality, low agreement      wrong, and nothing agrees

FRACTIONS ARE COMPUTED PER INTERFACE AND THEN AVERAGED, so every target counts once. On this
cohort that changes little -- the grid is balanced at exactly 225 poses per interface -- but it is
not free: 82% of structures carry two interfaces, so pooling would weight those structures double.
--by structure averages at that level instead, for the stricter reading.

AGREEMENT IS WITHIN A SEED, against the pose's 14 siblings, NOT against all 224 other poses of the
target. The two are different quantities and the per-seed one is what the 15x15 matrices hold. A
target-level version needs the full 225x225 matrix per interface, which is about 15x the pairs.

SEVERAL CUTOFFS, because a single threshold is a choice that could carry the result. 0.23 is the
acceptable-DockQ threshold and makes the agreement axis mean the same thing as the quality axis;
the median splits the poses evenly by construction; 0.49 and 0.80 are the other conventional
readings. The picture has to survive all of them or it is an artefact of where the line was drawn.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CASES = {(True, True): "1  high quality, high agreement",
         (True, False): "2  high quality, low agreement",
         (False, True): "3  low quality,  high agreement",
         (False, False): "4  low quality,  low agreement"}


def table(d, cut, group):
    """Per-group fractions and mean ipTM for the four cases, then averaged over groups."""
    d = d.copy()
    d["hq"] = d.dockq >= 0.23
    d["ha"] = d.agreement >= cut
    d["case"] = list(zip(d.hq, d.ha))
    per = (d.groupby([group, "case"], observed=True)
           .agg(n=("iptm", "size"), iptm=("iptm", "mean")).reset_index())
    tot = per.groupby(group).n.transform("sum")
    per["frac"] = per.n / tot
    out = (per.groupby("case")
           .agg(frac=("frac", "mean"), iptm=("iptm", "mean"), groups=("frac", "size")))
    # A group with no poses in a case contributes nothing to that case's mean, which would
    # overstate the fraction; reindex over every group so absences count as zero.
    ng = d[group].nunique()
    out["frac"] = out.frac * out.groups / ng
    return out.reindex(sorted(CASES, key=lambda k: CASES[k])), ng


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--by", choices=["interface", "structure"], default="interface")
    a = ap.parse_args()

    d = pd.read_csv(a.table, usecols=["structure", "split", "interface", "seed", "pose",
                                      "dockq", "iptm", "agreement"]).dropna(
        subset=["dockq", "iptm", "agreement"])
    d["interface"] = d.split + "/" + d.interface
    med = float(d.agreement.median())
    print(f"{len(d):,} poses | {d.interface.nunique():,} interfaces | "
          f"{d.structure.nunique()} structures | averaged per {a.by}")
    print(f"quality cutoff DockQ >= 0.23 throughout; agreement median = {med:.3f}\n")

    for label, cut in (("0.23 (acceptable)", 0.23), (f"{med:.3f} (median)", med),
                       ("0.49 (medium)", 0.49), ("0.80 (high)", 0.80)):
        t, ng = table(d, cut, a.by)
        print(f"agreement cutoff {label}")
        print(f"  {'case':<34}{'fraction':>10}{'mean ipTM':>12}")
        for key in sorted(CASES, key=lambda k: CASES[k]):
            r = t.loc[[key]].iloc[0]
            f = 0.0 if np.isnan(r.frac) else r.frac
            i = float("nan") if np.isnan(r.iptm) else r.iptm
            print(f"  {CASES[key]:<34}{f:>9.1%}{i:>12.3f}")
        print()


if __name__ == "__main__":
    main()
