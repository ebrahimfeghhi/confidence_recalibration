#!/usr/bin/env python
"""WHAT SELECTION LOSES WHEN THE POSE IS TAKEN AWAY FROM THE CONFIDENCE HEAD.

THE ASYMMETRY THAT SHAPES THIS. run_logging/poseblind_iptm.py zeroes the only pathway the pose has
into the confidence head, so its ipTM is one number per (interface, seed) and is IDENTICAL for
every pose of that seed. A pose-blind selector therefore cannot rank within a seed at all -- there
it is a coin flip by construction, and no measurement is needed to say so. What it can still do is
rank SEEDS, which is where ipTM's within-interface variance actually lives (97% between seeds,
2.7% among a seed's samples). So the question this answers is not "can it pick the pose" but "how
much of the achieved selection was the pose doing, and how much the trunk alone".

THREE SELECTORS ON THE SAME POOL, per interface:
  pose-aware   argmax ipTM over every (seed, pose), scored by that pose's DockQ. What deploys.
  pose-blind   argmax iptm_blind over SEEDS, then a pose at random inside the winning seed. Its
               EXPECTED DockQ is the mean DockQ of that seed's poses, which is what is reported --
               the expectation, not one draw, so the number carries no tie-break luck.
  oracle       max DockQ over the pool. The ceiling both are chasing.
  random seed  mean DockQ over the whole pool, i.e. what picking a seed uniformly would give.
               Without it, a pose-blind score near the pose-aware one could just mean the pool is
               flat, and the comparison would say nothing about the trunk.

THE POOL IS RESTRICTED TO SEEDS THAT HAVE A BLIND SCORE and shared by all four selectors. The
pose-blind pass runs over hours and its csv grows, so a run against a partial file must not hand
the pose-aware selector seeds the blind selector has not been given; both would then be scored on
different pools and the gap would be an artefact of how far the pass had got.

Reads only. --master and --blind default to the training fold; pass the validation pair for val83.
"""
import argparse
import collections
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default=f"{ROOT}/training/fold/abag_all_results.csv")
    ap.add_argument("--blind", default=f"{ROOT}/training/fold/poseblind_iptm.csv")
    ap.add_argument("--split", default="train")
    ap.add_argument("--pose-sets", default="orig,regen",
                    help="which pose sets to pool; the 15-pose pool is both")
    ap.add_argument("--blind-col", default="iptm_blind", choices=["iptm_blind",
                                                                 "iptm_mean_blind"])
    ap.add_argument("--iptm-col", default="iptm", choices=["iptm", "iptm_mean"])
    a = ap.parse_args()

    import numpy as np
    from scipy import stats as sps

    blind = {}
    with open(a.blind) as fh:
        for r in csv.DictReader(fh):
            try:
                blind[(r["iface"], int(r["seed"]))] = float(r[a.blind_col])
            except (KeyError, TypeError, ValueError):
                continue

    keep_sets = {x.strip() for x in a.pose_sets.split(",") if x.strip()}
    pool = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(a.master) as fh:
        for r in csv.DictReader(fh):
            if r["dataset"] != "sabdab" or r["split"] != a.split:
                continue
            if r["pose_set"] not in keep_sets:
                continue
            key = (r["interface"], int(r["seed"]))
            if key not in blind:
                continue
            try:
                pool[r["interface"]][int(r["seed"])].append(
                    (float(r["dockq"]), float(r[a.iptm_col])))
            except (KeyError, TypeError, ValueError):
                continue

    rows = []
    for iface, seeds in pool.items():
        if len(seeds) < 2:
            continue                      # nothing to choose between
        flat = [(dq, ip, sd) for sd, v in seeds.items() for dq, ip in v]
        aware = max(flat, key=lambda t: t[1])[0]
        best_sd = max(seeds, key=lambda sd: blind[(iface, sd)])
        bl = float(np.mean([dq for dq, _ in seeds[best_sd]]))
        rows.append((iface, aware, bl,
                     max(dq for dq, _, _ in flat),
                     float(np.mean([dq for dq, _, _ in flat])),
                     len(seeds), len(flat)))

    if not rows:
        print("no interface has two scored seeds yet")
        return

    aw = np.array([r[1] for r in rows])
    bn = np.array([r[2] for r in rows])
    orc = np.array([r[3] for r in rows])
    rnd = np.array([r[4] for r in rows])
    nseed = np.array([r[5] for r in rows])
    npose = np.array([r[6] for r in rows])

    print(f"{len(rows)} interface(s) with >=2 blind-scored seeds, "
          f"{nseed.sum()} seed(s), {npose.sum()} pose(s)   "
          f"median {np.median(nseed):.0f} seeds and {np.median(npose):.0f} poses per interface")
    print(f"pose sets {sorted(keep_sets)}   pose-aware column {a.iptm_col}   "
          f"blind column {a.blind_col}")
    print()
    print(f"{'selector':<26}{'mean DockQ':>11}{'Success@0.49':>14}")
    for name, v in (("oracle (max DockQ)", orc),
                    ("pose-aware ipTM", aw),
                    ("pose-blind ipTM (E)", bn),
                    ("random seed (pool mean)", rnd)):
        print(f"{name:<26}{v.mean():11.4f}{(v >= 0.49).mean():14.4f}")
    print()
    for name, x, y in (("pose-aware - pose-blind", aw, bn),
                       ("pose-blind - random seed", bn, rnd),
                       ("oracle - pose-aware", orc, aw)):
        d = x - y
        t = sps.ttest_rel(x, y)
        print(f"{name:<26}{d.mean():+.4f}  t {t.statistic:+6.2f}  p {t.pvalue:.2e}  "
              f"better on {(d > 0).sum()}/{len(d)}")
    print()
    # HOW MUCH OF THE ACHIEVED SELECTION SURVIVES, as a fraction of what pose-aware ipTM gains
    # over picking a seed at random. 1.0 would mean the pose contributed nothing to selection.
    num, den = bn.mean() - rnd.mean(), aw.mean() - rnd.mean()
    print(f"pose-aware gain over random  {den:+.4f}")
    print(f"pose-blind gain over random  {num:+.4f}"
          + (f"   = {num / den:.1%} of it" if abs(den) > 1e-9 else ""))


if __name__ == "__main__":
    main()
