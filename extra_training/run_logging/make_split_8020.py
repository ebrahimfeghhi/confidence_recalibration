#!/usr/bin/env python
"""The 80/20 COMPLEX-LEVEL split for the centred PAE experiment, written once and then fixed.

WHY A FILE AND NOT A SEED. The split is a property of the EXPERIMENT, not of a run: all three arms
train on the same 80% and the 20% is held back for a later generalisation check. A seed alone would
reproduce it only as long as nobody changes the population it is drawn from, and the population here
is "structures that actually have a 30-pose label", which grows every time the cache is extended. So
the membership is written down and the runs read the file.

COMPLEX LEVEL, which for this pool means PDB level: every blueprint (seed) and every pose of a
structure lands on the same side. Splitting by blueprint would put siblings of one complex on both
sides and the holdout would not be held out at all.

NO HOMOLOGY SPLIT -- the design says none is needed, so this is a plain random draw over complexes
and NOT a draw over the manifest's `cluster` column. The cluster id is carried through to the output
anyway, so how much homology the split happens to leak can be measured later without redoing it.
"""
import argparse
import csv
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.path.join(HERE, "training/fold/labels30_all857"),
                    help="the label directory that defines the population: a structure is eligible "
                         "if it has at least one label file here")
    ap.add_argument("--manifest", default=os.path.join(HERE, "train_val_splits/cache_train_structures_extended.csv"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "train_val_splits"))
    ap.add_argument("--tag", default="centred_pae")
    ap.add_argument("--holdout-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-blueprints", type=int, default=8,
                    help="a structure needs this many blueprints to be eligible; the centred term "
                         "draws K=8 siblings from ONE blueprint, so this is about coverage, not K")
    a = ap.parse_args()

    # THE POPULATION IS WHAT THE CACHE HOLDS, counted, not assumed. 459x15 was the figure at the
    # time of writing; it is recomputed here so a later cache extension cannot silently change the
    # split's meaning while the file still says 80%.
    # ONE DIRECTORY PER STRUCTURE, one npz per blueprint inside it -- the layout
    # phase_j_build_cache writes and run_unit reads (labels30_all857/<pdb>/free_<seed>.npz).
    per = {}
    for d in sorted(os.listdir(a.labels)):
        sub = os.path.join(a.labels, d)
        if os.path.isdir(sub):
            n = [f for f in os.listdir(sub) if f.endswith(".npz")]
            if n:
                per[d] = sorted(n)
    elig = sorted(p for p, v in per.items() if len(v) >= a.min_blueprints)
    drop = sorted(p for p, v in per.items() if len(v) < a.min_blueprints)

    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(f"{a.seed}|{a.tag}|8020".encode()).digest()[:8], "big"))
    order = list(elig)
    rng.shuffle(order)
    n_hold = int(round(len(order) * a.holdout_frac))
    hold = set(order[:n_hold])
    train = [p for p in elig if p not in hold]

    rows = {}
    with open(a.manifest) as fh:
        for r in csv.DictReader(fh):
            rows.setdefault(r["pdb"], r)
    hdr = list(next(iter(rows.values())).keys()) if rows else ["pdb"]

    os.makedirs(a.out_dir, exist_ok=True)
    paths = {}
    for name, members in (("train", train), ("holdout", sorted(hold))):
        p = os.path.join(a.out_dir, f"{a.tag}_{name}80.csv" if name == "train"
                         else f"{a.tag}_{name}20.csv")
        miss = [m for m in members if m not in rows]
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=hdr)
            w.writeheader()
            for m in members:
                if m in rows:
                    w.writerow(rows[m])
        paths[name] = (p, len(members), miss)

    # THE SPLIT ITSELF, in one file, so a run records membership rather than a seed and a promise.
    pj = os.path.join(a.out_dir, f"{a.tag}_split.csv")
    with open(pj, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pdb", "side", "n_blueprints", "cluster"])
        for p in elig:
            w.writerow([p, "holdout" if p in hold else "train", len(per[p]),
                        (rows.get(p) or {}).get("cluster", "")])

    print(f"  population: {len(per)} structure(s) with labels, {len(elig)} eligible "
          f"(>= {a.min_blueprints} blueprints), {len(drop)} dropped{(': ' + ', '.join(drop[:6])) if drop else ''}")
    print(f"  seed {a.seed} tag {a.tag}: train {len(train)} / holdout {n_hold} "
          f"({n_hold / max(1, len(elig)):.3f})")
    for name, (p, n, miss) in paths.items():
        print(f"  {name:8s} -> {os.path.relpath(p, HERE)}  {n} structure(s)"
              f"{f'  MISSING FROM MANIFEST: {len(miss)} ({miss[:4]})' if miss else ''}")
    print(f"  split    -> {os.path.relpath(pj, HERE)}")
    # CLUSTER OVERLAP, REPORTED NOT ENFORCED. The design asks for no homology split; this is the
    # number that says how much that costs, measured now rather than guessed later.
    ctr = {p: (rows.get(p) or {}).get("cluster", "") for p in elig}
    ct, ch = {ctr[p] for p in train if ctr[p]}, {ctr[p] for p in hold if ctr[p]}
    print(f"  cluster overlap: {len(ct & ch)} cluster(s) on both sides "
          f"({len(ct)} train, {len(ch)} holdout)")


if __name__ == "__main__":
    main()
