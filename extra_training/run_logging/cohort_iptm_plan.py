"""How many repaired rows can REUSE a stored ipTM, and how many need a head-only forward?

ipTM AND DockQ BEHAVE DIFFERENTLY UNDER THE REPAIR, and conflating them is how the first attempt
went wrong. DockQ depends on both the reference pair and the model pair, so every changed row has
to be rescored against its own reference pair. ipTM depends ONLY on the model chain pair -- it is
read off the model's own pair representation and knows nothing about the reference -- so if the
corrected model pair already carries a stored ipTM anywhere in that pose, that value IS the
repaired value. A forward pass is needed only for model pairs nothing ever scored.

WHICH MODEL PAIR A STORED VALUE BELONGS TO, and why it differs by pose batch:
  poses 0-4      the evaluation used OST's own per-pose chain mapping
                 (phase_k_eval.ost_chain_pairs), recorded in the unit's ost_json/<k>.json.
  poses 100-109  those poses have NO ost_json record, and the records mode hard-stops without
                 one, so they can only have come through the static chain_roles mapping.
Reading one rule for both batches would mis-key 14,001 of the 20,991 changed rows.

THE REPAIRED MODEL PAIR is the inverse of the resolver's arrangement: for a reference chain whose
truth sits at deposit index d, the repaired model chain is the m with arrangement[m] == d.
"""
import argparse
import collections
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

ROLES = {"training/fold": "chain_roles_all.csv", "validation/fold": "chain_roles_all83.csv"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--changed", required=True)
    ap.add_argument("--flips", required=True)
    ap.add_argument("--grid", default=f"{os.path.dirname(ROOT)}/paper_v2/"
                                      f"controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import pandas as pd
    import phase_k_eval as PKE

    ref2dep = collections.defaultdict(dict)
    for root, rf in ROLES.items():
        p = os.path.join(ROOT, root, rf)
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                ref2dep[r["pdb"].lower()][r["ref_chain"]] = ord(r["model_chain"]) - ord("A")

    arr_by, root_by = {}, {}
    for r in csv.DictReader(open(a.flips)):
        k = (r["structure"], int(r["seed"]), int(r["pose"]))
        arr_by[k] = {int(x): int(y) for x, y in json.loads(r["arrangement"]).items()}
        root_by[r["structure"]] = r["root"]

    ch = pd.read_csv(a.changed)
    grid = pd.read_csv(a.grid, usecols=["structure", "interface", "seed", "pose", "iptm"])
    grid = grid[grid.structure.isin(set(ch.structure))]

    # ---- what model pair does each STORED row belong to?
    ost_cache = {}

    def ost_pairs(pdb, seed, pose):
        """[(iface, asym_i, asym_j)] from this pose's own OST record, or None if there is none."""
        key = (pdb, seed, pose)
        if key in ost_cache:
            return ost_cache[key]
        root = os.path.join(ROOT, root_by.get(pdb, "training/fold"))
        import glob
        hits = sorted(glob.glob(os.path.join(root, "poses", pdb, f"{int(seed)}-*")))
        got = None
        if len(hits) == 1:
            try:
                refs = PKE.pool_ref_pairs(os.path.join(root, "pool.csv")).get(pdb, [])
                got, _why = PKE.ost_chain_pairs(hits[0], pdb, int(pose), refs)
            except Exception:                                      # noqa: BLE001
                got = None
        ost_cache[key] = got
        return got

    def pair_for(pdb, iface, seed, pose):
        """-> sorted model asym pair the STORED ipTM of this row belongs to, or None."""
        if pose < 5:
            got = ost_pairs(pdb, seed, pose)
            if got:
                for ifc, i_, j_ in got:
                    if ifc == iface:
                        return tuple(sorted((int(i_), int(j_))))
                return None
            return None
        d = ref2dep.get(pdb, {})
        letters = str(iface).split("_")[-1]
        if len(letters) != 2 or any(c not in d for c in letters):
            return None
        return tuple(sorted((d[letters[0]], d[letters[1]])))

    stored = collections.defaultdict(dict)
    for r in grid.itertuples():
        mp = pair_for(r.structure, r.interface, int(r.seed), int(r.pose))
        if mp is not None:
            stored[(r.structure, int(r.seed), int(r.pose))][mp] = float(r.iptm)

    # ---- what model pair does each REPAIRED row need?
    out, cnt = [], collections.Counter()
    for r in ch.itertuples():
        k = (r.structure, int(r.seed), int(r.pose))
        arr = arr_by.get(k)
        d = ref2dep.get(r.structure, {})
        letters = str(r.interface).split("_")[-1]
        need, why = None, ""
        if arr is None:
            why = "no arrangement recorded"
        elif len(letters) != 2 or any(c not in d for c in letters):
            why = "roles table cannot name this interface's reference chains"
        else:
            inv = {v: m for m, v in arr.items()}
            try:
                need = tuple(sorted((inv[d[letters[0]]], inv[d[letters[1]]])))
            except KeyError:
                why = "the arrangement does not cover this interface's deposit positions"
        have = stored.get(k, {})
        if need is None:
            kind = "unkeyable"
        elif need in have:
            kind = "reuse"
        else:
            kind = "forward"
        cnt[kind] += 1
        out.append(dict(structure=r.structure, interface=r.interface, seed=int(r.seed),
                        pose=int(r.pose), batch="0-4" if r.pose < 5 else "100-109",
                        model_pair="" if need is None else " ".join(map(str, need)),
                        iptm="" if kind != "reuse" else f"{have[need]:.6f}",
                        kind=kind, why=why))

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    tot = sum(cnt.values())
    print(f"changed rows: {tot:,}\n")
    for k in ("reuse", "forward", "unkeyable"):
        print(f"  {k:10s} {cnt[k]:8,d}  ({100 * cnt[k] / max(tot, 1):.2f}%)")
    df = pd.DataFrame(out)
    print("\nby pose batch:")
    print(pd.crosstab(df.batch, df.kind).to_string())
    fw = df[df.kind == "forward"]
    print(f"\nforward passes actually needed (distinct structure/seed/pose): "
          f"{fw.groupby(['structure', 'seed', 'pose']).ngroups:,} "
          f"over {fw.structure.nunique()} structure(s)")
    if cnt["unkeyable"]:
        print("\nunkeyable reasons:")
        for k, v in collections.Counter(df[df.kind == "unkeyable"].why).most_common():
            print(f"  {v:6,d}  {k}")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
