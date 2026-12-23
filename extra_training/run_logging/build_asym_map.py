"""model chain letter -> chain_pair_iptm index, per structure, read from the prediction CIF.

THE INDEX COMES FROM THE STRUCTURE, NOT FROM A PLAN. chain_pair_iptm is indexed by the order the
model's chains appear, which the CIF's label_asym_id gives directly. The hand-maintained plans
disagree with themselves on 216 of 1,088 interfaces (2bse_BD is filed as both "0 1" and "0 2"), so
resolving an index from them is a coin flip; this ordering agrees with the plans on 736 of the 741
interfaces where they ARE unambiguous (99.3%), and the 5 exceptions are exactly the interfaces
whose DockQ never matched anything, which says the plan is wrong there rather than the CIF.
"""
import argparse, csv, glob, os


def chain_order(cif):
    seen = []
    for ln in open(cif):
        if ln.startswith(("ATOM", "HETATM")):
            # label_asym_id is field 6 (1-based) of the mmCIF atom_site loop as written here
            c = ln.split()[5]
            if c not in seen:
                seen.append(c)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/asym_index_map.csv")
    ap.add_argument("--poses-root", default="training/fold/poses")
    a = ap.parse_args()
    rows, n_no = [], 0
    for d in sorted(glob.glob(os.path.join(a.poses_root, "*"))):
        st = os.path.basename(d)
        cif = sorted(glob.glob(os.path.join(d, "*", "predictions", f"{st}_sample_*.cif")))
        if not cif:
            n_no += 1
            continue
        order = chain_order(cif[0])
        for i, c in enumerate(order):
            rows.append(dict(structure=st, model_chain=c, asym_index=i,
                             n_chain=len(order), source=os.path.basename(cif[0])))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["structure", "model_chain", "asym_index",
                                           "n_chain", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"  {len({r['structure'] for r in rows}):,} structure(s), {len(rows):,} chain(s) "
          f"-> {a.out}   ({n_no:,} structure(s) had no prediction CIF)")


if __name__ == "__main__":
    main()
