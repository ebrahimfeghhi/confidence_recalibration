"""Per-pose chain mapping and DockQ straight out of OST's own JSON. Nothing is recomputed.

OST SOLVED THIS ALREADY. To produce a DockQ at all it had to assign model chains to reference
chains, and it wrote that assignment next to the score: dockq_interfaces gives
[ref1, ref2, model1, model2] per scored interface, dockq[] the matching values, and chain_mapping
the whole reference->model map. The summary CSVs for the original poses dropped those columns,
which is the only reason the chain pair looked unknown for 1,990 cells of the diagnostic cohort --
the information was on disk the whole time.

This is per POSE, which is the point: OST re-solves the assignment for each pose, so a fixed pair
per interface is wrong by construction wherever the chains are similar enough to swap.
"""
import argparse, csv, glob, json, os, sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="training/fold/poses")
    ap.add_argument("--out", default="analysis/ost_chain_map.csv")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.root, "*", "*", "ost_json", "*.json")))
    if a.limit:
        files = files[:a.limit]
    print(f"  {len(files):,} OST json file(s) under {a.root}", flush=True)

    rows, n_bad, n_if = [], 0, 0
    for n, f in enumerate(files, 1):
        parts = f.split(os.sep)
        try:
            st = parts[-4]
            seed_dir = parts[-3]
            pose = int(os.path.basename(f)[:-5])
        except (IndexError, ValueError):
            n_bad += 1
            continue
        seed = seed_dir.split("-", 1)[0]
        try:
            d = json.load(open(f))
        except Exception:
            n_bad += 1
            continue
        ifs = d.get("dockq_interfaces") or []
        dqs = d.get("dockq") or []
        if len(ifs) != len(dqs):
            # LENGTHS MUST AGREE or the pairing of interface to score is a guess; skipped and
            # counted rather than zipped to the shorter one.
            n_bad += 1
            continue
        for entry, v in zip(ifs, dqs):
            if not isinstance(entry, (list, tuple)) or len(entry) != 4:
                continue
            r1, r2, m1, m2 = (str(x) for x in entry)
            rows.append(dict(structure=st, seed=seed, pose=pose,
                             interface=f"{st}_{min(r1, r2)}{max(r1, r2)}",
                             ref_chains="+".join(sorted((r1, r2))),
                             ost_chains="+".join(sorted((m1, m2))),
                             dockq=repr(float(v)) if v is not None else "",
                             source=os.path.relpath(f)))
            n_if += 1
        if n % 10000 == 0:
            print(f"    {n:,}/{len(files):,} file(s), {n_if:,} interface row(s)", flush=True)

    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["structure", "seed", "pose", "interface", "ref_chains",
                                           "ost_chains", "dockq", "source"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n  wrote {len(rows):,} row(s) -> {a.out}   ({n_bad:,} file(s) unusable)")
    print(f"  {len({r['structure'] for r in rows}):,} structure(s), "
          f"{len({(r['structure'], r['seed']) for r in rows}):,} (structure,seed), "
          f"{len({(r['structure'], r['interface']) for r in rows}):,} interface(s), "
          f"poses {min(int(r['pose']) for r in rows)}-{max(int(r['pose']) for r in rows)}")


if __name__ == "__main__":
    main()
