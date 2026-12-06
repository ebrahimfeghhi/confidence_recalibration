"""ONE table for the 459-structure target: every (structure, seed, interface, pose) once.

WHY ONE FILE. ipTM and DockQ have lived in five files with three schemas, and every consumer
re-derived the join; each got it wrong differently. This is the single place to read and the single
place to update.

THE ipTM COLUMN IS KNOWN-PROVISIONAL AND SAYS SO. iptm_status is 'fixed_cell' for every value
carried over from the existing tables, because those were read from ONE chain-pair cell per
interface while OST re-solves the chain assignment per pose. The column is here so it can be
overwritten in place once the full chain-pair matrices exist; it is NOT here to be trusted yet.

DockQ is the trustworthy column. dockq_chains records the pair OST actually matched for that pose,
recovered for poses 0-4 from the OST json and for 100-104/200-214 from the store CSVs; poses
105-109 have no record of it, which dockq_chains_known marks 0.
"""
import argparse, collections, csv, glob, os

POSES = sorted(set(range(0, 5)) | set(range(100, 110)) | set(range(200, 215)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train_val_splits/centred_pae_split.csv")
    ap.add_argument("--labels", default="training/fold/labels30_all857")
    ap.add_argument("--dockq", default="analysis/dockq30_v2.csv")
    ap.add_argument("--ost", default="analysis/ost_chain_map.csv")
    ap.add_argument("--out", default="analysis/results459.csv")
    a = ap.parse_args()

    split = {r["pdb"]: r.get("side", "") for r in csv.DictReader(open(a.split))}
    units = collections.defaultdict(set)
    for d in glob.glob(os.path.join(a.labels, "*", "free_*.npz")):
        st = d.split(os.sep)[-2]
        if st in split:
            units[st].add(os.path.basename(d)[5:-4])
    print(f"  {len(units):,} structure(s), {sum(len(v) for v in units.values()):,} (structure,seed)")

    # interfaces: every one named by any pool or any results table for these structures
    ifaces = collections.defaultdict(set)
    for f in ["training/fold/pool_centred_train80.csv", "training/fold/pool.csv",
              "training/fold/pool.contacting.csv"]:
        if not os.path.exists(f):
            continue
        r = csv.DictReader(open(f))
        if {"pdb", "chain1", "chain2"} <= set(r.fieldnames or []):
            for x in r:
                if x["pdb"] in units:
                    ifaces[x["pdb"]].add(f"{x['pdb']}_{x['chain1']}{x['chain2']}")
    for f in ["training/fold/abag_all_results.csv", "training/fold/pinned_all_results.csv"]:
        if not os.path.exists(f):
            continue
        for x in csv.DictReader(open(f)):
            if x["structure"] in units:
                ifaces[x["structure"]].add(x["interface"])
    print(f"  {sum(len(ifaces[s]) for s in units):,} interface(s) across them")

    # DockQ + the OST pair
    dq = {}
    for r in csv.DictReader(open(a.dockq)):
        dq[(r["structure"], r["seed"], int(r["pose"]), r["interface"])] = (
            r["dockq"], r["ost_chains"], int(r["chains_known"]), r["dockq_source"])
    ost = {}
    if os.path.exists(a.ost):
        for r in csv.DictReader(open(a.ost)):
            ost[(r["structure"], r["seed"], int(r["pose"]), r["interface"])] = (
                r["dockq"], r["ost_chains"], os.path.basename(r["source"]))

    # ipTM as it stands: one cell per interface, provisional
    ip = {}
    for f, pc in [("training/fold/abag_all_results.csv", "pose"),
                  ("training/fold/pinned_all_results.csv", "sample")]:
        if not os.path.exists(f):
            continue
        for x in csv.DictReader(open(f)):
            v = (x.get("iptm") or "").strip()
            if not v or v == "nan":
                continue
            try:
                p = int(x[pc])
            except (ValueError, TypeError):
                continue
            ip.setdefault((x["structure"], str(x["seed"]), p, x["interface"]),
                          (v, (x.get("iptm_mean") or "").strip(), os.path.basename(f)))

    rows, stat = [], collections.Counter()
    for st in sorted(units):
        for sd in sorted(units[st]):
            for ifc in sorted(ifaces[st]):
                for p in POSES:
                    k = (st, sd, p, ifc)
                    d = dq.get(k)
                    o = ost.get(k)
                    i = ip.get(k)
                    # OST json wins for the pair: it is the assignment OST itself recorded
                    chains = o[1] if o else (d[1] if d else "")
                    known = 1 if (o or (d and d[2])) else 0
                    dval = (d[0] if d else (o[0] if o else ""))
                    stat["dockq" if dval else "no_dockq"] += 1
                    stat["iptm" if i else "no_iptm"] += 1
                    stat["chains" if known else "no_chains"] += 1
                    rows.append(dict(
                        structure=st, seed=sd, interface=ifc, pose=p, side=split.get(st, ""),
                        dockq=dval, dockq_chains=chains, dockq_chains_known=known,
                        dockq_source=(d[3] if d else ("ost_json" if o else "")),
                        iptm=(i[0] if i else ""), iptm_mean=(i[1] if i else ""),
                        iptm_source=(i[2] if i else ""),
                        iptm_status=("fixed_cell" if i else "missing")))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "structure", "seed", "interface", "pose", "side",
            "dockq", "dockq_chains", "dockq_chains_known", "dockq_source",
            "iptm", "iptm_mean", "iptm_source", "iptm_status"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n  wrote {len(rows):,} row(s) -> {a.out}")
    for k in ("dockq", "no_dockq", "iptm", "no_iptm", "chains", "no_chains"):
        print(f"    {k}: {stat[k]:,}")


if __name__ == "__main__":
    main()
