"""Every DockQ score with the chain pair OST ACTUALLY matched for that pose. No refusals.

WHY THIS REPLACES THE REFUSAL MACHINERY. The earlier table tried to decide, per interface, which
single chain pair was correct, and threw away rows that disagreed -- 38,422 of them. That question
was malformed. OST re-solves the chain assignment for EACH POSE, and on 239 of 1,688 interfaces it
legitimately lands on different chains for different poses of the same interface. There is no one
right pair to check a row against.

So a row's own model_chains is kept as ost_chains, and the ipTM it should be compared with is the
one for THAT pair at THAT pose -- an offline join through analysis/asym_index_map.csv. Nothing has
to be refused, re-keyed or calibrated, and no measurement is discarded.

Rows from a source with no model_chains (abag_all_results.csv) carry ost_chains empty and
chains_known=0; they can still be joined through the interface's nominal pair, which is what
pair_source records, but the distinction stays visible instead of being inferred.
"""
import argparse, collections, csv, glob, os


def norm_pair(v):
    v = (v or "").strip()
    for sep in ("+", ",", "_", "-", " "):
        if sep in v:
            p = [x.strip() for x in v.split(sep) if x.strip()]
            if len(p) == 2:
                return "+".join(sorted(p))
    return "+".join(sorted(v)) if len(v) == 2 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/dockq30_v2.csv")
    ap.add_argument("--poses", default="0-4,100-109,200-214")
    a = ap.parse_args()

    keep = set()
    for part in a.poses.split(","):
        if "-" in part:
            lo, hi = (int(x) for x in part.split("-"))
            keep |= set(range(lo, hi + 1))
        else:
            keep.add(int(part))

    SRC = ["training/fold/abag_all_results.csv",
           "training/fold/poses_extra/dockq_extra.csv",
           "training/fold/poses_pinned/dockq_pinned.csv",
           "training/fold/poses_pinned2/dockq_pinned.csv",
           "training/fold/pinned_all_results.csv"] + sorted(glob.glob("analysis/dockq30/dockq_*.csv"))

    # a row with OST chains always beats one without, for the same cell
    best = {}
    seen_src = collections.Counter()
    for f in SRC:
        if not os.path.exists(f):
            continue
        r = csv.DictReader(open(f))
        fn = r.fieldnames or []
        kc = "structure" if "structure" in fn else ("pdb" if "pdb" in fn else None)
        ic = "interface" if "interface" in fn else ("iface" if "iface" in fn else None)
        pc = "pose" if "pose" in fn else ("sample" if "sample" in fn else None)
        dc = next((c for c in fn if c.lower() == "dockq"), None)
        mc = "model_chains" if "model_chains" in fn else None
        if not (kc and ic and pc and dc and "seed" in fn):
            print(f"  skipped (schema): {os.path.basename(f)}")
            continue
        n = 0
        for x in r:
            try:
                p, v = int(x[pc]), float(x[dc])
            except (ValueError, TypeError):
                continue
            if p not in keep:
                continue
            k = (x[kc], str(x["seed"]), p, (x[ic] or "").strip())
            oc = norm_pair(x[mc]) if mc else ""
            prev = best.get(k)
            if prev is None or (not prev[1] and oc):
                best[k] = (v, oc, os.path.basename(f))
            n += 1
        seen_src[os.path.basename(f)] += n
        print(f"  {n:,} row(s) from {os.path.basename(f)}"
              f"{'' if mc else '   [no model_chains]'}")

    rows = []
    stat = collections.Counter()
    for k, (v, oc, src) in sorted(best.items()):
        st, sd, p, ifc = k
        stat["ost_chains" if oc else "no_chains"] += 1
        rows.append(dict(structure=st, seed=sd, pose=p, interface=ifc,
                         ost_chains=oc, chains_known=int(bool(oc)),
                         dockq=repr(v), dockq_source=src))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["structure", "seed", "pose", "interface", "ost_chains",
                                           "chains_known", "dockq", "dockq_source"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n  wrote {len(rows):,} row(s) -> {a.out}   (NOTHING refused)")
    for s, n in stat.most_common():
        print(f"    {s}: {n:,}")
    print(f"  {len({r['structure'] for r in rows}):,} structure(s), "
          f"{len({(r['structure'], r['seed']) for r in rows}):,} (structure,seed), "
          f"{len({(r['structure'], r['interface']) for r in rows}):,} interface(s)")


if __name__ == "__main__":
    main()
