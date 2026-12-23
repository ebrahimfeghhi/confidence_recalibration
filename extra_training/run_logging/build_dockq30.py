"""Build the ONE table: every (structure, seed, pose, interface) with its DockQ and its chain pair.

WHY THIS EXISTS. DockQ currently lives in five files with three different schemas, two naming
conventions and one source that records no chain pair at all. Every consumer therefore re-derives
the join, and each one got it wrong differently: the pair was ignored, then checked against a
roles lookup that disagreed with the plan on 1,230 rows, then refused correctly but silently
backfilled from the source that cannot be checked. Resolving the pair ONCE, here, at write time,
removes that whole class of bug -- downstream reads a column instead of rebuilding a join.

THE CHAIN PAIR IS RESOLVED AGAINST model_pair, the indices the forward code uses to index
chain_pair_iptm, because that is what produced every ipTM value these DockQ scores get compared
to. model_pair indexes the structure's SORTED model chains.

pair_status says what is known about each row, and is never collapsed into a boolean:
  verified          - the source named a chain pair and it matches model_pair.
  consistent_source - the source named no pair, but on this interface it agrees with the verified
                      records everywhere both exist, so its convention is confirmed HERE.
  untestable        - the source named no pair and there is no verified record on this interface
                      to check it against. Kept, flagged, never silently treated as verified.
  refused rows are not written at all.
"""
import argparse, collections, csv, glob, os

POSES = sorted(set(range(0, 5)) | set(range(100, 110)) | set(range(200, 215)))
TOL = 0.01


def pair_of(v):
    v = (v or "").strip()
    for sep in ("+", ",", "_", "-", " "):
        if sep in v:
            p = [x.strip() for x in v.split(sep) if x.strip()]
            if len(p) == 2:
                return frozenset(p)
    return frozenset(v) if len(v) == 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="analysis/dockq30_consolidated.csv")
    ap.add_argument("--roles", default="training/fold/chain_roles_all.csv")
    ap.add_argument("--plans", nargs="*", default=["analysis/iptm_provenance/plan_provenance_04.csv",
                                                   "analysis/cohort_flips/plan_repair.csv",
                                                   "analysis/diag200/plan_diag200.csv"])
    a = ap.parse_args()

    chains = collections.defaultdict(set)
    for r in csv.DictReader(open(a.roles)):
        chains[r["pdb"]].add(r["model_chain"])

    # (structure, interface) -> (model_pair string, frozenset of model chains)
    mp = {}
    for f in a.plans:
        if not os.path.exists(f):
            continue
        for r in csv.DictReader(open(f)):
            k = (r["structure"], r["interface"])
            if k in mp:
                continue
            v = (r.get("model_pair") or "").strip()
            if not v:
                continue
            ch = sorted(chains.get(r["structure"], ()))
            try:
                i, j = (int(t) for t in v.split())
            except ValueError:
                continue
            if max(i, j) >= len(ch):
                continue
            mp[k] = (v, frozenset((ch[i], ch[j])))
    print(f"  model_pair resolved for {len(mp):,} (structure, interface) pair(s)")

    SRC = ["training/fold/abag_all_results.csv",
           "training/fold/poses_extra/dockq_extra.csv",
           "training/fold/poses_pinned/dockq_pinned.csv",
           "training/fold/poses_pinned2/dockq_pinned.csv",
           "training/fold/pinned_all_results.csv"] + sorted(glob.glob("analysis/dockq30/dockq_*.csv"))

    ver, unver, refused = {}, {}, collections.Counter()
    pose_ok = set(POSES)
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
            print(f"  skipped (schema): {f}")
            continue
        n = 0
        for x in r:
            try:
                p, v = int(x[pc]), float(x[dc])
            except (ValueError, TypeError):
                continue
            if p not in pose_ok:
                continue
            ifc = (x[ic] or "").strip()
            k = (x[kc], str(x["seed"]), p, ifc)
            got = pair_of(x[mc]) if mc else None
            exp = mp.get((x[kc], ifc))
            if exp is not None and got is not None:
                if got == exp[1]:
                    ver.setdefault(k, (v, os.path.basename(f)))
                else:
                    refused[(x[kc], ifc)] += 1
                n += 1
                continue
            unver.setdefault(k, (v, os.path.basename(f)))
            n += 1
        print(f"  read {n:,} usable row(s) from {os.path.basename(f)}"
              f"{'' if mc else '   [NO model_chains column]'}")

    # per-interface calibration of the sources that name no pair
    ag, dis = collections.Counter(), collections.Counter()
    for k, (v, _s) in ver.items():
        if k in unver:
            g = (k[0], k[3])
            if abs(v - unver[k][0]) <= TOL:
                ag[g] += 1
            else:
                dis[g] += 1
    testable = set(ag) | set(dis)
    consistent = {g for g in testable if dis[g] == 0 and ag[g] > 0}
    print(f"\n  unlabelled-source calibration: {len(testable):,} interface(s) testable, "
          f"{len(consistent):,} consistent, {len(testable) - len(consistent):,} inconsistent")
    print(f"  refused outright (named a different pair): {sum(refused.values()):,} row(s) "
          f"across {len(refused):,} interface(s)")

    rows, stat = [], collections.Counter()
    for k in sorted(set(ver) | set(unver)):
        st, sd, p, ifc = k
        e = mp.get((st, ifc))
        if k in ver:
            v, src, status = ver[k][0], ver[k][1], "verified"
        else:
            g = (st, ifc)
            if g in consistent:
                status = "consistent_source"
            elif g in testable:
                continue            # inconsistent here: the unlabelled value is not usable
            else:
                status = "untestable"
            v, src = unver[k]
        stat[status] += 1
        rows.append(dict(structure=st, seed=sd, pose=p, interface=ifc,
                         model_pair=(e[0] if e else ""),
                         model_chains=("+".join(sorted(e[1])) if e else ""),
                         dockq=repr(v), dockq_source=src, pair_status=status))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["structure", "seed", "pose", "interface", "model_pair",
                                           "model_chains", "dockq", "dockq_source", "pair_status"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n  wrote {len(rows):,} row(s) -> {a.out}")
    for s, n in stat.most_common():
        print(f"    {s}: {n:,}")
    u = {(r['structure'], r['seed']) for r in rows}
    print(f"  {len({r['structure'] for r in rows}):,} structure(s), {len(u):,} (structure,seed) pair(s), "
          f"{len({(r['structure'], r['interface']) for r in rows}):,} interface(s)")


if __name__ == "__main__":
    main()
