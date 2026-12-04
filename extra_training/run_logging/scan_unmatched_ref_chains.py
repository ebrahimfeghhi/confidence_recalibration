"""Does every reference chain have a sequence-matching chain in the prediction?

WHY THIS IS ASKED OF ALL 542 STRUCTURES AND NOT JUST 9q5m. 9q5m's pool lists an E-H interface,
but the prediction contains no chain matching reference chain E -- OST's unforced mapping leaves E
unassigned and never reports an E-H interface at all. The cohort nonetheless carried 225 DockQ
rows for 9q5m_EH, produced by forcing a mapping OST rejects, which compare a model chain against
truth it does not correspond to. Those rows are not repairable and were never valid.

A structure in that state is not detectable from any score: the numbers look ordinary. The only
way to find the rest is to compare the sequences directly, which is what this does -- CPU only,
no scoring, no model.

THE TEST IS OST'S OWN UNFORCED MAPPING, NOT A SEQUENCE IDENTITY. A plain identity test was tried
first and FAILED on the one case this exists to catch: cov_ident normalises by the SHORTER
sequence, so 9q5m's reference chain E (81 residues) scored 1.0000 against model chain C (372
residues) -- a substring match -- and chains B, D and F all claimed model C as well, so the
answer was not even one-to-one. A reference file mismatch compounded it: training/refs/9q5m.cif
carries chains B,D,E,F,G,I while the pool and roles tables name chain H, so the sequences being
compared were not the scorer's.

OST computes chemical-equivalence groups and a one-to-one mapping against the SAME reference the
scorer uses (rescue_ost_mapping.unit_reference). A reference chain missing from that mapping has
no counterpart in the prediction, decided by the authority that does the scoring. No chain_map is
passed, so OST is free to choose.

WHAT IS REPORTED, and the distinction that matters: an unmatched reference chain is only
ACTIONABLE if a pool interface uses it. A structure may legitimately have a reference chain
nobody scores, and that costs nothing.
"""
import argparse
import collections
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

POOLS = [("training/fold/pool.csv", "training/refs", "training/fold"),
         ("validation/fold/pool.csv", "validation/refs", "validation/fold")]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--structures", default="",
                    help="comma-separated; default is every structure in the cohort grid")
    ap.add_argument("--grid", default=f"{os.path.dirname(ROOT)}/paper_v2/"
                                      f"controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--thresh", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    import pandas as pd
    if a.structures.strip():
        structs = [x.strip() for x in a.structures.split(",") if x.strip()]
    else:
        structs = sorted(pd.read_csv(a.grid, usecols=["structure"]).structure.unique())

    if a.shard < 0:
        import subprocess
        procs = []
        for i in range(a.workers):
            procs.append(subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__), "--out-dir", a.out_dir,
                 "--shard", str(i), "--workers", str(a.workers), "--thresh", str(a.thresh),
                 "--grid", a.grid] + (["--structures", a.structures] if a.structures else []),
                cwd=ROOT, stdout=open(os.path.join(a.out_dir, f"shard{i}.log"), "w"),
                stderr=subprocess.STDOUT))
        rc = [p.wait() for p in procs]
        if any(rc):
            raise SystemExit(f"STOP: shard(s) {[i for i, c in enumerate(rc) if c]} failed; "
                             f"see {a.out_dir}/shard<i>.log")
        rows = []
        for f in sorted(glob.glob(os.path.join(a.out_dir, "scan_s*.csv"))):
            rows += list(csv.DictReader(open(f)))
        out = os.path.join(a.out_dir, "unmatched_ref_chains.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        uj = [r for r in rows if str(r.get("unjudged")) == "1"]
        rows_j = [r for r in rows if str(r.get("unjudged")) != "1"]
        # THE POOL-NAMING CHECK, from the same pass: a chain a pool interface names that OST does
        # not see in the reference would mean the two use different naming schemes.
        misnamed = [r for r in rows_j
                    if r["in_pool_interface"] == "1" and r["in_reference"] == "0"]
        print(f"pool chain names absent from the scorer's reference: {len(misnamed)}  "
              f"over {len({r['structure'] for r in misnamed})} structure(s)"
              + ("  -> the pool and the scorer use the SAME naming scheme"
                 if not misnamed else ""))
        for r in misnamed[:12]:
            print(f"    {r['structure']} pool names chain {r['ref_chain']} "
                  f"({r['pool_interfaces']}) but the reference has no such chain")
        if uj:
            print(f"\nUNJUDGED (OST crashed, so the chains are unknown): {len(uj)} structure(s): "
                  + ", ".join(sorted(r["structure"] for r in uj)))
        un = [r for r in rows_j if r["matched"] == "0"]
        act = [r for r in un if r["in_pool_interface"] == "1"]
        print(f"structures scanned      : {len({r['structure'] for r in rows}):,}")
        print(f"reference chains checked: {len(rows_j):,}\n")
        print(f"\nUNMATCHED reference chains (absent from OST's own mapping): "
              f"{len(un)}  over {len({r['structure'] for r in un})} structure(s)")
        print(f"  of those, USED BY A POOL INTERFACE (actionable): {len(act)}  "
              f"over {len({r['structure'] for r in act})} structure(s)")
        for r in act:
            print(f"    {r['structure']} ref chain {r['ref_chain']}  best identity "
                  f"(in reference: {r['in_reference']}, chem group {r['chem_group'] or '-'})  "
                  f"interfaces {r['pool_interfaces']}")
        if un and not act:
            print("  (every unmatched chain is one no pool interface uses, so nothing is "
                  "affected)")
        print(f"\n-> {out}")
        return 0

    # ---- shard
    import phase_j_build_cache as BC
    import rescue_ost_mapping as RM
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "eval"))
    import ost_dockq

    pool_by, refdir_by, root_by = {}, {}, {}
    for pool, refdir, root in POOLS:
        p = os.path.join(ROOT, pool)
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            k = r["pdb"].lower()
            pool_by.setdefault(k, []).append((r["chain1"], r["chain2"]))
            refdir_by.setdefault(k, refdir)
            root_by.setdefault(k, root)

    mine = [s for i, s in enumerate(structs) if i % a.workers == a.shard]
    rows = []
    for pdb in mine:
        refp = os.path.join(ROOT, refdir_by.get(pdb, "training/refs"), f"{pdb}.cif")
        if not os.path.exists(refp):
            raise SystemExit(f"STOP: no reference for {pdb} at {refp}; the scan cannot judge it")
        root = os.path.join(ROOT, root_by.get(pdb, "training/fold"))
        units = sorted(glob.glob(os.path.join(root, "poses", pdb, "*-*")))
        model_cif, ud_used = None, None
        for ud in units:
            cf = BC.sample_cifs(ud, pdb)
            if cf:
                model_cif, ud_used = cf[0], ud
                break
        if model_cif is None:
            raise SystemExit(f"STOP: {pdb} has no sample cif under {root}/poses/{pdb}")
        ref = RM.unit_reference(ud_used, 128, refp)
        dest = os.path.join(a.out_dir, "ost", f"{pdb}.json")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not os.path.exists(dest):
            ost_dockq.invoke(model_cif, ref, dest)      # NO chain_map: OST chooses its own
        j = {}
        if os.path.exists(dest):
            try:
                j = json.load(open(dest))
            except ValueError:
                j = {}
        if not isinstance(j, dict) or j.get("status") == "FAILURE":
            # RECORDED, NOT FATAL, AND NEVER COUNTED AS CLEAN. OST crashes outright on some
            # structures (4zto: "IndexError: arrays used as indices must be of integer type"),
            # which is a defect in the scorer, not an answer about the chains. Such a structure
            # is reported as UNJUDGED so it shows up in the count instead of passing silently.
            why = str((j or {}).get("exception", "no record"))[:160]
            rows.append(dict(structure=pdb, ref_chain="", in_reference="",
                             n_model_chains="", best_model_chain="", chem_group="",
                             matched="", in_pool_interface="", pool_interfaces="",
                             unjudged=1, note=why))
            print(f"  {pdb}: UNJUDGED -- {why}", flush=True)
            continue
        cmap = j.get("chain_mapping") or {}
        groups = j.get("chem_groups") or []
        refchains = j.get("reference_chains") or sorted(
            {c for g in groups for c in g} | set(cmap))
        pairs = pool_by.get(pdb, [])
        used = collections.Counter()
        for c1, c2 in pairs:
            used[c1] += 1
            used[c2] += 1
        # EVERY REFERENCE CHAIN THE POOL NAMES IS CHECKED TOO, even one OST does not list: a pool
        # that names a chain the reference does not have is the same defect seen from the other
        # side, and silently skipping it would hide it.
        for rc in sorted(set(refchains) | set(used)):
            mc = cmap.get(rc, "")
            ifs = sorted(f"{pdb}_{c1}{c2}" for c1, c2 in pairs if rc in (c1, c2))
            rows.append(dict(structure=pdb, ref_chain=rc,
                             in_reference=int(rc in refchains),
                             n_model_chains=len(set(cmap.values())),
                             best_model_chain=mc,
                             chem_group="|".join(next((g for g in groups if rc in g), [])),
                             matched=int(bool(mc)),
                             in_pool_interface=int(used[rc] > 0),
                             pool_interfaces="|".join(ifs), unjudged=0, note=""))
        print(f"  {pdb}: {len(refchains)} ref chain(s), {len(cmap)} mapped", flush=True)

    out = os.path.join(a.out_dir, f"scan_s{a.shard}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"shard {a.shard}: {len(rows)} row(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
