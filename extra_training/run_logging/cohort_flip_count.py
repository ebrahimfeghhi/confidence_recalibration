"""How many of the paper's cohort rows does the copy resolver actually change?

THE QUESTION. Figures 1 and 2 are keyed by interface NAME. Where a structure has two chemically
identical chains, which copy's truth feeds which model chain is undetermined by sequence, so a
name can denote a different physical interface once the resolver fixes the assignment. 46,125 of
the 244,800 cohort rows (18.84%) sit in a structure with identical copies whose scored interface
touches a twin -- that is the CEILING. This script measures the actual number: a row changes only
where the lowest-fit-error arrangement is not the identity.

NOT AN UPPER BOUND DRESSED UP AS A COUNT. An earlier pass applied the twin swap mechanically to
pool interface names and concluded that 49 of 81 twin groups would need a chain pair the eval
never scored. That is what WOULD happen if every group flipped; it says nothing about whether any
does. The resolver chooses by fit error, so where the two copies sit in different environments --
7k7i's D does not contact N while E does -- the geometry itself should pick the arrangement that
matches the reference. This script reports which mappings actually occur.

WHAT IT DOES NOT DO. It does not recompute DockQ or ipTM. It records, per pose, the arrangement
chosen and whether it is the identity, so the repair job that follows knows exactly which rows it
must recompute and which reference pair each one lands on.
"""
import argparse
import collections
import csv
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
# WITHOUT THIS THE COORDINATES ARE SILENTLY NaN, and every fit error comes back equal.
os.environ.setdefault("LAYERNORM_TYPE", "openfold")

PREP = {"training/fold": ("training/prep/all857_indices.csv",
                          "training/prep/job_bioassembly", "training/prep/job_cifs"),
        "validation/fold": ("validation/prep/val83_indices.csv",
                            "validation/prep/job_bioassembly", "validation/prep/job_cifs")}
ROLES = {"training/fold": "chain_roles_all.csv", "validation/fold": "chain_roles_all83.csv"}
FIELDS = ["split", "structure", "seed", "root", "pose", "n_arr", "ambiguous", "is_identity",
          "err_chosen", "err_identity", "arrangement", "iface_static", "iface_resolved",
          "needs_unscored_pair"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blueprints", required=True, help="affected_blueprints.csv")
    ap.add_argument("--extra", default="poses_extra:100,poses_extra2:105")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--n-cand", type=int, default=15)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    bps = list(csv.DictReader(open(a.blueprints)))
    if a.shard < 0:
        # SHARDED BY STRUCTURE, not by row: a worker builds one dataset item per structure, so
        # splitting a structure across workers would rebuild it in each of them.
        bys = collections.defaultdict(list)
        for b in bps:
            bys[b["structure"]].append(b)
        order = sorted(bys, key=lambda s: -len(bys[s]))
        shards = [[] for _ in range(a.workers)]
        for i, s in enumerate(order):
            shards[i % a.workers].append(s)
        procs = []
        for i in range(a.workers):
            if not shards[i]:
                continue
            procs.append(subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__),
                 "--blueprints", a.blueprints, "--out-dir", a.out_dir,
                 "--shard", str(i), "--workers", str(a.workers),
                 "--extra", a.extra, "--n-cand", str(a.n_cand)],
                cwd=ROOT, stdout=open(os.path.join(a.out_dir, f"shard{i}.log"), "w"),
                stderr=subprocess.STDOUT))
        rc = [p.wait() for p in procs]
        print(f"{len(procs)} worker(s) finished, rc={rc}")
        if any(rc):
            bad = [i for i, c in enumerate(rc) if c]
            raise SystemExit(f"STOP: shard(s) {bad} failed; see {a.out_dir}/shard<i>.log")
        rows = []
        for f in sorted(glob.glob(os.path.join(a.out_dir, "flips_s*.csv"))):
            rows += list(csv.DictReader(open(f)))
        out = os.path.join(a.out_dir, "cohort_flips.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        nflip = sum(r["is_identity"] == "0" for r in rows)
        namb = sum(r["ambiguous"] == "1" for r in rows)
        print(f"\nposes resolved      : {len(rows):,}")
        print(f"  ambiguous (2+ arrangements) : {namb:,}")
        print(f"  arrangement FLIPPED         : {nflip:,} "
              f"({100 * nflip / max(len(rows), 1):.2f}% of poses resolved)")
        need = sorted({r["structure"] for r in rows if r["needs_unscored_pair"] == "1"})
        print(f"  flipped poses landing on a pair the eval never scored: "
              f"{sum(r['needs_unscored_pair'] == '1' for r in rows):,} "
              f"over {len(need)} structure(s){': ' + str(need[:12]) if need else ''}")
        print(f"-> {out}")
        return 0

    # ---- shard
    import numpy as np
    import pandas as pd
    import copy_resolver as CR
    import phase_j_dataset as DS
    import phase_j_build_cache as BC
    import phase_k_eval as PKE
    from cross_trunk_iptm import pose_bank
    from protenix.data.pipeline.dataset import get_datasets

    bys = collections.defaultdict(list)
    for b in bps:
        bys[b["structure"]].append(b)
    order = sorted(bys, key=lambda s: -len(bys[s]))
    mine = [s for i, s in enumerate(order) if i % a.workers == a.shard]

    built, items, pairs_c, inv_c, pool_if = {}, {}, {}, {}, {}

    def dataset_for(root):
        if root not in built:
            # ABSOLUTE, NOT RELATIVE. These paths are relative to extra_training, not to the
            # repo root, so a shard started from anywhere else read them as missing.
            ind, bio, cif = (os.path.join(ROOT, x) for x in PREP[root])
            cfg = DS.build_configs(a.crop_size, ind, bio, cif, a.msa_root, a.seq_index,
                                   a.msa_root)
            ds, _ = get_datasets(cfg, os.path.join(ROOT, "training", "prep", "dataset_errors"))
            built[root] = (ds, BC.merged_lookup(ds))
        return built[root]

    def pairs_for(root, pdb):
        if root not in pairs_c:
            pool = os.path.join(ROOT, root, "pool.csv")
            roles = os.path.join(ROOT, root, ROLES[root])
            m, _u = PKE.interface_chain_pairs(pool, roles)
            pairs_c[root] = m
            inv = collections.defaultdict(dict)
            for r in csv.DictReader(open(roles)):
                inv[r["pdb"].lower()][ord(r["model_chain"]) - ord("A")] = r["ref_chain"]
            inv_c[root] = inv
            byp = collections.defaultdict(set)
            for r in csv.DictReader(open(pool)):
                byp[r["pdb"].lower()].add("".join(sorted((r["chain1"], r["chain2"]))))
            pool_if[root] = byp
        got = pairs_c[root].get(pdb, [])
        if not got:
            raise SystemExit(f"STOP: {pdb} has no scored interface under {root}")
        return got

    rows = []
    for pdb in mine:
        for b in bys[pdb]:
            root, seed = b["root"], int(b["seed"])
            ds, byp = dataset_for(root)
            if pdb not in items:
                if pdb not in byp:
                    raise SystemExit(f"STOP: {pdb} is not in {PREP[root][0]}")
                items[pdb] = ds[byp[pdb][0]]
            feat = items[pdb]["input_feature_dict"]
            ld = items[pdb]["label_dict"]
            lc = np.asarray(ld["coordinate"], dtype=np.float64)
            lm = np.asarray(ld["coordinate_mask"]).astype(bool)
            pairs = pairs_for(root, pdb)
            inv, poolset = inv_c[root].get(pdb, {}), pool_if[root].get(pdb, set())
            espec = [f"{os.path.join(ROOT, root, rel)}:{base}" for rel, base in
                     (s.rsplit(":", 1) for s in a.extra.split(",") if s.strip())]
            bank = pose_bank(os.path.join(ROOT, root), pdb, seed, espec)
            if len(bank) != a.n_cand:
                raise SystemExit(f"STOP: {pdb}/{seed} bank holds {len(bank)} candidate(s), "
                                 f"--n-cand is {a.n_cand}")
            for sid in sorted(bank):
                res = CR.resolve(feat, lc, lm, np.asarray(bank[sid], dtype=np.float64), pairs)
                if not res.resolvable:
                    raise SystemExit(f"STOP: {pdb}/{seed} pose {sid} is unresolvable "
                                     f"({getattr(res, 'why', '')})")
                arr = {int(k): int(v) for k, v in res.arrangement.items()}
                ident = all(k == v for k, v in arr.items())
                stat, resd, unscored = [], [], 0
                for iface, ax, ay in pairs:
                    stat.append(iface)
                    try:
                        nm = f"{pdb}_{inv[arr.get(ax, ax)]}{inv[arr.get(ay, ay)]}"
                    except KeyError:
                        nm = ""
                    resd.append(nm)
                    if nm and not ident:
                        key = "".join(sorted(nm.split("_")[-1]))
                        if key not in poolset:
                            unscored = 1
                # THE IDENTITY'S ERROR IS FOUND BY SEARCHING THE ARRANGEMENTS, not by assuming
                # it is the first one. `errors` is a list parallel to copy_resolver.arrangements'
                # output; the identity does happen to come first, but relying on the iteration
                # order of itertools.product would make this number silently wrong if that order
                # ever changed.
                mid = np.asarray(feat["mol_id"]).reshape(-1)
                all_arr = CR.arrangements(res.groups, sorted(CR.chain_blocks(mid)))
                if len(all_arr) != len(res.errors):
                    raise SystemExit(f"STOP: {pdb}/{seed} pose {sid}: {len(all_arr)} arrangement(s) "
                                     f"but {len(res.errors)} error(s); they must be parallel")
                ii = [j for j, m in enumerate(all_arr)
                      if all(int(k) == int(v) for k, v in m.items())]
                if len(ii) != 1:
                    raise SystemExit(f"STOP: {pdb}/{seed} pose {sid}: {len(ii)} identity "
                                     f"arrangement(s) among {len(all_arr)}")
                ev = [e for e in res.errors if e == e]
                rows.append(dict(
                    split=b["split"], structure=pdb, seed=seed, root=root, pose=sid,
                    n_arr=len(all_arr),
                    ambiguous=int(bool(res.ambiguous)), is_identity=int(ident),
                    err_chosen=f"{min(ev):.4f}" if ev else "",
                    err_identity=f"{res.errors[ii[0]]:.4f}",
                    arrangement=json.dumps(arr), iface_static="|".join(stat),
                    iface_resolved="|".join(resd), needs_unscored_pair=unscored))
        print(f"  {pdb}: {len(bys[pdb])} blueprint(s) done", flush=True)

    out = os.path.join(a.out_dir, f"flips_s{a.shard}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"shard {a.shard}: {len(rows)} pose row(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
