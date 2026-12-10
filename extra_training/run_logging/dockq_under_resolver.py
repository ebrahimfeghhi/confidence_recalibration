"""Recompute DockQ under the arrangement the copy resolver chose, for the poses it changed.

WHY. The true table and DockQ must describe the SAME arrangement of identical copies, which is
the point of the resolver. The stored DockQ was measured under whichever arrangement OST chose,
so joining it against a rebuilt true table can compare two different physical interfaces: on
2vyr/500000 the resolved table for the interface the static join calls CG correlates 0.9938 with
the DockQ recorded for BG, and only 0.2551 with the DockQ recorded for CG. That is not a
disagreement about quality, it is the two sides naming the copies differently.

So DockQ is recomputed here with OST's chain mapping FORCED to the resolver's arrangement, via
ost_dockq.invoke -- which has no auto-mapper fallback, so the forced map is certainly the one
used. Only the poses the resolver actually moved need this; the rest are unchanged by
construction and their stored DockQ still applies.

7k7i_DN IS EXCLUDED. It is in the requested pool but was dropped at pool build with
"no_contact: nearest heavy atoms 14.66 A apart", so the reference has no such interface and OST
emits none under either arrangement. It has no DockQ and cannot have one.

NOTHING IS OVERWRITTEN. Output is a new CSV; the stored per-pose records are untouched.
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
os.environ.setdefault("LAYERNORM_TYPE", "openfold")
EXCLUDE = {"7k7i_DN"}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default="analysis/labels_resolved_report.csv",
                    help="the rebuild's report; only units with poses_rearranged>0 are rescored")
    ap.add_argument("--fold", default="training/fold,validation/fold")
    ap.add_argument("--cache-suffix", default="15")
    ap.add_argument("--pool-csv", default=f"{ROOT}/training/fold/pool.csv,"
                                          f"{ROOT}/validation/fold/pool.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv,"
                                       f"{ROOT}/validation/fold/chain_roles_all83.csv")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--scratch", default="/tmp/claude-1004/-home-ebrahim-confidence-"
                                         "recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/"
                                         "scratchpad/dockq_resolved")
    ap.add_argument("--out", default="analysis/dockq_under_resolver.csv")
    a = ap.parse_args()

    import numpy as np
    import pandas as pd
    import copy_resolver as CR
    import phase_j_dataset as DS
    import phase_j_build_cache as BC
    import phase_k_eval as PKE
    import rescue_ost_mapping as RM
    from protenix.data.pipeline.dataset import get_datasets
    sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "eval"))
    import ost_dockq

    units = [r for r in csv.DictReader(open(a.report)) if int(r["poses_rearranged"]) > 0]
    if not units:
        raise SystemExit("STOP: no unit in the report had any pose rearranged; nothing to do")
    print(f"units to rescore: {[(u['pdb'], u['seed']) for u in units]}", flush=True)

    roots = [x.strip() for x in a.fold.split(",") if x.strip()]
    PREP = [("training/prep/all857_indices.csv", "training/prep/job_bioassembly",
             "training/prep/job_cifs"),
            ("validation/prep/val83_indices.csv", "validation/prep/job_bioassembly",
             "validation/prep/job_cifs")]
    idxp = {k: (set(pd.read_csv(p[0])["pdb_id"].astype(str).str.lower())
                if os.path.exists(p[0]) else set()) for k, p in enumerate(PREP)}
    built = {}

    def prep_for(pdb):
        hits = [k for k in idxp if pdb in idxp[k]]
        if len(hits) != 1:
            raise SystemExit(f"STOP: {pdb} is in {len(hits)} prep index(es)")
        k = hits[0]
        if k not in built:
            ind, bio, cif = PREP[k]
            cfg = DS.build_configs(a.crop_size, ind, bio, cif, a.msa_root, a.seq_index,
                                   a.msa_root)
            ds, _ = get_datasets(cfg, os.path.join(ROOT, "training", "prep", "dataset_errors"))
            built[k] = (ds, BC.merged_lookup(ds))
            print(f"  dataset built for {ind}", flush=True)
        return built[k]

    ref_to_chain = collections.defaultdict(dict)
    for rf in [x.strip() for x in a.roles.split(",") if x.strip()]:
        if os.path.exists(rf):
            for r in csv.DictReader(open(rf)):
                ref_to_chain[r["pdb"].lower()][r["ref_chain"]] = ord(r["model_chain"]) - ord("A")

    os.makedirs(a.scratch, exist_ok=True)
    rows, items = [], {}
    for u in units:
        pdb, sd = u["pdb"], int(u["seed"])
        ds, byp = prep_for(pdb)
        if pdb not in items:
            items[pdb] = ds[byp[pdb][0]]
        feat = items[pdb]["input_feature_dict"]
        pairs = []
        for pool_i, roles_i in zip([x.strip() for x in a.pool_csv.split(",") if x.strip()],
                                   [x.strip() for x in a.roles.split(",") if x.strip()]):
            m, _ = PKE.interface_chain_pairs(pool_i, roles_i)
            pairs += m.get(pdb, [])
        root = next((r for r in roots if os.path.exists(
            os.path.join(r, f"labels{a.cache_suffix}", pdb, f"free_{sd}.npz"))), None)
        lb = np.load(os.path.join(root, f"labels{a.cache_suffix}", pdb, f"free_{sd}.npz"),
                     allow_pickle=True)
        tr = np.load(os.path.join(root, f"trunks{a.cache_suffix}", pdb, f"free_{sd}.npz"),
                     allow_pickle=True)
        lc = np.asarray(lb["label_coordinate"], float)
        lm = np.asarray(lb["label_coordinate_mask"]).astype(bool)
        hits = sorted(glob.glob(os.path.join(root, "poses", pdb, f"{int(sd)}-*")))
        if len(hits) != 1:
            raise SystemExit(f"STOP: {pdb}/{sd} resolves to {len(hits)} pose directory(ies)")
        ud = hits[0]
        # sample_cifs returns a LIST in k order, and a unit's predictions directory holds only
        # its ORIGINAL candidates -- poses 100-109 were regenerated as coordinate npz files with
        # no cif of their own, so indexing that list by sample id runs off the end. The extras get
        # a cif built the way dockq_poses_extra already builds them: copy one of the unit's own
        # cifs as a template and substitute the coordinates in file order, which
        # phase_j_build_cache.cif_coords documents as the same order the cache stores.
        import dockq_poses_extra as DPE
        _lst = BC.sample_cifs(ud, pdb)
        cifs = {}
        for _f in _lst:
            cifs[int(_f.split("sample_")[-1].split(".")[0])] = _f
        if not cifs:
            raise SystemExit(f"STOP: {pdb}/{sd} has no sample cif to use as a template")
        _tmpl = cifs[sorted(cifs)[0]]
        ref = RM.unit_reference(ud, 128, os.path.join(ROOT, "training", "refs", f"{pdb}.cif"))
        for p in range(int(lb["n_pose"])):
            samp = int(lb["sample_index"][p])
            res = CR.resolve(feat, lc[p], lm[p], np.asarray(tr["ci_coordinate"][p], float),
                             pairs)
            cmap = CR.forced_chain_map(res.arrangement, ref_to_chain.get(pdb, {}))
            if cmap is None:
                raise SystemExit(f"STOP: cannot build a forced chain map for {pdb}/{sd} "
                                 f"pose {samp}")
            model_cif = cifs.get(samp)
            if model_cif is None:
                model_cif = os.path.join(a.scratch, f"{pdb}_{sd}_sample_{samp}.cif")
                if not os.path.exists(model_cif):
                    DPE.substitute(_tmpl, np.asarray(tr["ci_coordinate"][p], float), model_cif)
            dest = os.path.join(a.scratch, f"{pdb}_{sd}_{samp}_{'_'.join(cmap)}.json")
            if not ost_dockq.invoke(model_cif, ref, dest, chain_map=cmap):
                raise SystemExit(f"STOP: the scorer failed on {pdb}/{sd} pose {samp} with "
                                 f"forced map {cmap}")
            parsed = ost_dockq.parse(dest)
            for key, v in (parsed or {}).items():
                c1, _, c2 = str(key).partition(",")
                iface = f"{pdb}_{c1}{c2}"
                if iface in EXCLUDE or f"{pdb}_{c2}{c1}" in EXCLUDE:
                    continue
                d = v.get("dockq") if isinstance(v, dict) else None
                if d is None:
                    continue
                rows.append(dict(pdb=pdb, seed=sd, sample=samp, iface=iface,
                                 ref_chains=f"{c1},{c2}", dockq=float(d),
                                 forced_map=" ".join(cmap),
                                 arrangement=json.dumps({str(k): vv for k, vv
                                                         in sorted(res.arrangement.items())})))
        print(f"  {pdb}/{sd}: {len([r for r in rows if r['pdb'] == pdb and r['seed'] == sd])} "
              f"interface-pose row(s)", flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nexcluded throughout: {sorted(EXCLUDE)} (no contact in the reference, no DockQ "
          f"exists)")
    print(f"rows: {len(rows)}  -> {a.out}")


if __name__ == "__main__":
    main()
