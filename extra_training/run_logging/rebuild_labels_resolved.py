"""Rebuild cached labels with the copy arrangement chosen per pose by phases/copy_resolver.py.

WHAT CHANGES AND WHAT DOES NOT. Only `label_coordinate` and `label_coordinate_mask` are rewritten,
and only where the resolver picks a non-identity arrangement. Every other array in the npz --
every lf_* loss feature, the sample index, the fingerprint, the pose count -- is copied through
byte-for-byte. The trunks are not touched at all: the prediction side of the cache is unaffected
by which copy of the truth a model chain is compared against.

WRITTEN TO A NEW PATH, NOTHING DELETED. Output goes to labels<suffix>_resolved beside the
original. The originals stay exactly where they are, so every existing result remains
reproducible and the two can be compared directly. Removing them is a separate decision that
needs explicit per-path approval.

THE CONTROL. A unit with no interchangeable copies must come out byte-identical to its input.
That is asserted per unit, not sampled: if a rebuild perturbs a structure that had no ambiguity
to resolve, something is wrong with the resolver or with this script, and the numbers from the
affected ones cannot be trusted either. On the overfit set 8 of 10 structures are in this class.

WHY THE SCORED PAIRS COME FROM THE STATIC JOIN HERE. The fit error is measured over the atoms of
the scored MODEL chain pairs, and that SET of model chain pairs is the same under either
arrangement -- the arrangement only relabels which reference chain each model chain is. So the
static join is used purely to select which atoms to measure, which is a chain-identity use and
not an arrangement decision. The arrangement itself is always the resolver's, per pose.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed-manifest", required=True)
    ap.add_argument("--fold", default="training/fold,validation/fold")
    ap.add_argument("--cache-suffix", default="15")
    ap.add_argument("--out-suffix", default="",
                    help="defaults to <cache-suffix>_resolved")
    ap.add_argument("--pool-csv", default=f"{ROOT}/training/fold/pool.csv,"
                                          f"{ROOT}/validation/fold/pool.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv,"
                                       f"{ROOT}/validation/fold/chain_roles_all83.csv")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--report", default="analysis/labels_resolved_report.csv")
    ap.add_argument("--scratch", default="/tmp/claude-1004/-home-ebrahim-confidence-"
                                         "recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/"
                                         "scratchpad",
                    help="where forced-mapping scorer output goes; never inside a pose dir")
    ap.add_argument("--dry", action="store_true", help="resolve and report, write nothing")
    a = ap.parse_args()
    out_suffix = a.out_suffix or f"{a.cache_suffix}_resolved"

    import numpy as np
    import pandas as pd
    import copy_resolver as CR
    import phase_j_dataset as DS
    import phase_j_build_cache as BC
    import phase_k_eval as PKE
    from protenix.data.pipeline.dataset import get_datasets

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

    want = {}
    for r in csv.DictReader(open(a.seed_manifest)):
        want[r["pdb"].lower()] = [int(x) for x in str(r["seeds"]).replace(",", " ").split()]

    rows, items = [], {}
    for pdb, seeds in sorted(want.items()):
        ds, byp = prep_for(pdb)
        if pdb not in items:
            items[pdb] = ds[byp[pdb][0]]
        feat = items[pdb]["input_feature_dict"]
        pairs = []
        for pool_i, roles_i in zip([x.strip() for x in a.pool_csv.split(",") if x.strip()],
                                   [x.strip() for x in a.roles.split(",") if x.strip()]):
            m, _u = PKE.interface_chain_pairs(pool_i, roles_i)
            pairs += m.get(pdb, [])
        if not pairs:
            raise SystemExit(f"STOP: no scored interface for {pdb} in {a.pool_csv}")
        # The same interfaces in REFERENCE chain letters, for filtering the scorer's output to
        # this study's pairs rather than every contacting pair OST happens to report.
        ref_pairs = []
        for pool_i in [x.strip() for x in a.pool_csv.split(",") if x.strip()]:
            ref_pairs += PKE.pool_ref_pairs(pool_i).get(pdb, [])
        for sd in seeds:
            root = next((r for r in roots if os.path.exists(
                os.path.join(r, f"labels{a.cache_suffix}", pdb, f"free_{sd}.npz"))), None)
            if root is None:
                raise SystemExit(f"STOP: no labels{a.cache_suffix} for {pdb}/{sd} under {roots}")
            lp = os.path.join(root, f"labels{a.cache_suffix}", pdb, f"free_{sd}.npz")
            tp = os.path.join(root, f"trunks{a.cache_suffix}", pdb, f"free_{sd}.npz")
            if not os.path.exists(tp):
                raise SystemExit(f"STOP: {lp} has no matching trunk at {tp}")
            lb = dict(np.load(lp, allow_pickle=True))
            tr = np.load(tp, allow_pickle=True)
            lc = np.asarray(lb["label_coordinate"], float)
            lm = np.asarray(lb["label_coordinate_mask"])
            n = int(lb["n_pose"])
            ud = None
            hits = sorted(glob.glob(os.path.join(root, "poses", pdb, f"{int(sd)}-*")))
            if len(hits) == 1:
                ud = hits[0]
            new_c = np.array(lc, copy=True)
            new_m = np.array(lm, copy=True)
            changed, verdicts = 0, collections.Counter()
            for p in range(n):
                samp = int(lb["sample_index"][p])
                pose = np.asarray(tr["ci_coordinate"][p], float)
                res = CR.resolve(feat, lc[p], lm[p].astype(bool), pose, pairs)
                if not res.resolvable:
                    raise SystemExit(f"STOP: {pdb}/{sd} pose {samp} is unresolvable "
                                     f"({res.why}); a hard error by the agreed rule")
                if not res.is_identity:
                    changed += 1
                new_c[p] = res.coord
                new_m[p] = res.mask.astype(lm.dtype)
                cm = None
                if ud:
                    f = os.path.join(ud, "ost_json", f"{samp}.json")
                    if os.path.exists(f):
                        cm = json.load(open(f)).get("chain_mapping")
                oa = CR.ost_arrangement(cm, ref_to_chain.get(pdb, {}))
                # DockQ IS FETCHED ONLY ON A DISAGREEMENT. Without it the severity rule cannot be
                # applied and every disagreement escalates to a hard error -- which is exactly
                # what an empty map did on the first run of this script.
                dq = {}
                if res.ambiguous and oa is not None and oa != res.arrangement and ud:
                    allowed = {frozenset((c1, c2)) for _i, c1, c2 in ref_pairs}
                    dq = CR.dockq_for_arrangements(pdb, ud, samp, [res.arrangement, oa],
                                                   ref_to_chain.get(pdb, {}), a.scratch,
                                                   allowed, repo_root=ROOT)
                    print(f"    {pdb}/{sd} pose {samp}: DockQ by arrangement {dq}", flush=True)
                lvl, detail = CR.verdict(res, oa, dq)
                if lvl in ("logged", "error"):
                    print(f"    {pdb}/{sd} pose {samp}: {lvl} -- {detail}", flush=True)
                verdicts[lvl] += 1
            amb = len(CR.identical_groups(np.asarray(feat["mol_id"]).reshape(-1),
                                          feat["ref_element"], feat["mol_atom_index"])) > 0
            moved = float(np.abs(new_c - lc).max())
            # THE CONTROL, per unit and not sampled.
            if not amb and moved != 0.0:
                raise SystemExit(f"STOP: {pdb}/{sd} has no interchangeable copies yet the rebuilt "
                                 f"label differs by up to {moved:.4f} A. A unit with nothing to "
                                 f"resolve must come out identical.")
            dest = os.path.join(root, f"labels{out_suffix}", pdb, f"free_{sd}.npz")
            if not a.dry:
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                lb["label_coordinate"] = new_c.astype(np.float32)
                lb["label_coordinate_mask"] = new_m
                # THE TEMP NAME MUST END IN .npz. np.savez APPENDS the extension when the
                # given name lacks it, so "<dest>.tmp" is written as "<dest>.tmp.npz" and the
                # rename then fails on a path that was never created. Writing to a temp and
                # renaming is kept because it makes the publish atomic: a reader never sees a
                # half-written label.
                tmp = dest + ".tmp.npz"
                np.savez(tmp, **lb)
                os.replace(tmp, dest)
            rows.append(dict(pdb=pdb, seed=int(sd), n_pose=n, ambiguous=int(amb),
                             poses_rearranged=changed, max_coord_shift=round(moved, 4),
                             agree=verdicts["agree"], logged=verdicts["logged"],
                             no_record=verdicts["no_record"], error=verdicts["error"],
                             dest="" if a.dry else dest))
            print(f"  {pdb}/{sd}: ambiguous={int(amb)} rearranged {changed}/{n} poses, "
                  f"max shift {moved:8.3f} A, verdicts {dict(verdicts)}", flush=True)

    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    with open(a.report, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    nerr = sum(r["error"] for r in rows)
    print(f"\nunits          : {len(rows)}")
    print(f"ambiguous units: {sum(r['ambiguous'] for r in rows)}")
    print(f"poses moved    : {sum(r['poses_rearranged'] for r in rows)}")
    print(f"verdicts       : agree {sum(r['agree'] for r in rows)}, "
          f"logged {sum(r['logged'] for r in rows)}, "
          f"no_record {sum(r['no_record'] for r in rows)}, error {nerr}")
    print(f"labels written : labels{out_suffix}  (originals untouched)")
    print(f"-> {a.report}")
    if nerr:
        raise SystemExit(f"STOP: {nerr} pose(s) verdict 'error'")


if __name__ == "__main__":
    main()
