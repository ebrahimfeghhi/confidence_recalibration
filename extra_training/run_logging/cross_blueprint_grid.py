#!/usr/bin/env python
"""EVERY SELECTED POSE OF A STRUCTURE SCORED UNDER EVERY ONE OF ITS SEEDS' TRUNKS.

THIS IS cross_trunk_iptm.py AT COHORT SCALE. That script answers the question for one pdb and one
hand-picked pair of seeds; everything about the forward pass, the alignment assert and the licence
for pairing one seed's trunk with another's coordinates is argued there and is not re-argued here.
What is added is only the three things that stop it from being runnable over a cohort:

  1. A POSE PICK. Scoring all 15 poses of all 15 seeds against all 15 trunks is 3,375 passes per
     structure. Three poses per seed -- the seed's worst, median and best by DockQ -- span that
     seed's quality range in 45 structures, so one structure is 45 x 15 = 675 passes.
  2. A LOOP OVER STRUCTURES, so the model and the dataset are built once instead of once per pdb.
  3. RESUME, per structure, on a .done marker beside its csv.

THE SELECTOR INTERFACE, AND WHY ONE PICK SERVES ALL OF THEM. A pose is a structure, not an
interface: 42 of the 50 cohort structures carry more than one scored interface and all of them
read the SAME coordinates. Picking worst/median/best separately per interface would multiply the
pass count by the interface count for a set of poses that overlaps heavily, so the pick is made
once per structure, on the interface whose DockQ spread over the 225 records is largest, and every
interface of the structure is then scored on each pass for free. For the selector interface the 45
poses span its quality range by construction; for the others they are 45 poses of that structure
and nothing stronger is claimed. selector_iface is written on every row so the distinction is
readable in the output rather than remembered.

THE DIAGONAL IS THE CONTROL AND IT IS NOT FREE OF NOISE. trunk_seed == pose_seed reproduces a score
the store already holds, so a diagonal that misses it is a bug and not a finding -- but the pass
runs under bfloat16 autocast on non-deterministic kernels, so the agreement is to about 1e-3 and
not to the bit. The check is reported as max |recomputed - stored| over the diagonal rows and is
left to the reader rather than asserted, because a tolerance invented here would be a tolerance
nobody agreed to.

TIMING IS MEASURED, NOT INFERRED. Every pass is wall-clocked and the per-structure mean goes in
the json, because the only prior basis for a cost estimate was two file mtimes with a model build
sitting between them.
"""
import argparse
import collections
import csv
import gzip
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
sys.path.insert(0, "/home/ebrahim/Protenix")

COLS = ["pdb", "iface", "selector_iface", "trunk_seed", "pose_seed", "pose", "rank_in_seed",
        "diagonal", "iptm", "iptm_mean", "stored_iptm", "stored_dockq", "n_token", "pass_s"]


def labels_for_cohort(labels_csv, units):
    """{iface: {(seed, pose): (dockq, stored_iptm)}} for the units asked for."""
    out = collections.defaultdict(dict)
    with gzip.open(labels_csv, "rt") as fh:
        for d in csv.DictReader(fh):
            if d["interface"] not in units:
                continue
            if d["dockq"] == "":
                continue
            out[d["interface"]][(int(d["seed"]), int(d["pose"]))] = (
                float(d["dockq"]), (float(d["iptm"]) if d["iptm"] not in ("", "nan") else None))
    return out


def pick_poses(lab, n_per_seed):
    """[(seed, pose, rank_name)] -- the worst, median and best pose of every seed by DockQ.

    n_per_seed is honoured for 1 and 3 only; anything else takes evenly spaced ranks, which is
    the same rule generalised rather than a second rule.
    """
    by_seed = collections.defaultdict(list)
    for (s, p), (dq, _it) in lab.items():
        by_seed[s].append((dq, p))
    out = []
    for s in sorted(by_seed):
        srt = sorted(by_seed[s])                      # ascending DockQ
        if not srt:
            continue
        if n_per_seed == 1:
            idx, names = [len(srt) // 2], ["median"]
        elif n_per_seed == 3:
            idx = [0, len(srt) // 2, len(srt) - 1]
            names = ["worst", "median", "best"]
        else:
            idx = [round(i * (len(srt) - 1) / (n_per_seed - 1)) for i in range(n_per_seed)]
            names = [f"q{i}" for i in range(n_per_seed)]
        seen = set()
        for i, nm in zip(idx, names):
            if i in seen:                             # a seed with fewer poses than ranks asked
                continue
            seen.add(i)
            out.append((s, srt[i][1], nm))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--cohort-dir", default=f"{ROOT}/training/fold/pae_cache_probe50",
                    help="the cohort IS this directory's <iface>__<seed>.npz names")
    ap.add_argument("--labels",
                    default="/home/ebrahim/confidence_recalibration/paper_v2/"
                            "controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--only", default="", help="comma-separated pdb ids; empty means the cohort")
    ap.add_argument("--skip", default="", help="comma-separated pdb ids to leave out")
    ap.add_argument("--n-per-seed", type=int, default=3)
    ap.add_argument("--out-dir", default=f"{ROOT}/training/fold/cross_blueprint")
    ap.add_argument("--extra", action="append",
                    default=[f"{ROOT}/training/fold/poses_extra:100",
                             f"{ROOT}/training/fold/poses_extra2:105"],
                    help="DIR:BASE for a regenerated pose batch. The defaults are the two "
                         "batches the 15x15 grid is built from; poses 0-4 need no entry.")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv")
    ap.add_argument("--pool-csv", default=f"{ROOT}/training/combined/pool.csv")
    ap.add_argument("--indices", default=f"{ROOT}/training/prep/all857_indices.csv")
    ap.add_argument("--bio-dir", default=f"{ROOT}/training/prep/job_bioassembly")
    ap.add_argument("--mmcif-dir", default=f"{ROOT}/training/prep/job_cifs")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan -- structures, pose picks, pass counts -- and touch no "
                         "card. Everything before the model build runs, so a bad path still fails")
    a = ap.parse_args()

    # ---- the cohort, its interfaces and its seeds, read off the cache names ----
    ifaces_of, seeds_of = collections.defaultdict(set), collections.defaultdict(set)
    for f in sorted(os.listdir(a.cohort_dir)):
        if not f.endswith(".npz"):
            continue
        u, s = f[:-4].split("__")
        ifaces_of[u.split("_")[0]].add(u)
        seeds_of[u].add(int(s))
    pdbs = sorted(ifaces_of)
    if a.only:
        keep = {x.strip() for x in a.only.split(",") if x.strip()}
        missing = keep - set(pdbs)
        if missing:
            raise SystemExit(f"STOP: --only names {sorted(missing)}, not in {a.cohort_dir}")
        pdbs = [p for p in pdbs if p in keep]
    if a.skip:
        drop = {x.strip() for x in a.skip.split(",") if x.strip()}
        pdbs = [p for p in pdbs if p not in drop]
    units = {u for p in pdbs for u in ifaces_of[p]}
    lab = labels_for_cohort(a.labels, units)

    # ---- the pick, per structure, on its widest-spread interface ----
    plan = {}
    for p in pdbs:
        cand = [u for u in sorted(ifaces_of[p]) if lab.get(u)]
        if not cand:
            print(f"  {p}: SKIPPED, no labelled record in {os.path.basename(a.labels)}")
            continue
        def spread(u):
            dq = [v[0] for v in lab[u].values()]
            return max(dq) - min(dq)
        sel = max(cand, key=spread)
        picks = pick_poses(lab[sel], a.n_per_seed)
        plan[p] = (sel, picks, sorted(ifaces_of[p]))
    total = sum(len(v[1]) * len(seeds_of[v[0]]) for v in plan.values())
    print(f"{len(plan)} structure(s), {total} forward pass(es) planned", flush=True)
    for p, (sel, picks, us) in plan.items():
        print(f"  {p}: selector {sel} (spread "
              f"{max(v[0] for v in lab[sel].values()) - min(v[0] for v in lab[sel].values()):.3f}), "
              f"{len(picks)} pose(s) x {len(seeds_of[sel])} trunk(s) = "
              f"{len(picks) * len(seeds_of[sel])} pass(es), {len(us)} interface(s): "
              f"{', '.join(us)}", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.dry_run:
        print("DRY RUN: no model built, no card touched")
        return

    import numpy as np
    import torch
    import phase_j_build_cache as BC
    import phase_j_dataset as DS
    import phase_j_rescore_cache as RC
    import rank_loss as RKL
    from cross_trunk_iptm import pose_bank
    from protenix.data.pipeline.dataset import get_datasets
    from protenix.model.protenix import update_input_feature_dict

    dev = torch.device("cuda")
    cfg = DS.build_configs(a.crop_size, a.indices, a.bio_dir, a.mmcif_dir, a.msa_root,
                           a.seq_index, a.msa_root)
    err = os.path.join(ROOT, "training", "prep", "dataset_errors")
    os.makedirs(err, exist_ok=True)
    t0 = time.time()
    train, _ = get_datasets(cfg, err)
    byp = BC.merged_lookup(train)
    model, mcfg = RC.build_model(a.ckpt_dir, a.model_name, dev)
    print(f"model and dataset up in {time.time() - t0:.1f}s; POSE PATHWAY LEFT INTACT", flush=True)
    roles_join = RKL.load_roles(a.roles)

    pool_pairs = collections.defaultdict(list)
    with open(a.pool_csv) as fh:
        for r in csv.DictReader(fh):
            ifc = f"{r['pdb']}_{r['chain1']}{r['chain2']}"
            pr = RKL.parse_iface(ifc, roles_join)
            if pr is not None:
                pool_pairs[r["pdb"]].append((ifc, (int(pr[1][0]), int(pr[1][1]))))

    timing = {}
    for p, (sel, picks, us) in plan.items():
        out_csv = os.path.join(a.out_dir, f"{p}.csv")
        done = out_csv + ".done"
        if os.path.exists(done):
            print(f"{p}: already done, skipping", flush=True)
            continue
        pairs = [(i, pr) for i, pr in pool_pairs.get(p, []) if i in set(us)]
        if not pairs:
            print(f"{p}: SKIPPED, no interface of it joins {a.pool_csv}", flush=True)
            continue
        feat = train[byp[p][0]]["input_feature_dict"]
        feat = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in feat.items()}
        feat = model.relative_position_encoding.generate_relp(feat)
        feat = update_input_feature_dict(feat)
        cpu_feat = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in feat.items()}
        n_tok = int(feat["asym_id"].reshape(-1).shape[0])

        seeds = sorted(seeds_of[sel])
        hosts, banks = {}, {}
        for s in seeds:
            up = os.path.join(a.fold, "trunks", p, f"free_{s}.npz")
            if not os.path.exists(up):
                raise SystemExit(f"STOP: no trunk at {up}")
            hosts[s] = RC.read_unit_host(up, memmap=1)
            banks[s] = pose_bank(a.fold, p, s, a.extra)
        want = {(s, q) for s, q, _n in picks}
        have = {(s, q) for s in banks for q in banks[s]}
        if want - have:
            raise SystemExit(f"STOP: {p} picked {len(want - have)} pose(s) no bank holds, "
                             f"e.g. {sorted(want - have)[:5]}")
        print(f"{p}: {n_tok} token(s), {len(seeds)} trunk(s), {len(picks)} pose(s), "
              f"{len(pairs)} interface(s)", flush=True)

        with open(out_csv, "w", newline="") as fh:
            csv.writer(fh).writerow(COLS)
        n, secs, tp0 = 0, [], time.time()
        for ts in seeds:                                      # whose trunk
            s_inputs, s_trunk, zt, _poses, _nc = None, None, None, None, None
            fh_, s_inputs, s_trunk, zt, _poses, _nc = RC.unit_from_host(hosts[ts], dev)
            BC.check_alignment({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                for k, v in fh_.items()}, cpu_feat, p)
            rows = []
            for ps, pid, rank in picks:                       # whose pose
                x = torch.as_tensor(np.asarray(banks[ps][pid])[None], dtype=torch.float32,
                                    device=dev)
                t1 = time.time()
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _pl, pae, _pd, _rs = model.run_confidence_head(
                        input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=zt,
                        pair_mask=None, x_pred_coords=x,
                        triangle_multiplicative=mcfg.triangle_multiplicative,
                        triangle_attention=mcfg.triangle_attention,
                        inplace_safe=False, chunk_size=None)
                lg = pae.detach().float()
                one = (lg[0:1] if lg.dim() == 4 else lg[0][0:1]).to(dev)
                torch.cuda.synchronize()
                dt = time.time() - t1
                secs.append(dt)
                for ifc, pr_ in pairs:
                    sc_ = RKL.iptm(one, feat, mcfg, pr_)
                    if sc_ is None:
                        continue
                    sm_ = RKL.iptm_pooled(one, feat, mcfg, pr_, pool="mean")
                    st = lab.get(ifc, {}).get((ps, pid), (None, None))
                    rows.append([p, ifc, sel, ts, ps, pid, rank, int(ts == ps),
                                 round(float(sc_), 6),
                                 (round(float(sm_), 6) if sm_ is not None else ""),
                                 ("" if st[1] is None else st[1]),
                                 ("" if st[0] is None else st[0]), n_tok, round(dt, 4)])
                del x, lg, one
            with open(out_csv, "a", newline="") as fh:
                csv.writer(fh).writerows(rows)
            n += len(rows)
            del fh_, s_inputs, s_trunk, zt
            torch.cuda.empty_cache()
            print(f"  trunk {ts}: {len(secs)} pass(es), {n} row(s), "
                  f"{sum(secs) / max(1, len(secs)):.3f}s/pass", flush=True)

        # ---- the diagonal control, reported and not asserted ----
        diag = []
        with open(out_csv) as fh:
            for r in csv.DictReader(fh):
                if r["diagonal"] == "1" and r["stored_iptm"] != "":
                    diag.append((abs(float(r["iptm"]) - float(r["stored_iptm"])), r["iface"],
                                 r["pose_seed"], r["pose"]))
        wall = time.time() - tp0
        timing[p] = {"n_token": n_tok, "passes": len(secs), "rows": n,
                     "wall_s": round(wall, 1),
                     "mean_pass_s": round(sum(secs) / max(1, len(secs)), 4),
                     "median_pass_s": round(sorted(secs)[len(secs) // 2], 4) if secs else None,
                     "n_diagonal_compared": len(diag),
                     "max_abs_diag_err": (round(max(d[0] for d in diag), 6) if diag else None),
                     "worst_diagonal": (list(max(diag)[1:]) if diag else None)}
        print(f"{p}: {len(secs)} pass(es) in {wall:.1f}s "
              f"({timing[p]['mean_pass_s']:.3f}s/pass); diagonal max |recomputed - stored| "
              f"{timing[p]['max_abs_diag_err']} over {len(diag)} row(s)", flush=True)
        open(done, "w").write(json.dumps(timing[p]) + "\n")
        tj = os.path.join(a.out_dir, "timing.json")
        old = json.load(open(tj)) if os.path.exists(tj) else {}
        old.update(timing)
        json.dump(old, open(tj, "w"), indent=1, sort_keys=True)

    if timing:
        tot = sum(v["wall_s"] for v in timing.values())
        pas = sum(v["passes"] for v in timing.values())
        print(f"\n{pas} pass(es) over {len(timing)} structure(s) in {tot / 60:.1f} min "
              f"({tot / max(1, pas):.3f}s/pass overall)")
        for p, v in sorted(timing.items(), key=lambda kv: kv[1]["n_token"]):
            print(f"  {p:6s} {v['n_token']:5d} token(s)  {v['mean_pass_s']:7.3f}s/pass  "
                  f"diag max |d| {v['max_abs_diag_err']}")


if __name__ == "__main__":
    main()
