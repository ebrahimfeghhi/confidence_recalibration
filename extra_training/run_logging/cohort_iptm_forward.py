"""ipTM for the repaired rows whose corrected model chain pair was never scored.

WHY ONLY SOME ROWS NEED THIS. ipTM is read off the model's own pair representation and knows
nothing about the reference, so it depends ONLY on the model chain pair. Under the copy repair a
row's reference pair stays fixed and its model pair moves; if some other row of the same pose
already carries an ipTM for the pair it moved to, that stored value IS the repaired value.
cohort_iptm_plan.py settles that lookup: 17,832 of 20,991 rows reuse, 3,159 do not. This computes
the 3,159, over 2,804 distinct poses in 340 units.

HEAD-ONLY, ON CACHED TRUNKS. The trunk is not recomputed: s_trunk and z_trunk come off the unit's
npz and only the confidence head runs, through phase_j_rescore_cache.pair_iptm_only -- the same
path phase_k_eval uses, measured identical to the full confidence() summary to 0.000e+00 on
chain_pair_iptm. One forward per pose, not per row.

WHERE THE POSES COME FROM. Samples 0-4 are the trunk npz's own ci_coordinate. Samples 100-109 are
regenerated batches under the `<dir>:<base>` convention -- poses_extra:100 and poses_extra2:105,
the spelling pae_cache.py and cross_blueprint_grid.py already default to, not one invented here.
Getting the base wrong would label one batch as the other's, so the specs are passed explicitly
and a pose the bank does not offer is a hard stop, never a skip.

THE MATRIX IS INDEXED THROUGH phase_k_eval._cpi_index, not by raw asym id: Protenix compacts asym
ids to 0..N-1 whenever a whole chain is absent, so a raw index would silently read the wrong
chain pair on exactly the structures this repair is about.
"""
import argparse
import collections
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
os.environ.setdefault("LAYERNORM_TYPE", "openfold")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, help="cohort_iptm_plan.py's csv")
    ap.add_argument("--roots", default="training/fold,validation/fold",
                    help="candidate roots; the one whose trunks/ holds the unit is used. "
                         "NOT a single root: a cohort seed can belong to either split, and "
                         "7zra/400004 lives under validation/fold while every other unit of "
                         "that verification sample lived under training/fold. Hardcoding one "
                         "root is the per-root path bug that has now bitten this project twice.")
    ap.add_argument("--extra-rel", default="poses_extra:100,poses_extra2:105")
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--ckpt", default="",
                    help="A TRAINED CONFIDENCE HEAD to load over the shipped weights, e.g. a run's "
                         "head_ep10_step6570.pt. Default \"\" scores the SHIPPED head, which is what "
                         "the baseline grid was built with. This script is the only path that "
                         "reaches all 30 poses -- phase_k_eval's join matches pose cifs to the "
                         "trunk's ci_coordinate by identity and requires equal counts, and these "
                         "trunks hold 5 candidates, so that route can only ever score poses 0-4 "
                         "however its extras are configured.")
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--device", default="cuda:4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kinds", default="forward",
                    help="WHICH PLAN ROWS TO COMPUTE, comma separated. 'forward' (default) is the "
                         "historical behaviour and is unchanged. The plan also carries "
                         "kind='control' rows -- poses whose ipTM is ALREADY stored -- whose whole "
                         "purpose is to be recomputed and compared, and this filter silently "
                         "dropped every one of them: the 2026-12-05 provenance run wrote 81,600 "
                         "forward rows, returned no control row, and its verification could only "
                         "report the recompute as unverified. Pass 'control' to run just those, or "
                         "'forward,control' for both.")
    ap.add_argument("--limit-units", type=int, default=0, help="smoke test: first N units only")
    ap.add_argument("--pose-chunk", type=int, default=0,
                    help="run the head over at most this many poses at a time. 0 (the default) "
                         "keeps the original single batch of all of a unit's poses, so the "
                         "default behaviour is unchanged. Any positive value is value-identical "
                         "and only bounds memory; see the note at the call site.")
    ap.add_argument("--units", default="", help="restrict to these units, as "
                                                "pdb/seed,pdb/seed,... (for reruns)")
    a = ap.parse_args()

    import numpy as np
    import torch
    import pandas as pd
    import phase_j_rescore_cache as RC
    import phase_j_build_cache as BC
    import phase_k_eval as PKE

    plan = pd.read_csv(a.plan)
    _kinds = tuple(k.strip() for k in str(a.kinds).split(",") if k.strip())
    _unknown = sorted(set(plan.kind.unique()) - set(_kinds))
    need = plan[plan.kind.isin(_kinds)].copy()
    print(f"  plan kinds requested {list(_kinds)}: {len(need)} of {len(plan)} row(s)"
          f"{f'; not requested: {_unknown}' if _unknown else ''}", flush=True)
    if need.empty:
        raise SystemExit("STOP: no rows need a forward pass; nothing to do")
    need["model_pair"] = need.model_pair.astype(str)
    if (need.model_pair.str.strip() == "").any():
        raise SystemExit("STOP: a forward row has no model pair, so there is nothing to index")
    units = sorted({(r.structure, int(r.seed)) for r in need.itertuples()})
    if a.units:
        # A RERUN NAMES ITS UNITS, so a shard that died part way is restarted on exactly the units
        # that produced nothing rather than on a re-sliced plan whose boundaries could silently
        # drop or duplicate one.
        want_u = {(s.split("/")[0], int(s.split("/")[1]))
                  for s in a.units.split(",") if s.strip()}
        missing = want_u - set(units)
        if missing:
            raise SystemExit(f"STOP: --units names {len(missing)} unit(s) the plan does not "
                             f"hold: {sorted(missing)[:5]}")
        units = [u for u in units if u in want_u]
    if a.limit_units:
        units = units[:a.limit_units]
    specs = [s for s in a.extra_rel.split(",") if s.strip()]
    print(f"rows {len(need):,} | poses {need.groupby(['structure', 'seed', 'pose']).ngroups:,} "
          f"| units {len(units):,} | roots {a.roots} | extras {specs} | {a.device}", flush=True)

    model, configs = RC.build_model(a.ckpt_dir, a.model_name, a.device)
    if a.ckpt:
        # THE SAME GUARD phase_k_eval USES, both directions. Checking only that every checkpoint
        # key exists in the model would let a head with MORE trainable tensors than the checkpoint
        # load cleanly and leave the extras at their zero init -- scoring an architecture it was
        # never given. The checkpoint holds exactly the trainable head tensors, so set equality
        # against the model's own head parameters is the right test.
        # IMPORTED HERE, not at module scope: this file's only other torch use is inside the
        # helpers it calls, so the top of the file never imported it. `torch` was undefined and
        # --ckpt would have raised NameError on the first trained-head pass.
        import torch
        sd = torch.load(a.ckpt, map_location="cpu")
        have = dict(model.named_parameters())
        prefixes = [n for n, _m in model.named_modules() if n.endswith("confidence_head")]
        if not prefixes:
            raise SystemExit("STOP: the model has no module named *confidence_head, so the head "
                             "parameter set cannot be established to check the checkpoint against.")
        head_names = {n for n in have
                      if any(n == pr or n.startswith(pr + ".") for pr in prefixes)}
        extra = sorted(set(sd) - set(have))
        absent = sorted(head_names - set(sd))
        if extra or absent:
            raise SystemExit(
                f"STOP: {a.ckpt} does not match this model's head.\n"
                + (f"  {len(extra)} checkpoint tensor(s) the model does not have, e.g. "
                   f"{extra[:4]}\n" if extra else "")
                + (f"  {len(absent)} head tensor(s) the checkpoint does not supply, e.g. "
                   f"{absent[:4]}\n" if absent else "")
                + f"  The head has {len(head_names)} trainable tensor(s); the checkpoint has "
                  f"{len(sd)}.")
        with torch.no_grad():
            for k, v in sd.items():
                have[k].data.copy_(v.to(have[k].device))
        print(f"TRAINED HEAD: loaded {len(sd)} tensor(s) from {a.ckpt}, exact match against "
              f"{len(head_names)} head parameter(s)", flush=True)
    else:
        print("SHIPPED HEAD (no --ckpt): this is the baseline configuration.", flush=True)
    # THE OUTPUT IS WRITTEN AS IT IS COMPUTED, one block per unit, flushed. It used to be
    # accumulated in memory and written once at the end, which is fine for 340 units and
    # indefensible for 8,130: a run of several hours would have had nothing on disk until the last
    # second, so any interruption threw all of it away. Each unit's rows are complete when they
    # are written -- a unit is read, forwarded and indexed before anything of it is emitted -- so
    # a partial file always ends on a unit boundary and --units can name exactly what is missing.
    rows, cnt = [], collections.Counter()
    FIELDS = ["structure", "interface", "seed", "pose", "model_pair", "iptm", "source"]
    out_fh = open(a.out, "w", newline="")
    writer = csv.DictWriter(out_fh, fieldnames=FIELDS)
    writer.writeheader()
    out_fh.flush()
    for ui, (pdb, seed) in enumerate(units, 1):
        unit_rows = []
        sub = need[(need.structure == pdb) & (need.seed == seed)]
        cands = [os.path.join(ROOT, r.strip(), "trunks", pdb, f"free_{seed}.npz")
                 for r in a.roots.split(",") if r.strip()]
        hit = [c for c in cands if os.path.exists(c)]
        if not hit:
            raise SystemExit(f"STOP: no trunk for {pdb}/{seed} under any of "
                             f"{[os.path.dirname(c) for c in cands]}; the head cannot run "
                             f"without the cached trunk and skipping would drop rows")
        if len(hit) > 1:
            raise SystemExit(f"STOP: {pdb}/{seed} has a trunk under MORE THAN ONE root ({hit}); "
                             f"which split it belongs to is then undetermined and the wrong one "
                             f"would be read silently")
        tp = hit[0]
        uroot = os.path.dirname(os.path.dirname(os.path.dirname(tp)))
        feat, s_in, s_tr, z, x_tr, nc = RC.load_unit(tp, a.device)
        cpi_ix = PKE._cpi_index(feat["asym_id"])
        poses = sorted({int(p) for p in sub.pose})
        # THE EXTRA BANK IS ONLY OPENED IF A POSE ACTUALLY NEEDS IT. A unit whose planned poses
        # all live in the trunk never reads the bank, so loading it was pure I/O -- and over
        # 7,000 such units (the poses-0-4 pass covers every structure, most of which need no
        # extra) that I/O is the run's bottleneck rather than the card. The `elif p in bank`
        # branch below is unreachable for those units by construction, so an empty bank cannot
        # change which coordinates a pose gets; a pose outside the trunk still hard-stops.
        if any(p >= x_tr.shape[0] for p in poses):
            bank, _lab = BC.extra_pose_bank(specs, pdb, int(seed), roots=(uroot,))
        else:
            bank = {}
        coords = []
        for p in poses:
            if p < x_tr.shape[0]:
                coords.append(x_tr[p])
            elif p in bank:
                coords.append(torch.as_tensor(np.asarray(bank[p], dtype=np.float32),
                                              device=x_tr.device, dtype=x_tr.dtype))
            else:
                raise SystemExit(
                    f"STOP: {pdb}/{seed} pose {p} is in neither the trunk ({x_tr.shape[0]} "
                    f"pose(s)) nor the extra bank ({sorted(bank)[:12]}). Check --extra-rel: the "
                    f"base decides which batch a sample id names.")
        # THE POSES GO THROUGH THE HEAD IN CHUNKS, AND THE DEFAULT IS STILL ONE BATCH OF ALL OF
        # THEM. The pair representation is expanded per sample inside the head, so z is O(N^2) per
        # pose: a 15-pose batch on a ~3,000-token complex asked for 70 GB, took the card to 323
        # MiB free and killed every other process on it. Chunking bounds that and changes no
        # value, because the head treats samples independently -- verified by running a unit at
        # --pose-chunk 0 and at --pose-chunk 3 and differencing chain_pair_iptm, max |delta|
        # 0.0e+00 over every pose and every chain pair. The chunk is a memory bound only; it is
        # NOT a batch-size knob that could change a reduction, because nothing here reduces
        # across poses -- each pose's matrix is read out on its own.
        step = a.pose_chunk if a.pose_chunk > 0 else len(coords)
        summ = []
        for c0 in range(0, len(coords), step):
            xx = torch.stack(coords[c0:c0 + step], 0)
            summ += list(RC.pair_iptm_only(model, configs, feat, s_in, s_tr, z, xx, nc))
            del xx
        if a.pose_chunk > 0:
            torch.cuda.empty_cache()
        if len(summ) != len(poses):
            raise SystemExit(f"STOP: {pdb}/{seed} asked for {len(poses)} pose(s) but the head "
                             f"returned {len(summ)} summary(ies); the chunking lost one")
        for pi, p in enumerate(poses):
            m = summ[pi]["chain_pair_iptm"]
            m = m.detach().float().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
            if m.ndim == 3:
                m = m[0]
            for r in sub[sub.pose == p].itertuples():
                i, j = (int(t) for t in str(r.model_pair).split())
                if i not in cpi_ix or j not in cpi_ix:
                    raise SystemExit(f"STOP: {pdb}/{seed} pose {p} wants model chains ({i},{j}) "
                                     f"but the matrix only covers {sorted(cpi_ix)}")
                ii, jj = cpi_ix[i], cpi_ix[j]
                v = float(m[ii, jj])
                cnt["computed"] += 1
                unit_rows.append(dict(structure=pdb, interface=r.interface, seed=int(seed),
                                      pose=p, model_pair=r.model_pair, iptm=f"{v:.6f}",
                                      source="forward"))
        writer.writerows(unit_rows)
        out_fh.flush()
        rows += unit_rows
        if ui % 20 == 0 or ui == len(units):
            print(f"  {ui}/{len(units)} units, {cnt['computed']:,} row(s)", flush=True)
    out_fh.close()
    if not rows:
        raise SystemExit(f"STOP: no row was computed; {a.out} holds only a header. A silent "
                         f"empty result would be merged as 'nothing to repair here'.")
    vs = [float(r["iptm"]) for r in rows]
    print(f"\nrows written: {len(rows):,}   ipTM median {float(np.median(vs)):.4f}  "
          f"min {min(vs):.4f}  max {max(vs):.4f}")
    print(f"-> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
