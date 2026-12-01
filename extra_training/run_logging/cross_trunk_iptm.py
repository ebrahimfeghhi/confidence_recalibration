#!/usr/bin/env python
"""SCORE ONE SEED'S POSES AGAINST ANOTHER SEED'S TRUNK.

THE QUESTION. Within a seed, ipTM barely moves: on 3efd_BC seed 500000 the 15 poses span 0.823
in true DockQ and 0.032 in ipTM, while the same interface's seed 500002 sits 0.20 higher with
a within-seed spread of 0.014. The two seeds' POSE-BLIND scores differ by only 0.017, so almost
all of that 0.20 comes from the pose pathway -- yet the pathway contributes almost nothing
between poses of one seed. The reading that fits is that what the head extracts from a pose is
how well it agrees with ITS OWN trunk, which is similar for all 15 poses of a seed and differs
sharply between seeds.

THIS IS THE DIRECT TEST OF THAT. Take seed A's poses and score them against seed B's trunk. If
the head is reading pose-trunk agreement, a pose from a foreign trunk should score LOW on that
trunk no matter how good the pose actually is -- including the pose with the highest DockQ of
either seed. If instead the head is reading something intrinsic to the pose, a good pose should
keep scoring well wherever it is evaluated.

IT IS A LEGITIMATE FORWARD PASS, not a hack. The pose reaches ConfidenceHead through exactly one
path -- torch.cdist(x_pred_rep_coords, ...) through two linears into z_pair (confidence.py
279-305) -- and s_trunk/z_trunk arrive separately and are per-SEED. So feeding B's trunk tensors
with A's coordinates is the model being used exactly as built, on an input pairing that
generation never produces.

WHY THE SAME STRUCTURE. The crop, the features and s_inputs are per structure and shared by every
seed of it, so two seeds of one pdb can be crossed with nothing else changing. check_alignment is
asserted on both units before anything is scored, which is what makes that claim checkable rather
than assumed.

THE 2x2 IS REPORTED IN FULL -- A's poses on A's trunk, A's poses on B's trunk, B's on B's, B's on
A's -- because the diagonal reproduces numbers we already hold, and a cross whose diagonal does
not reproduce them is a bug rather than a finding.
"""
import argparse
import collections
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

COLS = ["pdb", "iface", "trunk_seed", "pose_seed", "pose", "iptm", "iptm_mean", "n_token"]


def pose_bank(fold, pdb, seed, extra_dirs):
    """{pose id: coords} for one unit: the cached originals plus any regenerated batches."""
    import numpy as np
    import phase_j_build_cache as BC
    out = {}
    up = os.path.join(fold, "trunks", pdb, f"free_{seed}.npz")
    if os.path.exists(up):
        z = np.load(up, allow_pickle=True)
        if "ci_coordinate" in z:
            c = np.asarray(z["ci_coordinate"])
            lp = os.path.join(fold, "labels", pdb, f"free_{seed}.npz")
            si = (np.asarray(np.load(lp, allow_pickle=True)["sample_index"]).reshape(-1)
                  if os.path.exists(lp) else np.arange(c.shape[0]))
            for i in range(c.shape[0]):
                out[int(si[i]) if i < len(si) else i] = c[i]
    for spec in extra_dirs:
        d, base = spec.rsplit(":", 1)
        p = os.path.join(d, pdb, f"free_{seed}.npz")
        if os.path.exists(p):
            c = np.asarray(np.load(p, allow_pickle=True)["coords"])
            for i in range(c.shape[0]):
                out[int(base) + i] = c[i]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, required=True,
                    help="the two seeds to cross")
    ap.add_argument("--extra", action="append", default=[],
                    help="DIR:BASE for a regenerated pose batch, e.g. "
                         "training/fold/poses_extra:100")
    ap.add_argument("--out", default=f"{ROOT}/training/fold/cross_trunk_iptm.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv")
    ap.add_argument("--pool-csv", default=f"{ROOT}/training/combined/pool.csv")
    ap.add_argument("--indices", default=f"{ROOT}/training/prep/all857_indices.csv")
    ap.add_argument("--bio-dir", default=f"{ROOT}/training/prep/job_bioassembly")
    ap.add_argument("--mmcif-dir", default=f"{ROOT}/training/prep/job_cifs")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    # pdb_seqs, NOT mmcif_msa. poseblind_iptm.py's default points at the latter and the file
    # is not there; every script that actually runs (abag_rank/restypes.py, build_wave1_queue)
    # uses building_msa/work/pdb_seqs.
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    a = ap.parse_args()

    import numpy as np
    import torch
    import phase_j_build_cache as BC
    import phase_j_dataset as DS
    import phase_j_rescore_cache as RC
    import rank_loss as RKL
    from protenix.data.pipeline.dataset import get_datasets
    from protenix.model.protenix import update_input_feature_dict

    dev = torch.device("cuda")
    cfg = DS.build_configs(a.crop_size, a.indices, a.bio_dir, a.mmcif_dir, a.msa_root,
                           a.seq_index, a.msa_root)
    err = os.path.join(ROOT, "training", "prep", "dataset_errors")
    os.makedirs(err, exist_ok=True)
    train, _ = get_datasets(cfg, err)
    byp = BC.merged_lookup(train)
    model, mcfg = RC.build_model(a.ckpt_dir, a.model_name, dev)
    print("model up; POSE PATHWAY LEFT INTACT (this is the opposite of poseblind)", flush=True)

    roles_join = RKL.load_roles(a.roles)
    pairs = []
    with open(a.pool_csv) as fh:
        for r in csv.DictReader(fh):
            if r["pdb"] != a.pdb:
                continue
            ifc = f"{r['pdb']}_{r['chain1']}{r['chain2']}"
            pr = RKL.parse_iface(ifc, roles_join)
            if pr is not None:
                pairs.append((ifc, (int(pr[1][0]), int(pr[1][1]))))
    if not pairs:
        raise SystemExit(f"STOP: no interfaces for {a.pdb} in {a.pool_csv}")
    print(f"{len(pairs)} interface(s): {', '.join(i for i, _ in pairs)}", flush=True)

    feat = train[byp[a.pdb][0]]["input_feature_dict"]
    feat = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in feat.items()}
    feat = model.relative_position_encoding.generate_relp(feat)
    feat = update_input_feature_dict(feat)
    cpu_feat = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in feat.items()}
    n_tok = int(feat["asym_id"].reshape(-1).shape[0])

    trunks, banks = {}, {}
    for s in a.seeds:
        up = os.path.join(a.fold, "trunks", a.pdb, f"free_{s}.npz")
        if not os.path.exists(up):
            raise SystemExit(f"STOP: no trunk at {up}")
        host = RC.read_unit_host(up, memmap=1)
        fh_, s_inputs, s_trunk, zt, _poses, _nc = RC.unit_from_host(host, dev)
        # THE ALIGNMENT ASSERT IS THE WHOLE LICENCE FOR CROSSING THEM. If the two units did not
        # share a crop and a feature dict, pairing one's trunk with the other's coordinates
        # would be comparing tensors built in different index spaces.
        BC.check_alignment({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                            for k, v in fh_.items()}, cpu_feat, a.pdb)
        trunks[s] = (s_inputs, s_trunk, zt)
        banks[s] = pose_bank(a.fold, a.pdb, s, a.extra)
        print(f"  seed {s}: trunk loaded and aligned, {len(banks[s])} pose(s) "
              f"{sorted(banks[s])}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        csv.writer(fh).writerow(COLS)

    n = 0
    for ts in a.seeds:                              # whose trunk
        s_inputs, s_trunk, zt = trunks[ts]
        for ps in a.seeds:                          # whose poses
            for pid in sorted(banks[ps]):
                x = torch.as_tensor(np.asarray(banks[ps][pid])[None], dtype=torch.float32,
                                    device=dev)
                # COPIED FROM poseblind_iptm.pae_for, not re-derived. That call is the one
                # every ipTM in this project came through; a second spelling of it here would
                # be a second thing to keep correct.
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _pl, pae, _pd, _rs = model.run_confidence_head(
                        input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=zt,
                        pair_mask=None, x_pred_coords=x,
                        triangle_multiplicative=mcfg.triangle_multiplicative,
                        triangle_attention=mcfg.triangle_attention,
                        inplace_safe=False, chunk_size=None)
                lg = pae.detach().float()
                one = (lg[0:1] if lg.dim() == 4 else lg[0][0:1]).to(dev)
                rows = []
                for ifc, pr_ in pairs:
                    sc_ = RKL.iptm(one, feat, mcfg, pr_)
                    if sc_ is None:
                        continue
                    sm_ = RKL.iptm_pooled(one, feat, mcfg, pr_, pool="mean")
                    rows.append([a.pdb, ifc, ts, ps, pid, round(float(sc_), 6),
                                 (round(float(sm_), 6) if sm_ is not None else ""), n_tok])
                if rows:
                    with open(a.out, "a", newline="") as fh:
                        csv.writer(fh).writerows(rows)
                    n += len(rows)
                del x, lg, one
            print(f"  trunk {ts} x poses {ps}: done ({n} rows so far)", flush=True)
    print(f"{n} row(s) -> {a.out}")


if __name__ == "__main__":
    main()
