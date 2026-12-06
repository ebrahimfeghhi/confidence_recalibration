"""All epoch-10 diagnostics for one checkpoint, from cached trunk features.

Each planned blueprint contributes all 30 sibling poses uncropped. Per unit this emits
standard PAE loss per pose, the centred term over the 30 siblings with its Pearson r, R^2 and
sd ratio, and chain-pair ipTM per interface per pose -- the last feeding the within-seed Spearman,
mean selected DockQ and fraction acceptable, which are computed offline against the DockQ already
on disk.

Both PAE terms use all valid frame-token pairs by default, as in the centred-PAE arms.

PER-POSE LABELS, for both terms. The trained objective (Option A) evaluated standard PAE once per
sibling against that sibling's own label, and the centred term was built from those same aligned
errors; scoring every pose against one label row would make neither number comparable with the
training curve.

R^2 IS 1 - SSres/SStot of predicted against true CENTRED error, not corr^2. The scale-free version
cannot see the under-dispersion that `sd_ratio` exists to measure, so the two metrics would
contradict each other -- a model predicting the right pattern at a tenth the amplitude scores
corr^2 near 1 and R^2 near 0, and the second is the honest answer.
"""
import argparse, collections, csv, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from recompute_results459_iptm import model_chain_axis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ckpt", default="", help="trained head; empty scores the shipped head")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--out-metrics", required=True)
    ap.add_argument("--out-iptm", required=True)
    ap.add_argument("--labels", default="training/fold/labels30_all857")
    ap.add_argument("--pool", default="training/fold/pool_centred_train80.csv")
    ap.add_argument("--pae-scored-pairs", action="store_true",
                    help="restrict both PAE metrics to the pool's cross-chain interface pairs")
    ap.add_argument("--roles", default="training/fold/chain_roles_all.csv")
    ap.add_argument("--roots", default="training/fold")
    ap.add_argument("--extra-rel",
                    default="poses_extra:100,poses_extra2:105,poses_pinned:200,poses_pinned2:205")
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit-units", type=int, default=0)
    ap.add_argument("--max-pose-batch", type=int, default=30,
                    help="maximum poses per forward while centring over all 30")
    a = ap.parse_args()
    if a.max_pose_batch < 1:
        ap.error("--max-pose-batch must be positive")

    import numpy as np
    import torch
    import phase_j_rescore_cache as RC
    import phase_j_build_cache as BC
    import centred_pae as CPAE
    import label_index as LI
    import pae_eval_loss as PEL

    plan = list(csv.DictReader(open(a.plan)))
    units, poses_of = [], collections.defaultdict(set)
    for r in plan:
        k = (r["structure"], r["seed"])
        if k not in poses_of:
            units.append(k)
        poses_of[k].add(int(r["pose"]))
    if a.limit_units:
        units = units[:a.limit_units]
    if not units or any(len(poses_of[unit]) != 30 for unit in units):
        raise SystemExit("STOP: the diagnostic plan must name 30 distinct poses per unit.")
    print(f"arm {a.arm} | units {len(units)} | poses/unit "
          f"{sorted({len(v) for v in poses_of.values()})} | {a.device}", flush=True)

    model, configs = RC.build_model(a.ckpt_dir, a.model_name, a.device)
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu", weights_only=True)
        have = dict(model.named_parameters())
        pref = [n for n, _m in model.named_modules() if n.endswith("confidence_head")]
        head = {n for n in have if any(n == p or n.startswith(p + ".") for p in pref)}
        extra, absent = sorted(set(sd) - head), sorted(head - set(sd))
        if extra or absent:
            raise SystemExit(f"STOP: {a.ckpt} does not match this model's head. "
                             f"{len(extra)} unexpected, {len(absent)} missing; head has "
                             f"{len(head)}, checkpoint has {len(sd)}.")
        with torch.no_grad():
            for k, v in sd.items():
                have[k].data.copy_(v.to(have[k].device))
        print(f"TRAINED HEAD: {len(sd)} tensor(s) from {a.ckpt}", flush=True)
    else:
        print("SHIPPED HEAD (no --ckpt)", flush=True)

    from dead_ops import skip_dead_ops_for_eval
    skip_dead_ops_for_eval(model, configs)

    pae_pair_scope = "scored_interface_pairs" if a.pae_scored_pairs else "all_valid_pairs"
    ctx = PEL.PaeLossCtx(configs, a.pool, a.roles, a.labels, torch, device=a.device,
                         scored_pairs_only=a.pae_scored_pairs)
    specs = [x for x in a.extra_rel.split(",") if x.strip()]
    centres = {"t": None}

    mf = open(a.out_metrics, "x", newline="")
    mw = csv.DictWriter(mf, fieldnames=[
        "arm", "structure", "seed", "n_pose", "pae_loss_mean", "centred_pae",
        "centred_corr", "centred_r2", "pred_sd", "true_sd", "sd_ratio", "valid_frac",
        "pae_pair_scope"])
    mw.writeheader()
    inf = open(a.out_iptm, "x", newline="")
    iw = csv.DictWriter(inf, fieldnames=["arm", "structure", "seed", "pose",
                                        "model_chain_a", "model_chain_b", "iptm"])
    iw.writeheader()

    def _score_unit(pdb, seed, feat, s_in, s_tr, z, xx, nc, rows, pose_batch):
        if centres["t"] is None:
            centres["t"] = CPAE.pae_bin_centres(device=xx.device)
        ctr = centres["t"]
        ctx.centred_last = None
        pred_maps, true_maps, masks = [], [], []

        def capture(logits, squared, valid, has_frame):
            pred_maps.append(CPAE.expected_pae(logits[..., has_frame.bool(), :, :], ctr))
            true_maps.append(CPAE.true_centred_target(squared, ctr))
            masks.append(CPAE.common_valid_mask(valid))

        summ, losses = [], []
        batched = pose_batch < len(rows)
        for start in range(0, len(rows), pose_batch):
            stop = start + pose_batch
            fn = ctx.unit_fn(pdb, seed, BC, pose_rows=rows[start:stop],
                             centred=None if batched else (CPAE, ctr),
                             capture=capture if batched else None)
            batch = RC.pair_iptm_only(model, configs, feat, s_in, s_tr, z, xx[start:stop],
                                      nc, want_pae=False, pae_loss_fn=fn)
            per_pose = batch[0]["pae_loss_by_sample"]
            if len(batch) != len(rows[start:stop]) or per_pose.keys() != set(range(len(batch))):
                raise ValueError(f"Incomplete PAE loss or ipTM matrix batch for {pdb}/{seed}")
            losses.extend(per_pose[i] for i in range(len(batch)))
            summ.extend(batch)

        if batched:
            with torch.no_grad():
                _, diag = CPAE.centred_from_expected(
                    torch.cat(pred_maps), torch.cat(true_maps), torch.stack(masks).all(dim=0))
        else:
            diag = ctx.centred_last
        return diag, losses, summ

    n_done = n_skip = 0
    for ui, (pdb, seed) in enumerate(units, 1):
        tp = os.path.join(a.roots, "trunks", pdb, f"free_{seed}.npz")
        lp = os.path.join(a.labels, pdb, f"free_{seed}.npz")
        if not (os.path.exists(tp) and os.path.exists(lp)):
            n_skip += 1
            print(f"  Missing trunk or labels for {pdb}/{seed}", flush=True)
            continue
        feat, s_in, s_tr, z, x_tr, nc = RC.load_unit(tp, a.device, memmap=True)
        unit, trunk_ids = BC.resolve_seed_dir(
            a.roots, pdb, int(seed), x_tr.cpu().numpy(), .01, .5)
        chains = model_chain_axis(feat, BC.sample_cifs(unit, pdb)[0])
        kept = sorted(poses_of[(pdb, seed)])
        with np.load(lp, allow_pickle=True) as lab:
            sidx = LI.sample_index_array(lab)
            row_of = {pose: row for row, pose in enumerate(sidx)}
            missing = sorted(set(kept) - row_of.keys())
            if len(row_of) != len(sidx) or missing:
                raise SystemExit(f"STOP: invalid label rows for {pdb}/{seed}; "
                                 f"{len(sidx) - len(row_of)} duplicate and missing poses {missing}.")
            rows = [row_of[p] for p in kept]
            n_trunk = int(x_tr.shape[0])
            if list(sidx[:n_trunk]) != list(trunk_ids):
                raise SystemExit(f"STOP: label and trunk pose order differs for {pdb}/{seed}.")
            extra_coords = None
            if max(rows) >= n_trunk:
                with np.load(tp, allow_pickle=True) as trunk:
                    extra_coords = BC.label_ordered_extra_poses(
                        pdb, int(seed), lab, n_trunk, specs, roots=(a.roots,), trunk_z=trunk)

        # The trunk and extra coordinates are both in label-row order. The plan
        # is in sample-ID order, so the same row mapping must select both inputs.
        coords = [x_tr[row] if row < n_trunk else torch.as_tensor(
            extra_coords[row - n_trunk], device=x_tr.device, dtype=x_tr.dtype)
            for row in rows]
        xx = torch.stack(coords, 0)
        # Limit the number of pair logits live in the full-structure forward.
        # A retry only changes the forward batch. Centring still uses all 30 siblings.
        tokens = feat["asym_id"].numel()
        pose_batch = min(len(kept), a.max_pose_batch, max(1, 24_000_000 // tokens**2))
        previous_scored = ctx.n_scored
        while True:
            try:
                cd, losses, summ = _score_unit(pdb, seed, feat, s_in, s_tr, z, xx, nc, rows, pose_batch)
                break
            except torch.OutOfMemoryError:
                if pose_batch == 1:
                    raise
            ctx.n_scored = previous_scored
            torch.cuda.empty_cache()
            pose_batch = max(1, pose_batch // 2)
            print(f"  Retrying {pdb}/{seed} at {pose_batch} poses per forward after OOM", flush=True)
        if cd is None or len(losses) != len(kept) or len(summ) != len(kept):
            raise SystemExit(f"STOP: {pdb}/{seed} has {len(losses)} losses and {len(summ)} ipTM "
                             f"matrices for {len(kept)} poses; centred result present: {cd is not None}.")
        for pose, item in zip(kept, summ):
            matrix = item["chain_pair_iptm"].float().cpu().numpy()
            if (matrix.shape != (len(chains), len(chains)) or not np.isfinite(matrix).all()
                    or not np.allclose(matrix, matrix.T, atol=1e-6)):
                raise SystemExit(f"STOP: invalid chain-pair matrix for {pdb}/{seed}/{pose}.")
            for i, left in enumerate(chains):
                for j, right in enumerate(chains[i + 1:], i + 1):
                    iw.writerow(dict(arm=a.arm, structure=pdb, seed=seed, pose=pose,
                                     model_chain_a=left, model_chain_b=right, iptm=float(matrix[i, j])))
        mw.writerow(dict(arm=a.arm, structure=pdb, seed=seed, n_pose=len(kept),
                         pae_loss_mean=(repr(sum(losses) / len(losses)) if losses else ""),
                         centred_pae=(repr(cd["centred_pae"]) if cd else ""),
                         centred_corr=(repr(cd["centred_corr"]) if cd else ""),
                         centred_r2=(repr(cd["centred_r2"]) if cd else ""),
                         pred_sd=(repr(cd["pred_sd_across_poses"]) if cd else ""),
                         true_sd=(repr(cd["true_sd_across_poses"]) if cd else ""),
                         sd_ratio=(repr(cd["sd_ratio"]) if cd else ""),
                         valid_frac=(repr(cd["valid_frac"]) if cd else ""),
                         pae_pair_scope=pae_pair_scope))
        mf.flush(); inf.flush()
        n_done += 1
        if n_done % 20 == 0:
            print(f"  {n_done}/{len(units)} units", flush=True)
    mf.close(); inf.close()
    print(f"done: {n_done} unit(s), {n_skip} skipped. {ctx.report()}", flush=True)
    if n_done != len(units):
        raise SystemExit(f"STOP: incomplete diagnostic, {n_done} of {len(units)} planned units scored.")


if __name__ == "__main__":
    main()
