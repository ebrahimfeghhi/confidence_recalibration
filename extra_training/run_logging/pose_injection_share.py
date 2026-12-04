"""Sibling share of the pose injection's INPUTS, with no forward pass and no GPU.

THE QUESTION THIS SETTLES. The layer run showed the sibling share flat or slightly rising through
the four blocks and highest at the final table, so pose information is not erased downstream. That
leaves two candidates for why so little of it reaches the readout:

  the layer     the injection is z_pair += linear_no_bias_d(one_hot(d)) +
                linear_no_bias_d_wo_onehot(d), two small additive terms on top of a large
                pose-independent trunk representation, so the layer may simply add little.
  the encoding  the one-hot is binned at 1.25 A over [3.25, 52.0). Siblings that differ by a
                couple of angstroms can land in mostly the same bins and look nearly identical
                BEFORE the layer ever sees them.

Two capture points separate them, and neither needs the model to run:

  PD  the RAW pairwise distance, distance_pred.unsqueeze(-1) -- the pose information actually
      available to the injection, before anything discards any of it.
  PH  the ONE-HOT BINNED distance, which is what the first linear layer is given.

Read with P1 from the GPU run (after both layers): a high share at PD that is already low at PH
means the binning destroys it; high at PH but low at P1 means the layer dilutes it.

WHY NO FORWARD IS NEEDED. The head computes x_pred_rep_coords = x_pred_coords[...,
distogram_rep_atom_mask, :] and then torch.cdist on it. Both inputs are therefore a pure function
of the pose coordinates and one cached feature -- no trunk, no weights, no pairformer. The model
is still built (on CPU) for ONE reason: to read its own lower_bins/upper_bins and use its own
one_hot, so this pass cannot bin the distances differently from the model that produced P1.

SHARE ARITHMETIC IS IMPORTED, NOT REIMPLEMENTED. Acc, cross_entries and static_pair all come from
layer_sibling_share, so "share" means exactly what it means in the GPU rows these are merged with.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
os.environ.setdefault("LAYERNORM_TYPE", "openfold")

CAPS_CPU = ["PD", "PH"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=f"{ROOT}/analysis/layer_sibling_share")
    ap.add_argument("--rows-sub", default="rows_pdph",
                    help="written beside the GPU pass's rows/ so neither overwrites the other")
    ap.add_argument("--fold", default="training/fold,validation/fold")
    ap.add_argument("--pool-csv",
                    default=f"{ROOT}/training/fold/pool.csv,{ROOT}/validation/fold/pool.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv,"
                                       f"{ROOT}/validation/fold/chain_roles_all83.csv")
    ap.add_argument("--extra-rel", default="poses_extra:100,poses_extra2:105")
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/Protenix/release_data/checkpoint")
    ap.add_argument("--model-name", default="protenix_base_default_v0.5.0")
    ap.add_argument("--interfaces", default="",
                    help="comma-separated; default is every interface the GPU pass has a row for")
    a = ap.parse_args()

    import numpy as np
    import torch
    import layer_sibling_share as L
    import phase_j_rescore_cache as RC
    from cross_trunk_iptm import pose_bank
    from protenix.model.utils import one_hot  # the head's own binning, imported not copied

    rows_dir = os.path.join(a.out_dir, "rows")
    if a.interfaces.strip():
        ifaces = [x.strip() for x in a.interfaces.split(",") if x.strip()]
    else:
        if not os.path.isdir(rows_dir):
            raise SystemExit(f"STOP: no {rows_dir}; run the GPU pass first or pass --interfaces")
        ifaces = sorted(f[:-4] for f in os.listdir(rows_dir) if f.endswith(".csv"))
    if not ifaces:
        raise SystemExit("STOP: no interfaces to do")
    print(f"{len(ifaces)} interface(s), capture points {CAPS_CPU}, CPU only", flush=True)

    # THE MODEL IS BUILT ONLY FOR ITS BIN EDGES AND ITS one_hot. No forward is run; the weights
    # are never touched. Building it on cpu keeps this off the cards the GPU run is using.
    model, _mcfg = RC.build_model(a.ckpt_dir, a.model_name, "cpu")
    ch = model.confidence_head
    lower = ch.lower_bins.detach().cpu()
    upper = ch.upper_bins.detach().cpu()
    print(f"bins from the model: {len(lower)} of them, "
          f"{float(lower[0]):.2f} to {float(lower[-1]):.2f} A, "
          f"step {float(lower[1] - lower[0]):.2f}", flush=True)

    out_sub = os.path.join(a.out_dir, a.rows_sub)
    os.makedirs(out_sub, exist_ok=True)
    done = 0
    for iface in ifaces:
        dest = os.path.join(out_sub, f"{iface}.csv")
        if os.path.exists(dest):
            done += 1
            continue
        t0 = time.time()
        pdb = iface.split("_")[0].lower()
        pair = L.static_pair(a, iface)
        root = L.resolve_root(a.fold, "trunks", pdb, what=f"{pdb} trunk dir")
        seeds = sorted(int(f[5:-4]) for f in
                       os.listdir(os.path.join(root, "trunks", pdb)) if f.endswith(".npz"))
        if not seeds:
            raise SystemExit(f"STOP: {pdb} has no cached trunk under {root}")

        feat = None
        accs = {c: L.Acc() for c in CAPS_CPU}
        npose = None
        for sd in seeds:
            up = os.path.join(root, "trunks", pdb, f"free_{sd}.npz")
            host = RC.read_unit_host(up, memmap=1)
            fh_, _si, _st, _zt, _p, _nc = RC.unit_from_host(host, "cpu")
            if feat is None:
                feat = fh_
                asym = feat["asym_id"].reshape(-1).long()
                rep = feat["distogram_rep_atom_mask"].reshape(-1).bool()
                rws = torch.nonzero(asym == pair[0]).reshape(-1)
                cls = torch.nonzero(asym == pair[1]).reshape(-1)
            bank = pose_bank(root, pdb, sd, L.extra_dirs_for(a, root))
            pids = sorted(bank)
            if npose is None:
                npose = len(pids)
            elif len(pids) != npose:
                raise SystemExit(f"STOP: {pdb} seed {sd} has {len(pids)} poses, an earlier seed "
                                 f"had {npose}. The decomposition needs balanced cells.")
            for pid in pids:
                x = torch.as_tensor(np.asarray(bank[pid]), dtype=torch.float32)
                # EXACTLY THE HEAD'S OWN TWO LINES (confidence.py:195 and :283).
                xr = x[rep, :]
                with torch.no_grad():
                    d = torch.cdist(xr, xr)
                    pd_ = d.unsqueeze(-1)
                    ph_ = one_hot(x=d, lower_bins=lower, upper_bins=upper)
                accs["PD"].add_pose(L.cross_entries(pd_, rws, cls))
                accs["PH"].add_pose(L.cross_entries(ph_, rws, cls))
            for c in CAPS_CPU:
                accs[c].close_seed()
            del host
        out = []
        for c in CAPS_CPU:
            w, b, tot, share, _g = accs[c].finish(npose)
            if abs(w + b - tot) > 1e-6 * max(abs(tot), 1.0):
                raise SystemExit(f"STOP: {iface} {c}: SS_within + SS_between = {w + b:.6e} but "
                                 f"SS_total = {tot:.6e}. The accumulation is wrong.")
            out.append(dict(interface=iface, capture=c, ss_within=w, ss_between=b, ss_total=tot,
                            share=share,
                            per_channel_median_share=accs[c].channel_median(npose),
                            n_entries=int(np.prod(accs[c].shape)),
                            n_pairs=int(accs[c].shape[0]), n_channels=int(accs[c].shape[1]),
                            n_seeds=accs[c].n_seed, n_poses_per_seed=npose,
                            n_residue_rows=int(len(rws)), n_residue_cols=int(len(cls))))
        import csv as _csv
        tmp = dest + ".tmp"
        with open(tmp, "w", newline="") as fh:
            w_ = _csv.DictWriter(fh, fieldnames=list(out[0]))
            w_.writeheader()
            w_.writerows(out)
        os.replace(tmp, dest)
        done += 1
        sh = {r["capture"]: r["share"] for r in out}
        print(f"  [{done}/{len(ifaces)}] {iface}: PD {sh['PD']:.4f}  PH {sh['PH']:.4f}  "
              f"({time.time() - t0:.1f}s)", flush=True)
    print(f"\n{done} interface(s) -> {out_sub}")


if __name__ == "__main__":
    main()
