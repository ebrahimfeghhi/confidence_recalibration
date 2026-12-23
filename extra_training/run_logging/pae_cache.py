#!/usr/bin/env python
"""CACHE THE FULL PAE DISTRIBUTION for the scored chain-pair block, one file per (interface, seed).

WHY FULL AND WHY ONLY 50 STRUCTURES. The compression question -- how many bins, which merges,
whether distribution shape matters at all beyond s/mean/spread -- cannot be answered by reasoning
about the weight curve. It is answered by seeing which inputs a correction head actually needs.
So this writes the uncompressed distribution for a small stratified set, the head is overfit on
it, and the ablation that still fits decides the format for the full 1,088-interface run. Writing
a compressed cache first would be guessing, and the guess is unrecoverable without re-running.

NOTHING EXPENSIVE IS RECOMPUTED. The cached trunk npz already holds z_trunk, s_trunk, s_inputs and
every feature mask the confidence head needs, so this runs the head ALONE on cached inputs -- no
trunk forward, no MSA. It is cross_trunk_iptm.py with the diagonal only and the PAE kept instead
of discarded; run_confidence_head is called with exactly the arguments poseblind_iptm.pae_for
uses, because that call is the one every ipTM in this project came through.

WHAT IS STORED, per (interface, seed), for all 15 poses:
    ab_ag   [15, n_ab, n_ag, 64]  fp16   probabilities, antibody rows x antigen columns
    ag_ab   [15, n_ag, n_ab, 64]  fp16   the other direction -- NOT redundant, see below
    iptm    [15]                         recomputed through RKL.iptm, for the round-trip check
    row_mean[15, n_ab+n_ag]       fp32   each row's mean over its cross-chain partners
    argmax_row [15]                      which row won the max
    plus asym ids, chain letters, token indices of each side, bin edges, model name.

BOTH DIRECTIONS, because the score's max runs over rows in BOTH chains: iptm[i] averages over
partners in the other chain and i ranges over everything in the masked pair, so a candidate whose
winning row sits in the antigen cannot be reproduced from the antibody-rows block alone.

PROBABILITIES, NOT LOGITS. softmax is applied here so the stored array is bounded in [0,1] and
fp16 costs nothing in precision; logits would need fp32 and are only ever used through softmax.

ONE FILE PER (interface, seed) is the natural unit: one trunk load, 15 poses, ~165 MB. A file that
exists is skipped, so the run resumes after a crash without a manifest.
"""
import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

from cross_trunk_iptm import pose_bank  # noqa: E402  (same bank, same sample-id convention)


def cif_bank(fold, pdb, seed):
    """{sample id: coords} for poses 0-4, read from the ORIGINAL cifs rather than the trunk.

    WHY THIS EXISTS. pose_bank takes poses 0-4 from the trunk npz's ci_coordinate, which was
    written by a LATER pass than the inference run that produced the DockQ labels. Diffusion is
    not bit-reproducible on CUDA, so some of those poses came back identical and some did not --
    and where they differ, the PAE computed here describes one geometry while the label describes
    another. Poses 100+ are unaffected: they are read from their own stored npz, which is the
    artefact itself.

    The cifs under <fold>/poses/<pdb>/<seed>-<hash>/predictions/ ARE the coordinates the labels
    were measured on, so reading them removes the mismatch at the source instead of recomputing
    400 labels to match the wrong geometry.

    ATOM ORDER IS THE CIF'S FILE ORDER, which is the same order substitute() in
    dockq_poses_extra.py writes coordinates back in (chain, then residue, then atom). That
    equivalence is what makes a cif interchangeable with a coords array here.
    """
    import gemmi
    import numpy as np
    hit = glob.glob(os.path.join(fold, "poses", pdb, f"{seed}-*"))
    if len(hit) != 1:
        return {}
    out = {}
    for f in sorted(glob.glob(os.path.join(hit[0], "predictions", f"{pdb}_sample_*.cif"))):
        try:
            i = int(os.path.basename(f).rsplit("_", 1)[1][:-4])
        except ValueError:
            continue
        st = gemmi.read_structure(f)
        st.setup_entities()
        out[i] = np.asarray([[a.pos.x, a.pos.y, a.pos.z]
                             for ch in st[0] for res in ch for a in res], dtype=np.float32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--structures", required=True,
                    help="file with one pdb id per line, or a comma-separated list")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--extra", action="append",
                    default=[f"{ROOT}/training/fold/poses_extra:100",
                             f"{ROOT}/training/fold/poses_extra2:105"])
    ap.add_argument("--seeds", type=int, default=15, help="lowest N seeds per structure")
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
    ap.add_argument("--originals-from-cif", action="store_true",
                    help="read poses 0-4 from the original prediction cifs instead of the "
                         "trunk's ci_coordinate, so the PAE describes the same coordinates the "
                         "DockQ labels were measured on")
    ap.add_argument("--dry", action="store_true",
                    help="resolve everything and print the plan, launch nothing on the card")
    a = ap.parse_args()

    # SPLIT ON WHITESPACE AS WELL AS COMMAS. A space-separated list pasted on the command line
    # became one 249-character token, matched nothing, and the run then built the model and
    # exited 0 with "DONE 0 file(s)" -- minutes of card time to report success at doing nothing.
    pdbs = ([l.strip() for l in open(a.structures) if l.strip()]
            if os.path.exists(a.structures) else a.structures.replace(",", " ").split())
    os.makedirs(a.out_dir, exist_ok=True)

    import numpy as np
    import rank_loss as RKL
    roles_join = RKL.load_roles(a.roles)
    ifaces = {}
    with open(a.pool_csv) as fh:
        for r in csv.DictReader(fh):
            if r["pdb"] not in pdbs:
                continue
            ifc = f"{r['pdb']}_{r['chain1']}{r['chain2']}"
            pr = RKL.parse_iface(ifc, roles_join)
            if pr is not None:
                ifaces.setdefault(r["pdb"], []).append((ifc, (int(pr[1][0]), int(pr[1][1]))))
    missing = [p for p in pdbs if p not in ifaces]
    todo = []
    for p in sorted(ifaces):
        seeds = sorted(int(os.path.basename(q)[5:-4])
                       for q in __import__("glob").glob(f"{a.fold}/trunks/{p}/free_*.npz"))[:a.seeds]
        for s in seeds:
            for ifc, pr in ifaces[p]:
                dst = os.path.join(a.out_dir, f"{ifc}__{s}.npz")
                if not os.path.exists(dst):
                    todo.append((p, s, ifc, pr, dst))
    print(f"{len(pdbs)} structure(s) requested, {len(ifaces)} resolved, "
          f"{len(missing)} with no interface in the pool" + (f": {missing}" if missing else ""))
    print(f"{len(todo):,} (interface, seed) file(s) to write into {a.out_dir}")
    # REFUSE RATHER THAN SUCCEED AT NOTHING, the way cross_trunk_iptm.py:133 does. An empty plan
    # means the ids were mis-parsed or the pool csv does not hold them, and both are worth
    # finding out before the model loads rather than after.
    if not todo and not a.dry:
        raise SystemExit(f"STOP: nothing to do. {len(pdbs)} id(s) given, {len(ifaces)} resolved "
                         f"to an interface in {a.pool_csv}. Either every file already exists or "
                         f"the id list did not parse.")
    if a.dry:
        for row in todo[:6]:
            print(f"    {row[2]} seed {row[1]} -> {os.path.basename(row[4])}")
        print(f"    ... DRY: nothing launched")
        return 0

    import torch
    import phase_j_build_cache as BC
    import phase_j_dataset as DS
    import phase_j_rescore_cache as RC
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
    print("model up; pose pathway intact, PAE kept", flush=True)

    import collections
    by_unit = collections.defaultdict(list)
    for p, s, ifc, pr, dst in todo:
        by_unit[(p, s)].append((ifc, pr, dst))

    done = 0
    # ONE FEATURISATION PER STRUCTURE, not per seed. The crop, the features and s_inputs are per
    # structure and shared by every seed of it -- rediffuse_batch.py:6 documents the same choice
    # and implements it at line 296. Rebuilding per seed would build the dataset item, MSA and
    # templates included, 750 times instead of 50. by_unit is sorted by (pdb, seed), so caching
    # the current pdb is enough and nothing is held for a structure already past.
    cur_pdb, feat, cpu_feat = None, None, None
    for (pdb, seed), jobs in sorted(by_unit.items()):
        if pdb != cur_pdb:
            feat = train[byp[pdb][0]]["input_feature_dict"]
            feat = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in feat.items()}
            feat = model.relative_position_encoding.generate_relp(feat)
            feat = update_input_feature_dict(feat)
            cpu_feat = {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in feat.items()}
            cur_pdb = pdb
        up = os.path.join(a.fold, "trunks", pdb, f"free_{seed}.npz")
        host = RC.read_unit_host(up, memmap=1)
        fh_, s_inputs, s_trunk, zt, _poses, _nc = RC.unit_from_host(host, dev)
        BC.check_alignment({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                            for k, v in fh_.items()}, cpu_feat, pdb)
        bank = pose_bank(a.fold, pdb, seed, a.extra)
        if a.originals_from_cif:
            cb = cif_bank(a.fold, pdb, seed)
            miss = [k for k in bank if k < 5 and k not in cb]
            if miss:
                raise SystemExit(f"STOP: {pdb} seed {seed} has no cif for pose(s) {miss}. "
                                 f"--originals-from-cif cannot silently fall back to the trunk "
                                 f"coordinates, which is the thing it exists to avoid.")
            for k, v in cb.items():
                if k in bank:
                    if v.shape != bank[k].shape:
                        raise SystemExit(f"STOP: {pdb} seed {seed} pose {k}: cif has "
                                         f"{v.shape} atoms, trunk has {bank[k].shape}")
                    bank[k] = v
        pids = sorted(bank)
        asym = feat["asym_id"].reshape(-1).long()

        # THE ROW MASKS ARE PER (unit, interface) AND DO NOT DEPEND ON THE POSE, so they are
        # built once here rather than 15 times inside the loop. Same construction as
        # rank_loss.iptm_pooled: live rows are has_frame and non-ligand; a row's targets are the
        # cross-chain tokens of this pair.
        import pae_row_weight as rw
        from protenix.model import sample_confidence as SC
        bp = SC.get_bin_params(mcfg.loss.pae)
        hf = feat["has_frame"].reshape(-1).bool()
        lig = (torch.zeros_like(feat["asym_id"]).scatter_add(
            0, feat["atom_to_token_idx"], feat["is_ligand"].long()) > 0).reshape(-1)
        live = hf & (~lig)
        tm_of, npt_of = {}, {}
        for ifc, pr, _d in jobs:
            i_, j_ = pr
            tokm = (asym == i_) | (asym == j_)
            arow = asym[live]
            tm_of[ifc] = (tokm.unsqueeze(0) & (arow.unsqueeze(1) != asym.unsqueeze(0))
                          & ((arow == i_) | (arow == j_)).unsqueeze(1))
            npt_of[ifc] = int(tokm.sum())
        # THE INDEX ARRAYS ARE SAVED, because row_mean/row_keep/argmax_row are in LIVE-ROW order
        # while ab_ag is in chain-pr[0] token order, and nothing else in the file maps between
        # them. On this set live happens to be all-True so the two coincide, but a reader cannot
        # know that from the file, and the obvious reading of argmax_row as "a row of ab_ag" is
        # wrong in general.
        idx_of = {ifc: dict(live_idx=np.flatnonzero(live.detach().cpu().numpy()),
                            rows_idx=np.flatnonzero((asym == pr[0]).detach().cpu().numpy()),
                            cols_idx=np.flatnonzero((asym == pr[1]).detach().cpu().numpy()))
                  for ifc, pr, _d in jobs}
        acc = {ifc: {"ab_ag": [], "ag_ab": [], "iptm": [], "row_mean": [], "row_keep": [],
                     "argmax_row": []} for ifc, _pr, _d in jobs}
        for pid in pids:
            x = torch.as_tensor(np.asarray(bank[pid])[None], dtype=torch.float32, device=dev)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _pl, pae, _pd, _rs = model.run_confidence_head(
                    input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=zt,
                    pair_mask=None, x_pred_coords=x,
                    triangle_multiplicative=mcfg.triangle_multiplicative,
                    triangle_attention=mcfg.triangle_attention,
                    inplace_safe=False, chunk_size=None)
            lg = pae.detach().float()
            one = (lg[0:1] if lg.dim() == 4 else lg[0][0:1]).to(dev)
            prob = torch.softmax(one[0], dim=-1)                 # [N_tok, N_tok, 64]
            for ifc, pr, _dst in jobs:
                m1 = (asym == pr[0]); m2 = (asym == pr[1])
                acc[ifc]["ab_ag"].append(prob[m1][:, m2].to(torch.float16).cpu().numpy())
                acc[ifc]["ag_ab"].append(prob[m2][:, m1].to(torch.float16).cpu().numpy())
                # ipTM COMES FROM row_t, NOT FROM A VENDOR CALL PER POSE PER INTERFACE.
                # RKL.iptm delegates to calculate_chain_based_ptm, which rebuilds the WHOLE
                # chain-pair matrix plus chain_ptm and chain_iptm every call -- three identical
                # full computations per pose on a 3-interface structure, 85,050 calls across this
                # set where 22,950 would do. max(row_t over kept rows) reproduces it exactly
                # (verified on 8u4q's real masks, |d| = 0.00e+00 on both of its pairs), and row_t
                # is computed here anyway. One vendor call per (interface, seed) is kept below as
                # a cross-check so the identity is asserted on real data rather than trusted.
                # ROW VALUES COME FROM pae_row_weight.row_t, NOT A SECOND SPELLING OF THE
                # ARITHMETIC. That function is pinned against Protenix's own calculate_iptm by
                # run_logging/test_pae_row_weight.py, so the saved rows reproduce the score
                # instead of approximating it -- and the max of the kept rows must equal the
                # ipTM stored beside them, which is the round-trip check the plan asks for.
                t, cnt = rw.row_t(one, live, tm_of[ifc], n_pair_tokens=npt_of[ifc],
                                  min_bin=bp["min_bin"], max_bin=bp["max_bin"])
                if t is None:
                    raise SystemExit(f"STOP: row_t returned None for {ifc} seed {seed} pose "
                                     f"{pid}. It does that only when live is empty, which is "
                                     f"pose-independent, so a None here means the masks changed "
                                     f"mid-unit and the saved arrays would misalign with poses.")
                tt = t.reshape(-1).float()
                keep = cnt.reshape(-1) > 0
                acc[ifc]["row_mean"].append(tt.cpu().numpy())
                acc[ifc]["row_keep"].append(keep.cpu().numpy())
                acc[ifc]["argmax_row"].append(int(tt.masked_fill(~keep, -1e9).argmax()))
                acc[ifc]["iptm"].append(float(tt[keep].max()) if bool(keep.any())
                                        else float("nan"))
                if pid == pids[0]:
                    ref = RKL.iptm(one, feat, mcfg, pr)
                    got = acc[ifc]["iptm"][-1]
                    if ref is not None and abs(float(ref) - got) > 1e-4:
                        raise SystemExit(
                            f"STOP: {ifc} seed {seed} pose {pid}: ipTM from row_t is {got:.6f} "
                            f"but the vendor path gives {float(ref):.6f}. The row values would "
                            f"not reproduce the score they are saved beside.")
            del x, lg, one, prob
        for ifc, pr, dst in jobs:
            d = acc[ifc]
            # ATOMIC WRITE. np.savez creates the file and then streams arrays into it, and the
            # resume check is os.path.exists -- so a kill, an OOM or a quota hit inside a write
            # window of several seconds (360 of these files are over 200 MB) leaves a truncated
            # zip that every later pass skips forever. np.load raises BadZipFile on it, which
            # surfaces hours later in the consumer instead of here. Writing to a temp name and
            # renaming is atomic on one filesystem, so a partial file is never named dst.
            # THE TEMP NAME MUST END IN .npz: np.savez appends the extension when it is absent,
            # so dst + ".tmp" was written as dst + ".tmp.npz" and os.replace looked for a file
            # that never existed. Crashed on the first record of the first run.
            tmp = dst[:-4] + ".tmp.npz"
            np.savez(tmp, pdb=pdb, iface=ifc, seed=seed, poses=np.asarray(pids),
                     n_token=int(asym.shape[0]), **idx_of[ifc],
                     asym=np.asarray(pr), bins=np.asarray([bp["min_bin"], bp["max_bin"], bp["no_bins"]], dtype=np.float64),
                     model=a.model_name,
                     ab_ag=np.stack(d["ab_ag"]), ag_ab=np.stack(d["ag_ab"]),
                     iptm=np.asarray(d["iptm"], dtype=np.float32),
                     **({"row_mean": np.stack(d["row_mean"]),
                         "row_keep": np.stack(d["row_keep"]),
                         "argmax_row": np.asarray(d["argmax_row"])} if d["row_mean"] else {}))
            os.replace(tmp, dst)
            done += 1
            print(f"  [{done}/{len(todo)}] {os.path.basename(dst)}  "
                  f"{os.path.getsize(dst)/1e6:.0f} MB  iptm {np.nanmin(d['iptm']):.3f}-"
                  f"{np.nanmax(d['iptm']):.3f}", flush=True)
        del fh_, s_inputs, s_trunk, zt, host
        torch.cuda.empty_cache()
    print(f"DONE {done} file(s) -> {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
