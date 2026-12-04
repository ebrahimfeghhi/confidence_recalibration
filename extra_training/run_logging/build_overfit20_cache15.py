#!/usr/bin/env python
"""WIDEN A TRAINING UNIT'S CACHE FROM 5 CANDIDATES TO 15, INTO NEW DIRECTORIES.

WHAT WAS MISSING. A cached training unit is (pdb, seed) -- a "blueprint" -- and the trainer reads
two npz per unit: <root>/trunks/<pdb>/free_<seed>.npz (the frozen stage's output) and
<root>/labels/<pdb>/free_<seed>.npz (the label). Both were written when a unit had 5 candidates,
so both hold exactly 5 slots. The free15 pool has 15: samples 0-4 plus 100..109. The extra ten
were generated later, their coordinates saved under poses_extra/poses_extra2 and their DockQ
measured, but they were never written into these two caches and nothing under phases/ reads them.

NEW DIRECTORIES, NEVER THE ORIGINALS. Output goes to <root>/trunks15 and <root>/labels15. The
originals are opened read-only and their size + mtime_ns + sha256 are recorded before anything is
written and re-checked afterwards (--verify-only re-runs just that half).

EVERY LOOKUP IS KEYED ON THE SAMPLE ID, NEVER ON A ROW POSITION. A label's `sample_index` is a
permutation -- 99.2% of them are -- so slot k is not sample k. Rows are addressed through
run_logging/label_index.py, the only sanctioned reader, and the pose coordinates come from
cross_trunk_iptm.pose_bank, which is keyed by sample id by construction (and is the same bank
run_logging/pae_cache.py uses, so the sample-id convention is one convention).

THE LABEL FOR THE TEN NEW SLOTS IS RECOMPUTED, NOT REPLICATED, and that is the main thing this
script does differently from the obvious plan. `label_coordinate` is the ground truth permuted to
match each prediction, and there is a measured fact that the permutation never moves a TOKEN
REPRESENTATIVE atom (phases/phase_k_train.py:1053, run_logging/label_index.py:73, measured by
run_logging/check_pae_label_shared.py). That fact is true and was re-verified here on all 20 of
these units: 0.000000 A over both the PAE and the distogram representative atoms. It does NOT
extend to the whole array. Measured on these same 20 units, every one of them moves between 14
and 754 SHARED-RESOLVED atoms by up to 2.59 A -- the symmetric side-chain swaps (Asp OD1/OD2,
Phe/Tyr ring carbons: ~2.5 A is exactly that distance) -- and 11 of 20 also differ in
`label_coordinate_mask`. So replicating candidate 0's label into the new slots would be an
approximation, exact only for a representative-atom loss.

It does not have to be an approximation. phase_j_build_cache gets the per-pose label from
SymmetricPermutation.permute_label_to_match_mini_rollout over the dataset item, that call is pure
CPU and costs ~0.02 s per pose, and recomputing it here reproduces the cached rows for samples 0-4
BIT-IDENTICALLY. That reproduction is asserted per unit before the new slots are trusted: if the
five we can check come back exactly, the ten we cannot check came through the same call on the
same dataset item. No label is fabricated and no unit is dropped.

WHICH PREP INPUTS BUILT A UNIT IS READ OUT OF ITS OWN FINGERPRINT, not retyped. The stored
`fingerprint` carries cif=, bio=, idx= and trunk= SHAs, so each candidate (indices, bio_dir,
mmcif_dir) triple is scored against it and the one that matches is used. That is how the two
trees are told apart as well: nine of these structures are TRAINING units under training/fold,
and 9vca is a VALIDATION unit whose caches live under validation/fold. Output mirrors the source
root rather than relocating a validation structure into the training tree.

ATOM ORDER IS ASSERTED, NOT ASSUMED, because getting it wrong is silent. Two independent checks:
the extra batches' own `atom_to_token_idx` and `asym_id` must equal the trunk's `ci_feat_*`
counterparts exactly, and for samples that exist in BOTH the trunk and the original prediction
cifs (which dockq_poses_extra.py's substitute() writes back in chain-then-residue-then-atom order,
the cif's own file order) the coordinates must agree. The second check is the one that pins the
ordering of what gets inserted; see pae_cache.cif_bank, which is reused here rather than respelled.

ALSO EMITTED: overfit20_quality.csv, each candidate's DockQ keyed by (pdb, interface, seed,
sample), read from the DockQ stores of the unit's own root. A missing cell is reported, never
filled.
"""
import argparse
import copy
import json
import csv
import gzip
import hashlib
import os
import sys
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

import numpy as np  # noqa: E402

import label_index as LI  # noqa: E402  the only sanctioned row <-> sample reader
import pae_cache  # noqa: E402  cif_bank, for the atom-ordering check
import phase_j_build_cache as BC  # noqa: E402
import phase_k_eval as PKE  # noqa: E402
from cross_trunk_iptm import pose_bank  # noqa: E402  same bank, same sample-id convention

# The ONLY per-candidate arrays. Everything else in either npz is topology shared by all
# candidates and is copied through byte-identically.
TRUNK_PER_CAND = ("ci_coordinate",)
# copy_arrangement IS PER CANDIDATE. The resolver picks one arrangement per pose, so a single
# shared value would be wrong the moment two poses of a blueprint resolve differently -- and on
# 2vyr/500000 they can. Listing it here is what makes the writer give it one row per candidate
# instead of copying a stale shared array through.
LABEL_PER_CAND = ("label_coordinate", "label_coordinate_mask", "sample_index",
                  "copy_arrangement")

# Candidate prep triples, scored against each unit's stored fingerprint. Order is irrelevant; a
# unit that matches none is refused, and a unit that matches more than one is refused as
# ambiguous unless the matches agree on all three paths' CONTENT (they then build the same label).
PREP_CANDIDATES = [
    ("training/prep/all857_indices.csv", "training/prep/job_bioassembly", "training/prep/job_cifs"),
    ("training/prep/job_indices.csv", "training/prep/job_bioassembly", "training/prep/job_cifs"),
    ("validation/prep/val83_indices.csv", "validation/prep/job_bioassembly",
     "validation/prep/job_cifs"),
    ("validation/prep/job_indices.csv", "validation/prep/job_bioassembly",
     "validation/prep/job_cifs"),
]


def stat_fp(path):
    """size + mtime_ns + sha256 of a file. The proof an original was not touched."""
    st = os.stat(path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return dict(size=st.st_size, mtime_ns=st.st_mtime_ns, sha256=h.hexdigest())


def read_blueprints(path):
    """[(pdb, interface, seed)] from the blueprint csv. Refuses a duplicate (pdb, seed)."""
    out, seen = [], set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            pdb, seed = r["structure"].strip(), int(r["seed"])
            if (pdb, seed) in seen:
                raise SystemExit(f"STOP: {pdb}/{seed} appears twice in {path}; one unit cannot "
                                 f"have two interfaces here without the quality csv's key "
                                 f"becoming ambiguous.")
            seen.add((pdb, seed))
            out.append((pdb, r["interface"].strip(), seed))
    if not out:
        raise SystemExit(f"STOP: no rows in {path}")
    return out


def resolve_unit(pdb, seed, roots):
    """(root, prep) for one unit, both read out of the data rather than passed in.

    The root is whichever one holds the unit's trunk AND label. The prep triple is whichever
    candidate reproduces the label's own stored cif/bio/idx/trunk fingerprint fields -- the label
    says what it was built from, so nothing has to be remembered or retyped.
    """
    hits = [r for r in roots
            if os.path.exists(os.path.join(r, "trunks", pdb, f"free_{seed}.npz"))
            and os.path.exists(os.path.join(r, "labels", pdb, f"free_{seed}.npz"))]
    if len(hits) != 1:
        raise SystemExit(f"STOP: {pdb}/free_{seed} has a trunk+label in {len(hits)} of the "
                         f"{len(roots)} root(s) given ({hits}); it must be in exactly one.")
    root = hits[0]
    tp = os.path.join(root, "trunks", pdb, f"free_{seed}.npz")
    with np.load(os.path.join(root, "labels", pdb, f"free_{seed}.npz"), allow_pickle=True) as z:
        want = dict(f.split("=", 1) for f in str(z["fingerprint"]).split("|"))
    good = []
    for idx, bio, cif in PREP_CANDIDATES:
        a = types.SimpleNamespace(indices=os.path.join(ROOT, idx), bio_dir=os.path.join(ROOT, bio),
                                  mmcif_dir=os.path.join(ROOT, cif))
        if not (os.path.exists(a.indices) and os.path.isdir(a.mmcif_dir)):
            continue
        try:
            got = dict(f.split("=", 1)
                       for f in BC.unit_content_fingerprint(a, pdb, tp).split("|"))
        except Exception:                                               # noqa: BLE001
            continue
        if all(got.get(k) == want.get(k) for k in ("cif", "bio", "idx", "trunk")):
            good.append(a)
    if not good:
        raise SystemExit(f"STOP: {pdb}/free_{seed}: no candidate prep triple reproduces the "
                         f"label's stored fingerprint fields (cif/bio/idx/trunk). Its label was "
                         f"built from inputs this script does not know about, and guessing one "
                         f"would build a label against different ground truth.")
    return root, good[0]


def extra_specs(root, extras):
    """pose_bank's DIR:BASE specs, resolved under this unit's own root."""
    out = []
    for spec in extras:
        rel, base = spec.rsplit(":", 1)
        out.append(f"{os.path.join(root, rel)}:{base}")
    return out


def check_order(root, pdb, seed, trunk_z, bank, extras, tol, margin):
    """ASSERT the atom axis of everything in `bank` is ci_coordinate's atom axis.

    Getting this wrong is silent -- the arrays all have the right shape and the loss still runs --
    so it is asserted on real coordinates rather than reasoned about.

    CHECK 1, EXACT. Each extra batch npz carries its own atom_to_token_idx and asym_id. Those are
    per-atom/per-token index arrays, so if they equal the trunk's ci_feat_ counterparts element for
    element, the batch was featurised in the trunk's atom order.

    CHECK 2, ON COORDINATES. Samples 0-4 exist in the trunk AND in the original prediction cifs,
    whose file order (chain, then residue, then atom) is the order dockq_poses_extra.substitute()
    writes coordinates back in -- the equivalence that makes a cif interchangeable with a coords
    array. pae_cache.cif_bank reads them. A sample whose cif agrees with the trunk to within `tol`
    pins the ordering; AT LEAST ONE must. The rest may genuinely differ in VALUE, because the
    trunk's poses 0-4 were written by a later pass than the inference run and diffusion is not
    bit-reproducible on CUDA (pae_cache.cif_bank's docstring), so a per-sample disagreement is
    reported, not fatal -- but it has to be a whole-pose disagreement, not a reordering: a
    reordered array would be far from the cif on nearly every atom while a re-draw moves the pose
    as a body, so a sample is additionally required to be either within `tol` or beyond `margin`.
    """
    notes = []
    ci = np.asarray(trunk_z["ci_coordinate"])
    for spec in extras:
        d, _base = spec.rsplit(":", 1)
        p = os.path.join(d, pdb, f"free_{seed}.npz")
        if not os.path.exists(p):
            raise SystemExit(f"STOP: {pdb}/free_{seed}: no extra pose batch at {p}")
        with np.load(p, allow_pickle=True) as z:
            for tk, ek in (("ci_feat_atom_to_token_idx", "atom_to_token_idx"),
                           ("ci_feat_asym_id", "asym_id")):
                if ek not in z.files:
                    raise SystemExit(f"STOP: {p} has no {ek}, so its atom order cannot be "
                                     f"checked against the trunk's.")
                if not np.array_equal(np.asarray(trunk_z[tk]).reshape(-1).astype(np.int64),
                                      np.asarray(z[ek]).reshape(-1).astype(np.int64)):
                    raise SystemExit(f"STOP: {p}: {ek} differs from the trunk's {tk}. The extra "
                                     f"poses are not in ci_coordinate's atom order and inserting "
                                     f"them would scramble the coordinates silently.")
            if np.asarray(z["coords"]).shape[1:] != ci.shape[1:]:
                raise SystemExit(f"STOP: {p}: coords are {np.asarray(z['coords']).shape}, the "
                                 f"trunk's ci_coordinate is {ci.shape}")
    cb = pae_cache.cif_bank(root, pdb, seed)
    shared = sorted(k for k in cb if k in bank)
    if not shared:
        raise SystemExit(f"STOP: {pdb}/free_{seed}: no sample is present in both the trunk and "
                         f"the prediction cifs, so the atom ORDER of the inserted poses is "
                         f"unchecked. That failure is silent and this script will not take it.")
    pinned, devs = [], {}
    for k in shared:
        if cb[k].shape != bank[k].shape:
            raise SystemExit(f"STOP: {pdb}/free_{seed} sample {k}: cif has {cb[k].shape} atoms, "
                             f"the bank has {bank[k].shape}")
        d = float(np.abs(np.asarray(cb[k], dtype=np.float64)
                         - np.asarray(bank[k], dtype=np.float64)).max())
        devs[k] = d
        if d <= tol:
            pinned.append(k)
        elif d < margin:
            raise SystemExit(
                f"STOP: {pdb}/free_{seed} sample {k}: max |cif - bank| is {d:.4f} A -- past the "
                f"{tol} A a cif's three decimals allow but inside the {margin} A a genuine "
                f"re-draw would move. That is the signature of a REORDERING, not another draw.")
    if not pinned:
        raise SystemExit(f"STOP: {pdb}/free_{seed}: no sample agrees with its cif to within "
                         f"{tol} A (deviations {devs}), so nothing pins the atom order.")
    notes.append(f"order pinned by sample(s) {pinned} (max |cif-bank| "
                 f"{max(devs[k] for k in pinned):.6f} A); "
                 f"re-drawn: {{{', '.join(f'{k}:{devs[k]:.2f}A' for k in shared if k not in pinned)}}}")
    return notes


def label_invariance(lab):
    """The pose-invariance the obvious plan rests on, measured rather than assumed.

    Returns a dict. `full_shared_resolved` is the claim as usually stated -- label_coordinate[i]
    vs label_coordinate[0] -- restricted to atoms resolved in BOTH, because an UNRESOLVED
    coordinate is not supervised and comparing it is meaningless (it is what produced the 46-323 A
    numbers on these units). `pae_rep` and `dist_rep` are the same thing over the per-token
    representative atoms, which is what the measured 0.000000 fact actually covers.
    """
    c = np.asarray(lab["label_coordinate"])
    m = np.asarray(lab["label_coordinate_mask"]).astype(bool)
    pae = np.asarray(lab["lf_pae_rep_atom_mask"]).reshape(-1).astype(bool)
    dis = np.asarray(lab["lf_distogram_rep_atom_mask"]).reshape(-1).astype(bool)
    o = dict(full_exact=True, full_shared_resolved=0.0, n_moved_shared=0, mask_diff=0,
             pae_rep=0.0, dist_rep=0.0, rep_mask_equal=True, unresolved_max=0.0)
    for j in range(1, c.shape[0]):
        sh = m[0] & m[j]
        d = np.linalg.norm(c[0] - c[j], axis=-1)
        o["full_exact"] &= bool(np.array_equal(c[j], c[0]) and np.array_equal(m[j], m[0]))
        o["full_shared_resolved"] = max(o["full_shared_resolved"], float(d[sh].max()) if sh.any() else 0.0)
        o["n_moved_shared"] += int((d[sh] > 1e-6).sum())
        o["mask_diff"] += int((m[j] != m[0]).sum())
        if (~sh).any():
            o["unresolved_max"] = max(o["unresolved_max"], float(d[~sh].max()))
        for key, rep in (("pae_rep", pae), ("dist_rep", dis)):
            s = sh & rep
            if s.any():
                o[key] = max(o[key], float(d[s].max()))
        o["rep_mask_equal"] &= bool(np.array_equal(m[0] & pae, m[j] & pae)
                                    and np.array_equal(m[0] & dis, m[j] & dis))
    return o


def build_unit(pdb, iface, seed, root, prep, extras, dsctx, a):
    """Write one unit's trunks15 + labels15. Returns a report dict."""
    rel = os.path.relpath(root, ROOT)
    tp = os.path.join(root, "trunks", pdb, f"free_{seed}.npz")
    lp = os.path.join(root, "labels", pdb, f"free_{seed}.npz")
    # THE REFERENCE THE ASSERT BELOW COMPARES AGAINST. It must be built by the same code path, so
    # with the resolver in place it is the resolver-built 5-pose labels, not the vendor-built
    # originals -- against those the two units with interchangeable copies would differ BY DESIGN
    # and the assert would reject the very change it is meant to let through.
    lrp = os.path.join(root, a.label_ref_dir, pdb, f"free_{seed}.npz")
    tdst = os.path.join(root, f"trunks{a.suffix}", pdb, f"free_{seed}.npz")
    ldst = os.path.join(root, f"labels{a.suffix}", pdb, f"free_{seed}.npz")
    rep = dict(pdb=pdb, iface=iface, seed=seed, root=rel, trunk_out=tdst, label_out=ldst)

    trunk_z = np.load(tp, allow_pickle=True)
    lab = np.load(lp, allow_pickle=True)
    if not os.path.exists(lrp):
        raise SystemExit(f"STOP: {pdb}/free_{seed}: no label reference at {lrp}; build the "
                         f"5-pose labels through phase_j_build_cache --out-dir "
                         f"<root>/{a.label_ref_dir} first")
    lab_ref = np.load(lrp, allow_pickle=True)
    si_old = LI.sample_index_array(lab)
    ci_old = np.asarray(trunk_z["ci_coordinate"])
    if ci_old.shape[0] != len(si_old) or int(lab["n_pose"]) != len(si_old):
        raise SystemExit(f"STOP: {pdb}/free_{seed}: ci_coordinate has {ci_old.shape[0]} slots, "
                         f"sample_index has {len(si_old)}, n_pose is {int(lab['n_pose'])}")

    espec = extra_specs(root, extras)
    bank = pose_bank(root, pdb, seed, espec)
    want = sorted(set(si_old) | {int(b.rsplit(':', 1)[1]) + i for b in espec for i in range(5)})
    if sorted(bank) != want:
        raise SystemExit(f"STOP: {pdb}/free_{seed}: the bank holds {sorted(bank)}, expected "
                         f"{want}")
    if len(bank) != a.n_cand:
        raise SystemExit(f"STOP: {pdb}/free_{seed}: {len(bank)} candidate(s) in the bank, "
                         f"--n-cand is {a.n_cand}")
    rep["order"] = check_order(root, pdb, seed, trunk_z, bank, espec, a.order_tol, a.order_margin)
    rep["invariance"] = label_invariance(lab)

    # THE NEW SLOT ORDER. Sorted sample ids, so slot k of the new file is want[k] -- the trap the
    # old files carry (row != sample) is not reproduced, and label_index still works either way.
    si_new = np.asarray(want, dtype=np.asarray(lab["sample_index"]).dtype)

    # --- the exact per-candidate label, recomputed for all 15 and asserted on the 5 we can check
    item = dsctx["item"](pdb, prep)
    feat_ds, label_dict, label_full = (item["input_feature_dict"], item["label_dict"],
                                       item["label_full_dict"])
    _z, feat_npz, _poses = BC.load_trunk(tp)
    BC.check_alignment(feat_npz, feat_ds, pdb)
    import torch
    from protenix.utils.permutation import atom_permutation
    import copy_resolver as CR
    # THE COPY ARRANGEMENT IS THE RESOLVER'S, exactly as in phase_j_build_cache. The vendor call
    # that stood here ran and never permuted: it returned deposit order on all 60 ambiguous
    # candidates of this very set, so an identical chain's truth could feed the wrong model chain.
    # Note it CANNOT simply be called after the resolver -- its chain step rebuilds the
    # coordinates from `label_full`, discarding whatever the resolver assigned -- so the atom step
    # is invoked directly, with the wrapper's own arguments.
    cfg = dsctx["cfg"](prep)
    pairs = dsctx["pairs"](pdb, root)
    lc, lm, carr = [], [], []
    for sid in want:
        pose = np.asarray(bank[sid])
        x = torch.as_tensor(pose, dtype=torch.float32)[None]
        ld = copy.deepcopy(label_dict)
        res = CR.resolve(feat_ds, np.asarray(ld["coordinate"], dtype=np.float64),
                         np.asarray(ld["coordinate_mask"]).astype(bool),
                         pose.astype(np.float64), pairs)
        if not res.resolvable:
            raise SystemExit(f"STOP: {pdb}/free_{seed} sample {sid}: the copy arrangement is "
                             f"unresolvable ({res.why})")
        ld["coordinate"] = torch.as_tensor(res.coord, dtype=torch.float32)
        ld["coordinate_mask"] = torch.as_tensor(res.mask.astype(np.float32))
        apd, _log, _ = atom_permutation.run(
            pred_coord=x[0], true_coord=ld["coordinate"],
            true_coord_mask=ld["coordinate_mask"],
            ref_space_uid=feat_ds["ref_space_uid"], atom_perm_list=feat_ds["atom_perm_list"],
            permute_label=True, error_dir=None,
            global_align_wo_symmetric_atom=cfg.atom_permutation.global_align_wo_symmetric_atom)
        if cfg.atom_permutation.train.mini_rollout:
            ld.update(apd)
        lc.append(ld["coordinate"].detach().cpu().numpy().astype(np.float32))
        lm.append(ld["coordinate_mask"].detach().cpu().numpy().astype(np.uint8))
        carr.append(json.dumps({str(k): int(v) for k, v in sorted(res.arrangement.items())}))
    cif_pts, max_res_atoms = dsctx["cif"](pdb, prep)
    budget = dsctx["budget"](pdb, prep) * max_res_atoms
    lm, n_masked = BC.check_label(lc, lm, cif_pts, pdb, f"free_{seed}", tol=a.coord_tol,
                                 budget_atoms=budget)
    rep["atoms_masked"] = int(n_masked)
    lc_new, lm_new = np.stack(lc), np.stack(lm).astype(np.asarray(lab["label_coordinate_mask"]).dtype)
    carr_new = np.array(carr)

    # THE ASSERT THE TEN NEW LABELS REST ON. The five samples that already have a cached label must
    # come back bit-identical through this same call on this same dataset item. If they do, the ten
    # that cannot be checked came through the same code path on the same ground truth; if any one
    # does not, nothing here is trustworthy and no file is written.
    lc_old, lm_old = (np.asarray(lab_ref["label_coordinate"]),
                      np.asarray(lab_ref["label_coordinate_mask"]))
    bad = []
    for sid in si_old:
        k = want.index(sid)
        r = LI.row_of_sample(lab_ref, sid)
        if not (np.array_equal(lc_new[k], lc_old[r]) and np.array_equal(lm_new[k], lm_old[r])):
            sh = lm_new[k].astype(bool) & lm_old[r].astype(bool)
            bad.append((sid, float(np.linalg.norm(lc_new[k][sh] - lc_old[r][sh], axis=-1).max())
                        if sh.any() else float("nan"),
                        int((lm_new[k] != lm_old[r]).sum())))
    if bad:
        raise SystemExit(
            f"STOP: {pdb}/free_{seed}: the recomputed label does NOT reproduce the cached rows "
            f"for sample(s) {[b[0] for b in bad]} (max |d| over shared-resolved atoms "
            f"{[round(b[1], 6) for b in bad]} A, mask diffs {[b[2] for b in bad]}). The same call "
            f"on the same dataset item must return the same label; since it does not, the labels "
            f"it returns for samples with no cached row cannot be trusted either.")
    rep["recompute_reproduces_cached"] = True

    # --- write. Shared keys copied through; only the per-candidate arrays and n_pose change.
    # THE LABEL'S SHARED KEYS COME FROM THE REFERENCE, NOT THE ORIGINAL. `fingerprint` is one of
    # them, and copy_resolver.py is part of it, so copying the original's string would make this
    # file claim it was built by the code that preceded the resolver -- a label whose stated
    # provenance is false, which is worse than one with no provenance at all.
    for dst, src, per in ((tdst, trunk_z, TRUNK_PER_CAND), (ldst, lab_ref, LABEL_PER_CAND)):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        payload = {k: np.asarray(src[k]) for k in src.files if k not in per}
        if dst == tdst:
            payload["ci_coordinate"] = np.stack([np.asarray(bank[s], dtype=ci_old.dtype)
                                                 for s in want]).astype(ci_old.dtype)
        else:
            payload["label_coordinate"] = lc_new.astype(lc_old.dtype)
            payload["label_coordinate_mask"] = lm_new
            payload["sample_index"] = si_new
            payload["copy_arrangement"] = carr_new
            payload["n_pose"] = np.asarray(len(want),
                                              dtype=np.asarray(lab_ref["n_pose"]).dtype)
            # PROVENANCE, because `fingerprint` is copied through unchanged and its trunk= field
            # therefore names the 5-slot trunk, not the 15-slot one beside it. phase_k_train's
            # resolve_trunk matches a label to a trunk BY that field, so a reader given only the
            # copied string would bind this label to the old trunk. The recomputed string is
            # stored next to it rather than replacing it, so neither is lost.
            payload["fingerprint15"] = np.array(BC.unit_fingerprint(
                prep_ns(prep), pdb, tdst, *dsctx["code_loss"](prep)))
        tmp = dst + ".part"
        with open(tmp, "wb") as fh:
            (np.savez if dst == tdst else np.savez_compressed)(fh, **payload)
        os.replace(tmp, dst)                 # atomic: a reader never sees a half-written cache
        rep[("trunk_bytes" if dst == tdst else "label_bytes")] = os.path.getsize(dst)
    trunk_z.close(); lab.close()
    return rep


def prep_ns(prep):
    return prep


def verify_unit(pdb, seed, root, a):
    """Reload a written pair and assert everything the new file claims. Returns a report dict."""
    out = dict(pdb=pdb, seed=seed)
    for kind, per in (("trunks", TRUNK_PER_CAND), ("labels", LABEL_PER_CAND)):
        # THE LABEL IS VERIFIED AGAINST THE SAME REFERENCE THE BUILD ASSERTED AGAINST. Comparing
        # it to the vendor-built `labels` would demand bit-identity with the arrangement the
        # resolver exists to correct, so the two repaired units would fail here BY DESIGN while
        # every unchanged unit passed -- the check would reject only the change it is meant to
        # confirm. Trunks are untouched by the resolver and keep their own original.
        src = os.path.join(root, a.label_ref_dir if kind == "labels" else kind, pdb,
                           f"free_{seed}.npz")
        dst = os.path.join(root, f"{kind}{a.suffix}", pdb, f"free_{seed}.npz")
        o = np.load(src, allow_pickle=True)
        n = np.load(dst, allow_pickle=True)
        extra_keys = sorted(set(n.files) - set(o.files))
        missing = sorted(set(o.files) - set(n.files))
        if missing:
            raise SystemExit(f"STOP: {dst} is missing key(s) {missing} the original holds")
        for k in o.files:
            if k in per or k == "n_pose" or k in extra_keys:
                continue
            ov, nv = np.asarray(o[k]), np.asarray(n[k])
            if ov.dtype != nv.dtype or not np.array_equal(ov, nv):
                raise SystemExit(f"STOP: {dst}: shared key {k} is not bit-identical to the "
                                 f"original ({ov.dtype} {ov.shape} vs {nv.dtype} {nv.shape})")
        for k in per:
            if k == "sample_index":
                continue
            if np.asarray(n[k]).shape[0] != a.n_cand:
                raise SystemExit(f"STOP: {dst}: {k} has first dimension "
                                 f"{np.asarray(n[k]).shape[0]}, expected {a.n_cand}")
            # DTYPE IS COMPARED ONLY FOR A KEY THE ORIGINAL ACTUALLY HOLDS. copy_arrangement is
            # new in this file -- the originals predate the resolver -- so there is no original
            # dtype to match. Its shape is still checked above, which is the part that matters.
            if k not in o.files:
                continue
            if np.asarray(n[k]).dtype != np.asarray(o[k]).dtype:
                raise SystemExit(f"STOP: {dst}: {k} dtype {np.asarray(n[k]).dtype} != original "
                                 f"{np.asarray(o[k]).dtype}")
        if kind == "labels":
            if int(n["n_pose"]) != a.n_cand:
                raise SystemExit(f"STOP: {dst}: n_pose is {int(n['n_pose'])}, expected {a.n_cand}")
            si_new, si_old = LI.sample_index_array(n), LI.sample_index_array(o)
            if len(si_new) != a.n_cand or len(set(si_new)) != a.n_cand:
                raise SystemExit(f"STOP: {dst}: sample_index is {si_new}")
            out["sample_index"] = si_new
            # BY SAMPLE ID, NOT BY POSITION. The whole point of the file.
            for sid in si_old:
                r_o, r_n = LI.row_of_sample(o, sid), LI.row_of_sample(n, sid)
                for k in ("label_coordinate", "label_coordinate_mask"):
                    if not np.array_equal(np.asarray(o[k])[r_o], np.asarray(n[k])[r_n]):
                        raise SystemExit(f"STOP: {dst}: {k} for sample {sid} (original row "
                                         f"{r_o}, new slot {r_n}) is not bit-identical")
        else:
            # The trunk has no sample_index of its own; its slots are the LABEL's, so the
            # original's ci_coordinate row for a sample is found through the original label.
            ol = np.load(os.path.join(root, a.label_ref_dir, pdb, f"free_{seed}.npz"),
                         allow_pickle=True)
            nl = np.load(os.path.join(root, f"labels{a.suffix}", pdb, f"free_{seed}.npz"),
                         allow_pickle=True)
            for sid in LI.sample_index_array(ol):
                if not np.array_equal(np.asarray(o["ci_coordinate"])[LI.row_of_sample(ol, sid)],
                                      np.asarray(n["ci_coordinate"])[LI.row_of_sample(nl, sid)]):
                    raise SystemExit(f"STOP: {dst}: ci_coordinate for sample {sid} is not "
                                     f"bit-identical to the original's slot")
            ol.close(); nl.close()
        out[f"{kind}_extra_keys"] = extra_keys
        o.close(); n.close()
    return out


def quality_rows(units, roots, a):
    """[(pdb, interface, seed, sample, dockq)] per candidate, plus missing cells and disagreements.

    STORES ARE PER ROOT, AND THEIR PRECEDENCE IS EXPLICIT. A root holds more than one store that
    can answer for samples 0-4, and they do not always agree, so first-hit-wins over an ordered
    list rather than whatever a dict happened to iterate last:

      1. results.csv      -- the fold's own per-sample row, filtered to the free arm with no
                             donor pose. This is the store paper_v2/pose_agreement_free15 was
                             built from and it agrees with it on all 100 original cells.
      2. dockq_components.csv
                          -- the components table. Measured on this set, it DISAGREES with
                             results.csv and with free15 on 5 of those 100 cells (2vyr_BG/500000
                             samples 1-4 all read 0.027-0.028 against 0.019-0.023, and
                             7k7i_DO/500003 sample 4 reads 0.038 against 0.037), which looks like
                             a per-seed rather than a per-sample value on that unit. It is still
                             consulted, and a disagreement with the chosen store is REPORTED
                             rather than silently dropped or silently preferred.

    Samples 100-104 and 105-109 come from their own batch's dockq_extra.csv beside the poses, which
    is the only store that holds them.
    """
    store, order = {}, []

    def load(path, filt=None):
        if path in store or not os.path.exists(path):
            return
        d = {}
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if filt and not filt(r):
                    continue
                if not (r.get("dockq") or "").strip():
                    continue
                d[(r["iface"].strip(), int(r["seed"]), int(r["sample"]))] = float(r["dockq"])
        store[path] = d
        order.append(path)

    for root in roots:
        load(os.path.join(root, "results.csv"),
             filt=lambda r: r.get("arm") == "free" and str(r.get("donor_pose", "-1")) == "-1")
        load(os.path.join(root, "dockq_components.csv"))
        for spec in a.extra:
            rel, _b = spec.rsplit(":", 1)
            load(os.path.join(root, rel, "dockq_extra.csv"))

    rows, missing, disagree = [], [], []
    for pdb, iface, seed, root in units:
        for sid in a_candidates(a):
            hits = [(p, store[p][(iface, seed, sid)]) for p in order
                    if p.startswith(root + os.sep) and (iface, seed, sid) in store[p]]
            if not hits:
                missing.append(dict(pdb=pdb, iface=iface, seed=seed, sample=sid,
                                    why="no DockQ in any store under "
                                        + os.path.relpath(root, ROOT)))
                continue
            chosen = hits[0]
            for p, v in hits[1:]:
                if abs(v - chosen[1]) > 1e-9:
                    disagree.append(f"{pdb} {iface} {seed} sample {sid}: used "
                                    f"{os.path.relpath(chosen[0], ROOT)}={chosen[1]}, "
                                    f"{os.path.relpath(p, ROOT)}={v}")
            rows.append(dict(pdb=pdb, interface=iface, seed=seed, sample=sid, dockq=chosen[1]))
    return rows, missing, disagree


def a_candidates(a):
    out = list(range(5))
    for spec in a.extra:
        base = int(spec.rsplit(":", 1)[1])
        out += list(range(base, base + 5))
    return sorted(set(out))


def cross_check(rows, path, tol):
    """Compare the quality csv against the free15 agreement table. Returns (n, [disagreements])."""
    if not os.path.exists(path):
        return 0, [f"absent: {path}"]
    want = {(r["pdb"], r["interface"], r["seed"], r["sample"]): r["dockq"] for r in rows}
    seen, bad = {}, []
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        for r in csv.DictReader(fh):
            k = (r["structure"].strip(), r["interface"].strip(), int(r["seed"]), int(r["pose"]))
            if k not in want:
                continue
            v = float(r["dockq"])
            seen[k] = v
            if abs(v - want[k]) > tol:
                bad.append(f"{k}: quality csv {want[k]} vs free15 {v}")
    for k in want:
        if k not in seen:
            bad.append(f"{k}: absent from {os.path.basename(path)}")
    return len(seen), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-ref-dir", default="labels",
                    help="the label directory the reproduce-assert compares the 5 checkable "
                         "samples against. Must have been built by the same code path as this "
                         "script: with the resolver in place that is a resolver-built 5-pose "
                         "directory, not the vendor-built `labels`.")
    ap.add_argument("--blueprints", required=True,
                    help="csv with columns structure, interface, seed -- one row per (pdb, seed)")
    ap.add_argument("--roots", default="training/fold,validation/fold",
                    help="comma-separated fold roots to find each unit in, relative to the "
                         "project root. A unit must be in exactly one.")
    ap.add_argument("--extra", action="append",
                    default=["poses_extra:100", "poses_extra2:105"],
                    help="DIR:BASE per regenerated pose batch, DIR relative to the unit's own "
                         "root. Same specs pae_cache.py defaults to.")
    ap.add_argument("--suffix", default="15",
                    help="written to <root>/trunks<suffix> and <root>/labels<suffix>. The "
                         "originals are never opened for writing.")
    ap.add_argument("--n-cand", type=int, default=15, help="candidates expected per unit")
    ap.add_argument("--quality-csv", default=f"{ROOT}/training/fold/overfit20_quality.csv")
    ap.add_argument("--agreement",
                    default=os.path.join(os.path.dirname(ROOT), "paper_v2",
                                         "pose_agreement_free15.csv.gz"),
                    help="free15 table to cross-check the quality csv against")
    ap.add_argument("--agreement-tol", type=float, default=5e-4,
                    help="DockQ is stored to 3 decimals on both sides, so anything past half a "
                         "unit in the last place is a real disagreement, not rounding")
    ap.add_argument("--order-tol", type=float, default=0.01,
                    help="max |cif - bank| for a sample to PIN the atom order; cif coordinates "
                         "carry three decimals")
    ap.add_argument("--order-margin", type=float, default=0.5,
                    help="a sample that is neither within --order-tol nor beyond this is refused: "
                         "a re-draw moves a pose as a body, a reordering does not")
    ap.add_argument("--coord-tol", type=float, default=0.01,
                    help="phase_j_build_cache --coord-tol, for check_label")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--verify-only", action="store_true",
                    help="re-run the post-write asserts and the originals check; write nothing")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not rebuild a unit whose trunks<suffix> AND labels<suffix> files are "
                         "both already there. The asserts, the originals check and the quality csv "
                         "still cover EVERY unit in the manifest, built this run or not -- the flag "
                         "skips the writing, never the checking, so a manifest that grew by two "
                         "units is finished without touching the other eighteen's bytes.")
    ap.add_argument("--dry", action="store_true", help="resolve everything, print the plan, stop")
    a = ap.parse_args()

    roots = [os.path.join(ROOT, r.strip()) for r in a.roots.split(",") if r.strip()]
    bps = read_blueprints(a.blueprints)
    print(f"{len(bps)} unit(s) over {len(set(b[0] for b in bps))} structure(s); "
          f"{a.n_cand} candidates each -> {len(bps) * a.n_cand} slots")

    resolved = []
    for pdb, iface, seed in bps:
        root, prep = resolve_unit(pdb, seed, roots)
        resolved.append((pdb, iface, seed, root, prep))
        print(f"  {pdb}/free_{seed:<8} {os.path.relpath(root, ROOT):<16} "
              f"{os.path.relpath(prep.indices, ROOT)}")

    # THE ORIGINALS' STATE, TAKEN BEFORE ANYTHING IS WRITTEN. Re-checked at the end; this is the
    # whole proof that nothing under trunks/ or labels/ was touched.
    t0 = time.time()
    before = {}
    for pdb, _i, seed, root, _p in resolved:
        for kind in ("trunks", "labels"):
            p = os.path.join(root, kind, pdb, f"free_{seed}.npz")
            before[p] = stat_fp(p)
    print(f"hashed {len(before)} original file(s) in {time.time() - t0:.0f}s")

    if a.dry:
        for pdb, iface, seed, root, _p in resolved:
            print(f"    {pdb} {iface} {seed} -> {os.path.relpath(root, ROOT)}/"
                  f"trunks{a.suffix}|labels{a.suffix}/{pdb}/free_{seed}.npz")
        print("    ... DRY: nothing written")
        return 0

    reports = []
    if not a.verify_only:
        import torch                                                     # noqa: F401
        import phase_j_dataset as DS
        from protenix.data.pipeline.dataset import get_datasets
        from protenix.utils.permutation.permutation import SymmetricPermutation
        err = os.path.join(ROOT, "training", "prep", "dataset_errors")
        os.makedirs(err, exist_ok=True)
        # ONE DATASET PER PREP TRIPLE, not per unit: the item, the permutation object and the
        # fingerprint context are pure functions of it, and the two trees here need two.
        _ds, _it, _cif, _bud, _cl = {}, {}, {}, {}, {}

        def ctx(prep):
            key = prep.indices
            if key not in _ds:
                cfg = DS.build_configs(a.crop_size, prep.indices, prep.bio_dir, prep.mmcif_dir,
                                       a.msa_root, a.seq_index, a.msa_root)
                train, _ = get_datasets(cfg, err)
                _ds[key] = (cfg, train, BC.merged_lookup(train),
                            SymmetricPermutation(cfg, error_dir=err),
                            BC.fingerprint_context(cfg))
            return _ds[key]

        def item(pdb, prep):
            k = (prep.indices, pdb)
            if k not in _it:
                _cfg, train, byp, _pm, _fp = ctx(prep)
                if pdb not in byp:
                    raise SystemExit(f"STOP: {pdb} has no datapoint in "
                                     f"{os.path.relpath(prep.indices, ROOT)}")
                _it.clear()                      # one structure at a time: an item is ~hundreds of MB
                _it[k] = train[byp[pdb][0]]
            return _it[k]

        def cif(pdb, prep):
            k = (prep.mmcif_dir, pdb)
            if k not in _cif:
                _cif[k] = BC.label_atom_coords(os.path.join(prep.mmcif_dir, f"{pdb}.cif"))
            return _cif[k]

        def budget(pdb, prep):
            k = prep.mmcif_dir
            if k not in _bud:
                d, p = {}, os.path.join(os.path.dirname(prep.mmcif_dir), "unplaced_residues.csv")
                if os.path.exists(p):
                    for r in csv.DictReader(open(p)):
                        d[r["pdb"]] = d.get(r["pdb"], 0) + int(r.get("unplaced") or 0) \
                            + int(r.get("misplaced") or 0)
                else:
                    print(f"WARNING no drop record at {p}; a structure whose job cif vetoed a "
                          f"residue will be refused rather than supervised without it")
                _bud[k] = d
            return _bud[k].get(pdb, 0)

        _pairs = {}

        def pairs_for(pdb, root):
            """The scored interface chain pairs of `pdb`, from the pool of its OWN root.

            The resolver minimises fit error over these, so they decide the arrangement. Taken
            per root because a cohort spans both folds and the pools are per fold.
            """
            key = (pdb, root)
            if key not in _pairs:
                pool = os.path.join(root, "pool.csv")
                roles = next((os.path.join(root, f) for f in
                              ("chain_roles_all.csv", "chain_roles_all83.csv",
                               "chain_roles.csv")
                              if os.path.exists(os.path.join(root, f))), None)
                if roles is None:
                    raise SystemExit(f"STOP: no chain roles table under {root}")
                m, _u = PKE.interface_chain_pairs(pool, roles)
                got = m.get(pdb, [])
                if not got:
                    raise SystemExit(f"STOP: {pdb} has no scored interface in {pool}; the "
                                     f"resolver cannot choose an arrangement without one")
                _pairs[key] = got
            return _pairs[key]

        dsctx = dict(item=item, perm=lambda prep: ctx(prep)[3], cif=cif, budget=budget,
                     code_loss=lambda prep: ctx(prep)[4], cfg=lambda prep: ctx(prep)[0],
                     pairs=pairs_for)

        todo = []
        for pdb, iface, seed, root, prep in resolved:
            have = all(os.path.exists(os.path.join(root, f"{k}{a.suffix}", pdb,
                                                   f"free_{seed}.npz"))
                       for k in ("trunks", "labels"))
            if a.skip_existing and have:
                continue
            todo.append((pdb, iface, seed, root, prep))
        print(f"\nbuilding {len(todo)} of {len(resolved)} unit(s)"
              + (f"; {len(resolved) - len(todo)} already written and left untouched"
                 if len(todo) != len(resolved) else ""))
        for n, (pdb, iface, seed, root, prep) in enumerate(todo, 1):
            t = time.time()
            r = build_unit(pdb, iface, seed, root, prep, a.extra, dsctx, a)
            reports.append(r)
            inv = r["invariance"]
            print(f"  [{n}/{len(todo)}] {pdb}/free_{seed}  "
                  f"{r['trunk_bytes'] / 1e6:.0f}+{r['label_bytes'] / 1e6:.1f} MB  "
                  f"{time.time() - t:.1f}s  recompute==cached for all 5  "
                  f"masked {r['atoms_masked']}", flush=True)
            print(f"        {r['order'][0]}")
            print(f"        pose-invariance of the ORIGINAL label: full exact={inv['full_exact']} "
                  f"shared-resolved |d| max {inv['full_shared_resolved']:.6f} A over "
                  f"{inv['n_moved_shared']} atom(s), mask diff {inv['mask_diff']}; "
                  f"rep atoms pae {inv['pae_rep']:.6f} dist {inv['dist_rep']:.6f}, "
                  f"rep mask equal={inv['rep_mask_equal']}", flush=True)

    print("\n=== VERIFY ===")
    vr = [verify_unit(pdb, seed, root, a) for pdb, _i, seed, root, _p in resolved]
    want_si = a_candidates(a)
    for v in vr:
        if sorted(v["sample_index"]) != want_si:
            raise SystemExit(f"STOP: {v['pdb']}/{v['seed']}: sorted(sample_index) is "
                             f"{sorted(v['sample_index'])}, expected {want_si}")
    print(f"{len(vr)} unit(s): shared keys bit-identical, the {len(want_si)} per-candidate slots "
          f"present, n_pose {a.n_cand}, sorted(sample_index) == {want_si}, and every original "
          f"candidate bit-identical when located BY SAMPLE ID")
    ek = sorted({k for v in vr for k in v.get("labels_extra_keys", [])})
    if ek:
        print(f"keys ADDED to the label (absent from the original): {ek}")

    after = {p: stat_fp(p) for p in before}
    moved = [p for p in before if before[p] != after[p]]
    if moved:
        raise SystemExit(f"STOP: {len(moved)} ORIGINAL file(s) changed: {moved[:4]}")
    print(f"originals: {len(before)} file(s), size + mtime_ns + sha256 all unchanged")

    nb = 0
    for pdb, _i, seed, root, _p in resolved:
        for kind in ("trunks", "labels"):
            nb += os.path.getsize(os.path.join(root, f"{kind}{a.suffix}", pdb, f"free_{seed}.npz"))
    print(f"bytes written: {nb:,} ({nb / 1e9:.2f} GB) over {2 * len(resolved)} new file(s)")

    rows, missing, disagree = quality_rows([(p, i, s, r) for p, i, s, r, _ in resolved], roots, a)
    os.makedirs(os.path.dirname(a.quality_csv), exist_ok=True)
    with open(a.quality_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pdb", "interface", "seed", "sample", "dockq"],
                           lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {a.quality_csv}: {len(rows)} of {len(resolved) * a.n_cand} cell(s)")
    for m in missing:
        print(f"  MISSING {m['pdb']} {m['iface']} {m['seed']} sample {m['sample']}: {m['why']}")
    print(f"store disagreements (reported, not filled): {len(disagree)}")
    for d in disagree:
        print(f"  {d}")

    n_seen, bad = cross_check(rows, a.agreement, a.agreement_tol)
    print(f"cross-check against {os.path.basename(a.agreement)}: {n_seen} of {len(rows)} cell(s) "
          f"matched, {len(bad)} disagreement(s) past {a.agreement_tol}")
    for b in bad[:20]:
        print(f"  {b}")
    return 1 if (missing or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
