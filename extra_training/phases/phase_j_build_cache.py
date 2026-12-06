#!/usr/bin/env python
"""PHASE J -- pair every cached pose with its LABEL and with its SAMPLE INDEX.

WHAT A CACHED UNIT IS MISSING. The fold wrote, per (structure, seed), the trunk tensors and the
N_sample poses the diffusion module produced (`training/fold/trunks/<pdb>/<arm>_<seed>.npz`). The FT3
loss needs two more things that no fold produces:

  1. THE LABEL -- ground-truth coordinates in the model's atom order, the coordinate mask, and the
     masks and frames the pLDDT / PDE / PAE / resolved losses read. These come out of Protenix's own
     training dataset over our job-level bioassemblies (phase_j_dataset.py), permuted PER POSE.
  2. THE SAMPLE INDEX. The poses in `ci_coordinate` are NOT in `_sample_<k>` order -- measured as a
     permutation on 3,497 of 3,533 validation units. Everything else about a pose is keyed on k:
     its DockQ in results.csv, its summary json, its cif. Without the index, a cached pose cannot be
     joined to the truth of how good it is.

HOW THE SAMPLE INDEX IS ESTABLISHED. By COORDINATES, not by scores. phase_j_rescore_cache.py matches
poses to summaries by chain_pair_iptm and says in its own output why that mapping must not be reused:
two distinct poses can carry identical confidence scores (9fve/400073: samples 3 and 4 agree to five
decimals while differing by 89.6 A), so a score match is not identity. The `_sample_<k>.cif` holds
the same atoms the pose tensor holds, written from the same tensor, so comparing coordinates IS
identity. The match is required to be unique by a wide margin: the chosen cif agrees to within
--coord-tol (cif coordinates carry three decimals) while every other cif of that unit is further away
than --coord-margin.

WHY THE POSE IS NOT A MINI-ROLLOUT. FT3 trains the head on a 20-step mini-rollout of the diffusion
module. Our poses are full inference samples, which is the point of the project: the head is deployed
on inference poses and is being calibrated on the distribution it will actually see. The cache
therefore stands in for the mini-rollout, and phase_j_replay.py holds the pose FIXED on both sides so
that the replay measures the cache rather than the sampler.

WHAT IS WRITTEN. One npz per unit beside the trunks, holding the per-pose permuted label, the sample
indices, and the loss-side feature arrays the trunk npz does not carry. Nothing is overwritten and no
pose is touched.
"""
# WHAT FAILS HERE, WHY, AND WHAT IS LOST: docs/build_cache_exclusions.md. It carries the measured
# cause of every structure this script has refused, the fix where there is one, and the two guards
# below stated as what they assert rather than what they do. Keep it current in the same commit as
# any change to those guards -- a refusal nobody wrote down becomes a silent exclusion.
import argparse
import collections
import copy
import functools
import glob
import json
import hashlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
print = functools.partial(print, flush=True)

# The loss-side arrays the trunk npz does NOT carry. protenix/model/loss.py reads every one of these
# out of the input feature dict when train_confidence_only is on:
#   resolution              :1735  gates the confidence loss on [min_resolution, max_resolution]
#   is_rna / is_dna         :1763  nucleotide flag for the bespoke-lddt radius
#   is_ligand               :1765  polymer flag (also used by the head; checked for agreement)
#   plddt_m_rep_atom_mask   :1766  which atoms the pLDDT loss scores
#   distogram_rep_atom_mask :1783  representative atom for the PDE loss
#   pae_rep_atom_mask       :1794  representative atom for the PAE loss
#   frame_atom_index        :1793  the frames the PAE loss aligns on
#   has_frame               :1795  which tokens have one
LOSS_FEATS = ("resolution", "is_rna", "is_dna", "is_ligand", "plddt_m_rep_atom_mask",
              "distogram_rep_atom_mask", "pae_rep_atom_mask", "frame_atom_index", "has_frame")

# Arrays the trunk npz already holds for the HEAD. They must agree atom for atom with the dataset's,
# or the pose and the label are describing different molecules -- which is the one failure that would
# train the head on nonsense while every tensor shape still lined up.
ALIGN_FEATS = ("asym_id", "has_frame", "atom_to_token_idx", "atom_to_tokatom_idx",
               "distogram_rep_atom_mask", "is_ligand")

# filled from the model config in main(), not hardcoded: the gate must be the one the loss applies
RES_MIN = RES_MAX = None


def cif_coords(path):
    """Atom coordinates of a predicted cif, in file order -- which is the model's atom order."""
    import gemmi
    st = gemmi.read_structure(path)
    return np.array([[a.pos.x, a.pos.y, a.pos.z] for ch in st[0] for r in ch for a in r],
                    dtype=np.float64)


def seed_dir(fold, pdb, seed):
    """The ONE pose directory of (pdb, seed).

    A WORKER THAT DIED MID-UNIT LEAVES ITS CLAIM DIRECTORY BEHIND, so a seed can have more than one
    directory and only the finished one holds run.json -- 9dzj has two such leftovers. Taking
    `glob(...)[0]` picked whichever the filesystem listed first, which is not necessarily the
    finished one. Exactly one finished directory is required; 0 or 2 is refused rather than guessed.
    """
    dirs = [d for d in glob.glob(f"{fold}/poses/{pdb}/{seed}-*")
            if os.path.exists(os.path.join(d, "run.json"))]
    if len(dirs) != 1:
        raise ValueError(f"{len(dirs)} finished pose directories for {pdb} seed {seed} "
                         f"(need exactly 1): {[os.path.basename(d) for d in dirs]}")
    return dirs[0]


def seed_dirs_all(fold, pdb, seed):
    """Every FINISHED pose directory of (pdb, seed), sorted so the order is reproducible."""
    return sorted(d for d in glob.glob(f"{fold}/poses/{pdb}/{seed}-*")
                  if os.path.exists(os.path.join(d, "run.json")))


def resolve_seed_dir(fold, pdb, seed, poses, tol, margin):
    """The pose directory whose sample cifs ARE `poses`, with that unit's sample indices.

    A REFOLD LEAVES TWO FINISHED DIRECTORIES FOR ONE SEED, so seed_dir's "exactly one finished
    directory" cannot choose between them: the validation set's 16 refolded structures (1,600 of
    5,300 units) each keep the original run and the refold, and both hold a run.json. Nor can
    `poses/index.tsv` choose -- it was written by the original fold and never updated, so it names
    the superseded run, measured wrong on 5 of 5 spot-checked 22gi seeds. Filesystem order is not
    evidence either; the caller that took `glob(...)[0]` was right only by luck.

    THE TRUNK IS THE ARBITER. `ci_coordinate` was written by exactly one of the runs, so exactly
    one directory's cifs join to it under sample_indices' identity contract. This adds no threshold
    of its own -- a directory qualifies only if sample_indices already accepts it, and on 22gi the
    true directory matches at 0.0000 A while the superseded one sits 0.026-3.118 A away, far
    outside `tol`. Zero or two qualifying directories is refused rather than guessed at.

    CIFS ONLY. This is the 5-candidate spelling: every candidate must be a cif of one directory,
    which is what the label build and the stage-completion check mean by a joined unit. A unit
    whose candidates span the regenerated batches as well goes through resolve_unit_candidates,
    whose contract is this contract.
    """
    return resolve_unit_candidates(fold, pdb, seed, poses, tol, margin, extras=())


def sample_cifs(unit_dir, pdb):
    """The `_sample_<k>.cif` files of a unit, in k order, under EITHER on-disk layout.

    TWO LAYOUTS EXIST IN THE SAME FOLD. Almost every unit was flattened to `<unit>/predictions/
    <pdb>_sample_<k>.cif`, but 9dzj seeds 500000 and 500001 kept Protenix's native tree,
    `<unit>/<pdb>_<arm>/seed_<seed>/predictions/<pdb>_<arm>_sample_<k>.cif` -- a different directory
    AND a different basename. Globbing only the flat path found no cifs for them, which
    sample_indices rejects as a pose/cif count mismatch; the units would have been skipped for a
    reason that has nothing to do with their data.
    """
    pats = [f"{unit_dir}/predictions/{pdb}_sample_*.cif",
            f"{unit_dir}/predictions/{pdb}_*_sample_*.cif",
            f"{unit_dir}/*/seed_*/predictions/{pdb}_sample_*.cif",
            f"{unit_dir}/*/seed_*/predictions/{pdb}_*_sample_*.cif"]
    hits = {}
    for pat in pats:
        for f in glob.glob(pat):
            if "summary" in os.path.basename(f):
                continue
            hits.setdefault(int(f.split("sample_")[-1].split(".")[0]), f)
    return [hits[k] for k in sorted(hits)]


def sample_indices(poses, cifs, tol, margin):
    """pose i -> the k of the `<pdb>_sample_<k>.cif` it was written from.

    IDENTITY, NOT SIMILARITY. Each cif is required to match exactly one pose to within `tol`, with
    every other pose further than `margin`; anything else means the join cannot be trusted and the
    unit is refused rather than guessed at.

    THE CONTRACT LIVES IN match_candidates NOW, unchanged, because a unit's candidates no longer
    all come from one directory of cifs (see candidates_on_disk). This wrapper is the cif-only
    spelling every pre-15-candidate caller already uses; its answer is the same answer.
    """
    if len(cifs) != len(poses):
        raise ValueError(f"{len(poses)} cached pose(s) but {len(cifs)} sample cif(s)")
    return match_candidates(poses, cif_candidates(cifs), tol, margin)


def cif_candidates(cifs):
    """{k: (coords, label)} for `<pdb>_sample_<k>.cif` paths -- one on-disk candidate each."""
    out = {}
    for p in cifs:
        k = int(p.split("sample_")[-1].split(".")[0])
        if k in out:
            raise ValueError(f"two cifs claim sample {k}: {out[k][1]} and {p}")
        out[k] = (cif_coords(p), f"sample_{k}")
    return out


def match_candidates(poses, cands, tol, margin):
    """cached candidate i -> the SAMPLE ID of the on-disk candidate it was written from.

    `cands` is {sample id: (coords, label)} -- every candidate file this unit has on disk,
    whatever directory or file format it came from. The contract is sample_indices' contract,
    moved here verbatim and widened by nothing:

      * the counts must be EQUAL. A cache holding fewer candidates than disk offers is not a
        subset to be matched loosely, it is a cache built from a different draw.
      * IDENTITY, NOT SIMILARITY, two-sided: each on-disk candidate must match exactly one cached
        candidate to within `tol` while every OTHER cached candidate is further than `margin`.
        The two-sided form is what makes a re-draw distinguishable from a reordering -- anything
        landing between `tol` and `margin` is refused rather than resolved.
      * 1:1. A cached candidate claimed by two files, or left unclaimed, is a refusal.

    Returns the sample ids in CACHED ORDER, so out[i] is the sample id of cached candidate i --
    the same thing `sample_index` in the label npz holds, derived here from coordinates instead of
    being taken on trust.
    """
    if len(cands) != len(poses):
        raise ValueError(f"{len(poses)} cached candidate(s) but {len(cands)} on disk")
    ids = sorted(cands)
    d = np.zeros((len(poses), len(ids)))
    for j, cid in enumerate(ids):
        c, lab = cands[cid]
        if c.shape != poses[0].shape:
            raise ValueError(f"{lab} has {c.shape[0]} atoms, the pose has {poses[0].shape[0]}")
        for i in range(len(poses)):
            d[i, j] = np.abs(poses[i] - c).max()
    out = np.full(len(poses), -1, dtype=np.int64)
    claimed_by = {}
    for j, cid in enumerate(ids):
        lab = cands[cid][1]
        col = d[:, j]
        i = int(col.argmin())
        rest = np.delete(col, i)
        if col[i] > tol:
            raise ValueError(f"{lab}: nearest cached candidate differs by {col[i]:.4f} A "
                             f"(tolerance {tol})")
        if rest.min() < margin:
            raise ValueError(f"{lab}: two cached candidates within {margin} A of it "
                             f"({col[i]:.4f} and {rest.min():.4f}) -- the join is ambiguous")
        if out[i] != -1:
            raise ValueError(f"cached candidate {i} claimed by {claimed_by[i]} and {lab}")
        out[i] = cid
        claimed_by[i] = lab
    if (out < 0).any():
        raise ValueError(f"cached candidate(s) {[int(i) for i in np.where(out < 0)[0]]} were not "
                         f"claimed by any file on disk")
    return out


# ---------------------------------------------------------------------------------------------
# A UNIT'S CANDIDATES NO LONGER ALL COME FROM ONE DIRECTORY.
#
# For as long as a cached unit held 5 candidates they were exactly the 5 `_sample_<k>.cif` files of
# one prediction directory, which is what resolve_seed_dir matched against. The free15 pool holds
# 15: samples 0-4 from that directory, plus 100..104 and 105..109, whose coordinates were
# REGENERATED later by rediffuse_batch.py and live as `coords` in npz files under poses_extra/ and
# poses_extra2/. Handed a 15-candidate trunk, resolve_seed_dir joined ZERO directories -- correctly,
# by its own contract, since no directory holds that unit any more.
#
# ONE READER FOR THE `<dir>:<base>` CONVENTION, and it is this one. run_logging/pae_cache.py's
# --extra default ("training/fold/poses_extra:100", "training/fold/poses_extra2:105") and
# cross_trunk_iptm.pose_bank spelled it first; pose_bank now calls extra_pose_bank below rather
# than keeping a second copy, so the sample-id convention is one convention in one place.
EXTRA_SPECS = ("poses_extra:100", "poses_extra2:105")


def parse_extra_spec(spec):
    """("<dir>", base) from a "<dir>:<base>" string. The dir may be absolute or root-relative."""
    d, base = spec.rsplit(":", 1)
    return d, int(base)


def extra_pose_bank(specs, pdb, seed, roots=()):
    """({sample id: coords}, {sample id: label}) for a unit's REGENERATED candidate batches.

    A spec is "<dir>:<base>": pose i of <dir>/<pdb>/free_<seed>.npz IS sample <base>+i. That
    mapping is rediffuse_batch.py's --sample-base and dockq_poses_extra.py's --sample-base, i.e.
    the id the DockQ store and results.csv already key those candidates by; getting it wrong would
    silently label one batch as the other's.

    A relative dir is resolved under each root in `roots` (every root that has the file
    contributes, and two roots offering the same sample id is a collision the caller refuses).
    Absolute dirs are read as given, which is how pae_cache and pose_bank pass them.
    """
    bank, label = {}, {}
    for spec in specs:
        d, base = parse_extra_spec(spec)
        cands = [d] if os.path.isabs(d) else [os.path.join(r, d) for r in (roots or ("",))]
        for dd in cands:
            p = os.path.join(dd, pdb, f"free_{seed}.npz")
            if not os.path.exists(p):
                continue
            c = np.asarray(np.load(p, allow_pickle=True)["coords"])
            tag = os.path.basename(os.path.normpath(dd))
            for i in range(c.shape[0]):
                cid = int(base) + i
                if cid in bank:
                    raise ValueError(f"sample {cid} offered twice: {label[cid]} and {tag}[{i}] "
                                     f"({p})")
                bank[cid] = c[i]
                label[cid] = f"{tag}/sample_{cid}"
    return bank, label


def candidates_on_disk(unit_dir, pdb, extra_bank, extra_label):
    """{sample id: (coords, label)} -- one prediction directory's cifs PLUS the extra batches.

    The cifs are parsed here and the extra batches are passed in already read, because the same
    batches serve every candidate directory of a refolded seed and gemmi is the expensive part.
    A sample id offered by both sides is a refusal, not a precedence rule: it would mean the
    regenerated batch was written over the fold's own numbering.
    """
    out = cif_candidates(sample_cifs(unit_dir, pdb))
    for cid, c in extra_bank.items():
        if cid in out:
            raise ValueError(f"sample {cid} is both a prediction cif and {extra_label[cid]}")
        out[cid] = (c, extra_label[cid])
    return out


def resolve_unit_candidates(fold, pdb, seed, poses, tol, margin, extras=EXTRA_SPECS, roots=()):
    """resolve_seed_dir, widened to a unit whose candidates span several sources.

    WHAT IS UNCHANGED. The trunk is still the arbiter and the answer is still a single prediction
    directory: `ci_coordinate` was written by exactly one run, and exactly one directory's cifs
    must join to it. The join contract (match_candidates) is unchanged and so is the refusal --
    zero or two qualifying options is a ValueError, never a guess, and never a partial join.

    WHAT IS WIDENED. Each candidate directory is tried BOTH on its own and together with the
    regenerated batches, and the option that joins must be unique across both the directories and
    the two shapes. Because match_candidates requires equal counts, a 5-candidate trunk can only
    ever match "directory alone" and a 15-candidate trunk only "directory + batches", so a
    pre-15-candidate unit resolves to the same directory and the same sample ids it always did --
    this is why the extras can be on by default instead of behind a flag that someone has to
    remember. A unit whose batches are missing, short, or a different DRAW fails the count or the
    two-sided tolerance and is refused with the reason named.

    `roots` are additional fold roots searched for `poses/` and for root-relative extras dirs. It
    exists for a unit reached through a symlinked cache: 9vca's trunks15/labels15 are symlinks into
    validation/fold while its pose directory and batches stay there, so the pose search has to look
    where the trunk really lives, not only under --fold.
    """
    search = []
    for r in (fold,) + tuple(roots):
        rp = os.path.realpath(r)
        if rp not in [os.path.realpath(x) for x in search]:
            search.append(r)
    dirs, seen = [], set()
    for r in search:
        for d in seed_dirs_all(r, pdb, seed):
            if os.path.realpath(d) not in seen:
                seen.add(os.path.realpath(d))
                dirs.append(d)
    if not dirs:
        raise ValueError(f"no finished pose directory for {pdb} seed {seed} under "
                         f"{', '.join(search)}")
    xb, xl = extra_pose_bank(extras, pdb, seed, roots=search) if extras else ({}, {})
    # TWO SHAPES OF OPTION, deduped when there are no extras so that a unit with none is tried
    # exactly once and its refusal reads the way it always did.
    shapes = [("cifs alone", {}, {})] + ([("cifs + extra batches", xb, xl)] if xb else [])
    ok, why = [], []
    for d in dirs:
        for sname, b, l in shapes:
            try:
                cands = candidates_on_disk(d, pdb, b, l)
                ok.append((d, match_candidates(poses, cands, tol, margin), sname))
            except Exception as e:
                why.append(f"{os.path.basename(d)} [{sname}] [{type(e).__name__}: {e}]")
    if len(ok) != 1:
        raise ValueError(f"{len(ok)} of {len(dirs) * len(shapes)} candidate set(s) for {pdb} seed "
                         f"{seed} join to the cached trunk's {len(poses)} candidate(s), need "
                         f"exactly 1; rejected: " + "; ".join(why))
    return ok[0][0], ok[0][1]


def extra_pose_sources(extras, pdb, seed, roots=()):
    """{sample id: (coords, "<dir>/sample_<id>", npz path)} for the regenerated batches.

    extra_pose_bank's reading, kept beside the npz PATH and the directory tag, because a label has
    to record WHICH generation set each pose came from and the verification below has to re-read
    that file's tokenisation. extra_pose_bank itself is left alone: rescue_ost_mapping.py reads its
    spelling and cross_trunk_iptm.pose_bank calls it, so its signature is not this change's to move.
    """
    out = {}
    for spec in extras:
        d, base = parse_extra_spec(spec)
        cands = [d] if os.path.isabs(d) else [os.path.join(r, d) for r in (roots or ("",))]
        for dd in cands:
            path = os.path.join(dd, pdb, f"free_{seed}.npz")
            if not os.path.exists(path):
                continue
            tag = os.path.basename(os.path.normpath(dd))
            with np.load(path, allow_pickle=True) as z:
                c = np.asarray(z["coords"])
            for i in range(c.shape[0]):
                cid = int(base) + i
                if cid in out:
                    raise ValueError(f"sample {cid} offered twice: {out[cid][1]} and "
                                     f"{tag}[{i}] ({path})")
                out[cid] = (c[i], f"{tag}/sample_{cid}", path)
    return out


def same_trunk(path, trunk_z, pdb, seed):
    """Refuse a batch whose npz does not describe the SAME system as the trunk.

    WHAT THIS REPLACES. Under resolve_unit_candidates the batches went through match_candidates,
    whose equal-count-plus-two-sided-tolerance join was doing double duty: it checked the pose set
    was complete AND, implicitly, that the poses belonged to this trunk. Appending by id drops
    both, so the belonging question is asked here directly rather than left to a count.

    WHAT IT CHECKS, and it is structural rather than nominal: the batch's `atom_to_token_idx` and
    `asym_id` must be elementwise identical to the trunk's `ci_feat_` copies, and its recorded
    `pdb` and `unit` must match. Those two arrays are the tokenisation and the chain decomposition,
    so a batch of a different system, a different bioassembly, or a re-tokenised rebuild fails here
    even when its atom count happens to agree.

    WHAT IT CANNOT PROVE. Neither file records the trunk's own hash, so this establishes that the
    two describe the same system -- not that this exact trunk file produced these coordinates. A
    regeneration of the same unit from an identical system would pass. That is the residual risk of
    appending by id, and it is named here rather than implied.
    """
    with np.load(path, allow_pickle=True) as z:
        for k in ("atom_to_token_idx", "asym_id"):
            if k not in z.files:
                raise ValueError(f"{path}: no {k}; cannot confirm it came from this trunk")
            got = np.asarray(z[k]).astype(np.int64)
            want = np.asarray(trunk_z[f"ci_feat_{k}"]).astype(np.int64)
            if got.shape != want.shape or not np.array_equal(got, want):
                raise ValueError(f"{path}: {k} differs from the trunk's "
                                 f"({got.shape} vs {want.shape}); the batch describes a different "
                                 f"system and its poses would be permuted against wrong atoms")
        for k, want in (("pdb", pdb), ("unit", f"free_{seed}")):
            if k in z.files and str(np.asarray(z[k]).reshape(-1)[0]) != str(want):
                raise ValueError(f"{path}: {k} is {np.asarray(z[k]).reshape(-1)[0]!r}, "
                                 f"expected {want!r}")


def append_extra_poses(pdb, seed, poses, ks, trunk_z, extras, roots=(), want_ids=None):
    """Widen a unit's pose set to the regenerated batches, BY ID, against an explicit id list.

    WHY THE COUNT CHECK IS REPLACED AND NOT REMOVED. resolve_unit_candidates offers the batches as
    part of the join, and match_candidates requires the candidate count to EQUAL the trunk's. Every
    trunk here stores 5 poses in `ci_coordinate`, so a unit holding 30 poses on disk could only
    match "cifs alone" and the label came out with 5 -- measured: all 400 sampled labels of the
    3,542 built on 2026-12-04 had n_pose 5 while all four batch directories existed for those same
    units. No flag would have changed it; the equal-count contract decided it.

    But that check was the only thing refusing an incomplete set, so dropping it outright would let
    a seed caught mid-generation produce a 27-pose label in silence, and a COUNT check would not
    help either: 27 of the wanted ids plus 3 strays totals 30 and passes. So the replacement is an
    exact id-set match against `want_ids` -- no missing, no extra, no duplicates -- parsed by
    phase_k_eval.parse_sample_ids, the same function phase_k_train uses for --sample-ids, so one
    spelling describes a candidate set across the project.

    EVERY POSE IS KEYED BY ID, NEVER BY POSITION. With 5 poses position and id coincide, which is
    how a position-for-id substitution went unnoticed here once; with 30 they do not, so the ids
    travel in `sample_index` and the per-pose source in `pose_source`, both in the label.

    WHAT IS UNCHANGED, and it is the part that matters. The prediction directory is still resolved
    by resolve_seed_dir against the trunk's own poses, cifs alone: the trunk is still the arbiter,
    the join is still the identity contract, and zero or two qualifying directories is still a
    refusal rather than a guess. This runs AFTER that decision and only adds to it.

    Returns (poses, ks, src): poses [n_pose, atoms, 3] float32, ks the ids in the same order, src
    the per-pose source label ("trunk/sample_<id>" for the trunk's own). The trunk's poses keep
    their positions, so position i of an existing 5-pose label still reads the same pose here.
    """
    ks = np.asarray(ks).reshape(-1).astype(np.int64)
    poses = np.asarray(poses, dtype=np.float32)
    src = [f"trunk/sample_{int(c)}" for c in ks]
    found = extra_pose_sources(extras, pdb, seed, roots=roots) if extras else {}
    have = {int(c) for c in ks}
    clash = sorted(set(found) & have)
    if clash:
        raise ValueError(f"{pdb}/{seed}: sample id(s) {clash} are both a prediction cif and a "
                         f"regenerated batch ({', '.join(found[c][1] for c in clash)}); the batch "
                         f"was written over the fold's own numbering")
    add = sorted(found)
    if add:
        want_atoms = int(poses.shape[1])
        for cid in add:
            got = int(np.asarray(found[cid][0]).shape[0])
            if got != want_atoms:
                raise ValueError(f"{pdb}/{seed}: {found[cid][1]} has {got} atoms, the trunk has "
                                 f"{want_atoms}")
        for path in sorted({found[c][2] for c in add}):
            same_trunk(path, trunk_z, pdb, seed)
        poses = np.concatenate(
            [poses, np.stack([np.asarray(found[c][0], dtype=np.float32) for c in add])], 0)
        ks = np.concatenate([ks, np.asarray(add, dtype=np.int64)])
        src += [found[c][1] for c in add]
    if want_ids is not None:
        got = [int(x) for x in ks]
        dup = sorted({i for i in got if got.count(i) > 1})
        missing = sorted(set(want_ids) - set(got))
        extra = sorted(set(got) - set(want_ids))
        if dup or missing or extra:
            raise ValueError(
                f"{pdb}/{seed}: pose ids do not match --pose-ids exactly -- "
                f"missing {missing or 'none'}, unexpected {extra or 'none'}, "
                f"duplicated {dup or 'none'} (on disk: {got})")
    return poses, ks, src


def load_trunk(path):
    z = np.load(path)
    feat = {k[len("ci_feat_"):]: z[k] for k in z.files if k.startswith("ci_feat_")}
    return z, feat, z["ci_coordinate"].astype(np.float64)


def merged_lookup(train):
    """{pdb -> [index into the merged dataset]}. train[index] is what __getitem__ takes."""
    out = {}
    for n in range(len(train)):
        di = train.dataset_indices[n]
        wi = train.within_dataset_indices[n]
        pdb = str(train.datasets[di]._get_sample_indice(idx=wi).pdb_id)
        out.setdefault(pdb, []).append(n)
    return out


def check_alignment(npz_feat, ds_feat, pdb):
    """The pose's atom order and the label's must be the SAME order.

    Both sides come from Protenix's featuriser, but by different routes: the pose from INFERENCE over
    a job json of sequences, the label from the TRAINING dataset over the job bioassembly. Nothing
    guarantees they agree -- a residue the crystal did not order, a chain written in another order,
    an entity whose full_sequence is not the fold's would all shift the atom indexing while leaving
    every tensor the right shape. These six arrays pin the mapping from atoms to tokens, so if they
    agree elementwise the two descriptions are the same molecule in the same order.
    """
    import torch
    bad = []
    for k in ALIGN_FEATS:
        if k not in npz_feat or k not in ds_feat:
            bad.append(f"{k}: absent from {'the npz' if k not in npz_feat else 'the dataset item'}")
            continue
        a = np.asarray(npz_feat[k])
        b = ds_feat[k]
        b = b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
        if a.shape != b.shape:
            bad.append(f"{k}: npz {a.shape} vs dataset {b.shape}")
        elif not np.array_equal(a.astype(np.int64), b.astype(np.int64)):
            n = int((a.astype(np.int64) != b.astype(np.int64)).sum())
            bad.append(f"{k}: {n} of {a.size} entries differ")
    if bad:
        raise ValueError(f"{pdb}: the cached pose and the label are not in the same atom order: "
                         + "; ".join(bad))


def label_atom_coords(cif_path):
    """The job cif's heavy-atom coordinates as an [N, 3] array -- the label's independent witness.

    Also returns the LARGEST heavy-atom count of any single residue in this file, which is what the
    drop budget below is denominated in. It is measured from the structure rather than written down,
    so there is no per-residue constant to get wrong.
    """
    import gemmi
    st = gemmi.read_structure(cif_path)
    st.setup_entities()
    st.remove_hydrogens()
    pts, biggest = [], 0
    for ch in st[0]:
        for r in ch:
            n = 0
            for at in r:
                pts.append([at.pos.x, at.pos.y, at.pos.z]); n += 1
            biggest = max(biggest, n)
    return np.array(pts, dtype=np.float64), biggest


def check_label(lc, lm, atoms, pdb, unit, tol=0.01, budget_atoms=0):
    """Two invariants a correct per-pose label must satisfy, checked rather than assumed.

    WHY THIS EXISTS. The replay compares a cached FT3 loss to an uncached one, and the reviewer's
    objection to that test is exact: both paths can agree while both receive the same WRONG label.
    These two checks do not go through either path.

    1. THE MULTISET IS POSE-INVARIANT. The per-pose correction is a PERMUTATION -- symmetric chains
       and symmetric atoms are relabelled to match the pose -- so it reorders coordinates and can
       never introduce or move one. If the sorted set of resolved label coordinates differs between
       two poses of the same structure, something other than a permutation happened.
    2. THE LABEL IS THE DEPOSITED STRUCTURE. Every resolved label coordinate must lie within
       `tol` of an atom of the job cif the label was built from. This is what catches a label that is
       internally consistent but describes the wrong molecule -- the failure mode the
       chain-resolution bugs produced; a wrong copy is Angstroms away, not microns.

       NEAREST-NEIGHBOUR, NOT AN EXACT SET MATCH. The first version rounded both sides to three
       decimals and compared sets, which fails whenever the true value sits near a 0.0005 boundary:
       the label is float32 of a 3-decimal cif value, so at |x| ~ 80 A the round-trip error is ~1e-4
       and a coordinate of -80.7395 rounds down on one side and up on the other. It passed on 12qa
       and reported 34 of 8rwf's 2,153 atoms as missing -- every one of them 0.001 A from a real atom,
       spread over 32 unrelated residues. Measured, not reasoned: that was rounding, not a bad label.
    """
    key = lambda v: np.sort(np.ascontiguousarray(v, dtype=np.float32)
                            .view([("x", "f4"), ("y", "f4"), ("z", "f4")]).ravel(),
                            order=("x", "y", "z"))
    ref = key(lc[0][lm[0].astype(bool)])
    for i in range(1, len(lc)):
        v = key(lc[i][lm[i].astype(bool)])
        if v.shape != ref.shape or not np.array_equal(v, ref):
            raise ValueError(f"{pdb}/{unit}: pose {i}'s label is not a permutation of pose 0's "
                             f"({v.shape[0]} vs {ref.shape[0]} resolved atoms)")
    from scipy.spatial import cKDTree
    pts = np.array([[float(v) for v in t] for t in ref], dtype=np.float64)
    d, _i = cKDTree(atoms).query(pts, k=1)
    far = int((d > tol).sum())
    if not far:
        return lm, 0
    # A RESIDUE THE JOB CIF DELIBERATELY DROPPED CANNOT BE SUPERVISED, AND IS NOT AN ERROR.
    # phase_j_job_cifs vetoes residues it cannot place -- `unplaced` and `misplaced` in
    # unplaced_residues.csv -- while Protenix's parse reconstructs them from the entity sequence, so
    # the label ends up holding atoms the job cif does not. Measured on 8av9: the bioassembly carries
    # 4426 atoms against the cif's 4365, and the 61 extra are exactly the 7 vetoed residues (H 2
    # unplaced + 2 misplaced, L 2 + 1). Four of them survive into the resolved label. Refusing the
    # whole structure over that loses 10 units; marking those atoms UNRESOLVED is what
    # coordinate_mask exists to express, and the FT3 loss already skips unresolved atoms.
    #
    # THE BUDGET IS WHAT STOPS THIS BEING A LOOPHOLE. It is derived, not chosen: the number of
    # residues the job cif RECORDED dropping, times the largest heavy-atom count of any residue in
    # that same file. Both come from the data. 9djw's wrong-copy label sat 104 A out on 2011 of 2011
    # atoms and 7stz loses a whole 540-residue chain whose record claims 0 drops -- neither fits in
    # a budget of a few residues, so both still fail loudly.
    if budget_atoms and far <= budget_atoms:
        out, masked_counts = [], []
        tree = cKDTree(atoms)
        for i in range(len(lc)):
            m = lm[i].astype(bool).copy()
            idx = np.flatnonzero(m)                 # ORIGINAL atom indices of the resolved set
            # THE QUERY MUST USE THE UNSORTED COORDINATES. This called key(), which SORTS, so `dd`
            # came back in sorted order while `idx` was in original order -- and `idx[worst]` then
            # mapped sorted positions onto original indices. Review round 7 reproduced the
            # consequence: the invalid atom 100 A out was RETAINED and a legitimate atom was masked
            # instead. The sort is correct for the permutation check above, which compares two sets;
            # it is wrong here, where a position has to be identified.
            pts_i = np.ascontiguousarray(lc[i][m], dtype=np.float64)
            dd, _j = tree.query(pts_i, k=1)
            bad = np.flatnonzero(dd > tol)          # positions WITHIN the resolved set
            m[idx[bad]] = False
            # ASSERT, do not trust. Every atom still marked resolved must now pass the same check
            # the structure was refused for; if one does not, the masking did not do what it claims
            # and a label would be trained on regardless.
            left = np.flatnonzero(m)
            if left.size:
                dl, _ = tree.query(np.ascontiguousarray(lc[i][m], dtype=np.float64), k=1)
                still = int((dl > tol).sum())
                if still:
                    raise ValueError(
                        f"{pdb}/{unit}: after masking, {still} resolved label atom(s) of pose {i} "
                        f"are STILL more than {tol} A from the job cif (worst {dl.max():.3f} A). "
                        f"The masking did not remove what it was asked to.")
            masked_counts.append(int(bad.size))
            out.append(m.astype(np.uint8))
        # every pose is a permutation of the same resolved set, so every pose must mask the same
        # number of atoms; a difference means the per-pose correspondence is not what it claims
        if len(set(masked_counts)) > 1:
            raise ValueError(f"{pdb}/{unit}: masking removed {masked_counts} atoms across poses, "
                             f"but every pose's label is a permutation of the same set, so the "
                             f"counts must agree.")
        return out, masked_counts[0] if masked_counts else 0
    raise ValueError(f"{pdb}/{unit}: {far} of {len(pts)} resolved label atoms are more than "
                     f"{tol} A from any atom of the job cif the label was built from "
                     f"(worst {d.max():.3f} A)"
                     + (f"; the recorded drops allow at most {budget_atoms} atom(s)"
                        if budget_atoms else "; no deliberate drops are recorded for it"))


SCHEMA = 3        # bump whenever the payload's meaning changes, so old labels stop being reused


def sha(path, n=1 << 20):
    """sha256 of a file, or "" if it is absent."""
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def _indices_by_pdb(path):
    """{pdb_id: sha256 of that structure's OWN rows} from an indices csv.

    PER STRUCTURE, NOT PER FILE. The fingerprint hashed the whole job_indices.csv, which covers all
    501 structures at once -- so regenerating the indices for the 142 structures on the refold list
    would have changed that one file and invalidated EVERY label, including the 7,450 units of the
    375 + 37 structures the refold does not touch. Those would have rebuilt for no reason, hours of
    CPU to arrive at identical arrays. A structure's label depends on ITS rows, so that is what is
    hashed.
    """
    import csv as _csv
    rows = collections.defaultdict(list)
    with open(path) as fh:
        rdr = _csv.reader(fh)
        header = next(rdr, None)
        try:
            col = header.index("pdb_id")
        except (AttributeError, ValueError):
            return {}
        for r in rdr:
            if len(r) > col:
                rows[r[col].strip().strip('"')].append(",".join(r))
    return {k: hashlib.sha256("\n".join(v).encode()).hexdigest()[:16] for k, v in rows.items()}


def fingerprint_context(cfg, verbose=True):
    """(code_fp, loss_fp) -- the two parts of a label's provenance that are not per-structure.

    EXTRACTED SO THE TRAINER CAN RECOMPUTE THE SAME FINGERPRINT. It lived inline in main(), so
    anything else wanting to VERIFY a stored fingerprint had to reimplement it, and a reimplementation
    that drifted would either reject every label or accept every label -- the latter being what
    review round 8 found: `fingerprint` was required to be PRESENT and never compared, so a label
    carrying fingerprint="definitely-stale" passed.
    """
    _PX = "/home/ebrahim/Protenix"
    _ext = [os.path.join(_PX, x) for x in (
        "protenix/data/core/parser.py", "protenix/data/core/filter.py",
        "protenix/data/pipeline/dataset.py", "protenix/utils/permutation/permutation.py",
        "protenix/model/loss.py")]
    # copy_resolver.py IS PART OF THE LABEL'S PROVENANCE. It decides which copy of an identical
    # chain each model chain's truth comes from, so two caches built under different versions of
    # it hold different labels for the same pose. Without it in the fingerprint the old,
    # deposit-order labels would pass verification against a resolver-built trainer.
    _local = [os.path.join(HERE, f) for f in
              ("phase_j_build_cache.py", "phase_j_dataset.py", "phase_j_job_cifs.py",
               "copy_resolver.py")]
    # THE REPO ROOT IS ROOT's PARENT, not its grandparent. One level too high resolved outside the
    # checkout, the file never existed, and the patch was silently dropped from the fingerprint --
    # the very thing it was added to cover.
    _patch = os.path.join(os.path.dirname(ROOT), "run_model", "protenix_local.patch")
    code_fp = hashlib.sha256(b"".join(
        open(f, "rb").read() for f in _local + _ext + [_patch]
        if os.path.exists(f))).hexdigest()[:16]
    _absent = [f for f in _ext if not os.path.exists(f)]
    if _absent and verbose:
        print(f"WARNING: {len(_absent)} external file(s) absent from the code fingerprint: "
              f"{[os.path.basename(f) for f in _absent]}")
    # THE LOSS WEIGHTS ARE PART OF THE LABEL'S PROVENANCE: alpha_pae ships as 0.0, so a label built
    # under the stock weights is not the label a run with the PAE loss enabled should reuse.
    try:
        w = cfg.loss.weight
        loss_fp = hashlib.sha256(repr(sorted(
            (k, float(getattr(w, k))) for k in dir(w)
            if not k.startswith("_") and isinstance(getattr(w, k), (int, float))
        )).encode()).hexdigest()[:16]
    except Exception:
        loss_fp = "n/a"
    return code_fp, loss_fp


def unit_content_fingerprint(a, pdb, trunk_p):
    """The DATA half of unit_fingerprint: four SHAs of the files, and nothing about the code.

    SPLIT OUT SO IT CAN BE MEMOISED ACROSS PROCESSES. This is the whole cost of a fingerprint --
    sha256 of the trunk (~243 MB), the job cif and the bioassembly pickle, plus the structure's own
    indices rows -- and it is a pure function of those files. `schema`, `code` and `loss` are three
    short strings the caller already holds. Keeping them in the same string meant a persisted
    fingerprint had to be thrown away whenever the BUILDER'S SOURCE changed, so every code edit
    re-SHA'd 243 MB per unit from scratch: ~43 min off the front of every launch. The split lets the
    expensive half survive an edit that cannot possibly have changed it.

    THE COMPOSED STRING IS UNCHANGED, BYTE FOR BYTE. unit_fingerprint joins schema|code|loss onto
    this with the same "|" separator and in the same field order, so every stored fingerprint, every
    comparison and every diagnostic that parses the fields keeps working. That matters more than the
    saving: see unit_fingerprint's own docstring and resolve_trunk in phase_k_train.
    """
    return "|".join([
        f"cif={sha(os.path.join(a.mmcif_dir, f'{pdb}.cif'))}",
        f"bio={sha(os.path.join(a.bio_dir, f'{pdb}.pkl.gz'))}",
        f"idx={_indices_by_pdb(a.indices).get(pdb, 'absent')}",
        f"trunk={sha(trunk_p)}",
    ])


def unit_fingerprint(a, pdb, trunk_p, code_fp, loss_fp, content=None):
    """What this unit's label was built FROM, as one short string.

    WHY A LABEL MUST CARRY ONE. Reuse used to be `os.path.exists(out)`, decided before any check ran,
    and the payload recorded no inputs. So fixing the chain selection or the entity preparation did
    not invalidate a single label already on disk: the next run skipped them all and training would
    have mixed labels built from the old job cifs with labels built from the new ones, with nothing
    able to tell which was which. The job cif in particular is the file the whole label is derived
    from, and it is exactly what the 2026-10-14 geometry fix rewrites.

    `content` IS A MEMO, NOT A SHORTCUT PAST THE CHECK. Pass the string unit_content_fingerprint
    returned earlier for this same (pdb, trunk_p) and it is used instead of recomputing the four
    SHAs; pass nothing and they are computed here exactly as before. A caller that memoises owes
    the invalidation -- phase_k_train keys its memo on every covered file's size and mtime_ns.
    """
    return "|".join([
        f"schema={SCHEMA}",
        f"code={code_fp}",
        f"loss={loss_fp}",
        unit_content_fingerprint(a, pdb, trunk_p) if content is None else content,
    ])


# ---------------------------------------------------------------------------------------------
# INTERFACE CROPPING, for TRAINING SAMPLES ONLY.
#
# THE LIVE CROP RULE IS NOT IN THIS FILE, AND NEVER WILL BE AGAIN. It is the Protenix
# PAIR-ANCHOR crop: run_logging/crop_itm_rank.py::sample_crops_pair_anchor enumerates a
# structure's candidate crops around an interface pair's anchor tokens (ANCHOR_A = 15.0),
# run_logging/build_crop_pool.py and run_logging/build_crop_pool_protenix.py build the pool,
# run_logging/select_crop_pool.py writes the chosen crops to training/crop_final/<pdb>.npz, and
# the consumers are --crop-pool in phases/phase_k_train.py (dispatched in ONE place,
# _crop_masks) and --crop-pool in phases/phase_k_eval.py. This module does not CHOOSE a crop; it
# only SLICES a token mask somebody else chose -- see slice_cached_unit below.
#
# THE CONTACT-PLUS-MARGIN RULE THAT USED TO LIVE HERE IS DELETED. interface_crop_tokens,
# crop_tokens_from_coords, assert_pose_invariant_crop and _crop_one_pose kept every token whose
# representative atom lay within `margin` of a ground-truth cross-chain contact. Their driving
# flags --crop-margin, --crop-tokens and --crop-predicted-margin were deleted on 2026-11-13,
# which orphaned the implementation; the implementation and its measured retained-fraction table
# (51.1% kept at 10 A, and so on) are gone too, because a complete, plausible-looking
# description of a rule nothing runs kept being read as a description of the live one. Recover
# it from git history if the margin-vs-anchor comparison is ever wanted again.
#
# WHY IT IS SAFE TO CROP TRAINING AND NOT VALIDATION, which is unchanged by the switch of rule.
# The metric is pair_iptm, and Protenix computes it through calculate_normalization(N_d) =
# 1.24 * (max(N_d,19) - 15)**(1/3) - 1.8 where N_d is the token count AFTER the pair's chain
# mask -- so cropping would move the metric. Validation is left uncropped, which keeps N_d and
# therefore the 0.5775 baseline and every historical FoldBench/PXM number comparable. This is
# also the regime the base model was built under: Protenix trains at train_crop_size 256
# (configs_base.py:58) and its inference never crops.
#
# AND WHY GROUND TRUTH MAY CHOOSE THE CROP. Only training samples are cropped, and training
# already sees the ground-truth coordinates -- that is what the loss is. No GT-derived hint
# reaches the metric, because nothing is cropped at validation.
#
# WE SLICE A CACHED POST-TRUNK TENSOR, which is NOT what Protenix's CropData does. CropData crops
# before the trunk runs; our trunks are already folded at full size, so z_trunk[idx][:,idx] is a
# k-by-k window of a full-structure representation and each z[i,j] still encodes attention over
# tokens no longer present. That is arguably better matched to an uncropped validation than
# crop-then-fold would be, but it is a different thing, so their code does not apply here.


def slice_cached_unit(z, lab, keep_tok, keep_atom, dev, torch, zt_src=None,
                      pdb=None, seed=None, extras=(), roots=()):
    """Everything a cropped training unit needs, sliced and re-indexed. One implementation.

    Returns (feat_head, s_inputs, s_trunk, z_trunk, poses, n_cycle, feat_loss, label_full_coords,
    n_broken).
    `label_full_coords` is (coordinate[n_pose, k_atom, 3], mask[n_pose, k_atom]) so the per-pose
    label is sliced once per unit rather than per pose.

    ATOM INDICES ARE REMAPPED, which is the one thing here that can fail silently.
    atom_to_token_idx must point into the NEW token numbering and frame_atom_index into the NEW atom
    numbering; leaving either at its old values would score a pose against another residue's frame.
    has_frame is cleared for any token whose frame atoms did not survive -- measured as never
    happening (a token's three frame atoms belong to that token), but asserted rather than assumed.
    It is cleared in BOTH dictionaries. The head and the loss carry their own copy, from the trunk
    cache and the label npz respectively, and a token marked framed for one and unframed for the
    other is an inconsistency with no correct reading, so the clearing applies to both.
    """
    import numpy as np
    kt = np.nonzero(keep_tok)[0]
    ka = np.nonzero(keep_atom)[0]
    tok_new = np.full(keep_tok.shape[0], -1, dtype=np.int64); tok_new[kt] = np.arange(kt.size)
    atom_new = np.full(keep_atom.shape[0], -1, dtype=np.int64); atom_new[ka] = np.arange(ka.size)

    def T(a, dtype=None):
        t = torch.from_numpy(np.ascontiguousarray(a))
        return t.to(dev, dtype=dtype) if dtype else t.to(dev)

    a2t_old = np.asarray(z["ci_feat_atom_to_token_idx"]).reshape(-1)[ka]
    a2t = tok_new[a2t_old]
    if (a2t < 0).any():
        raise ValueError("an atom survived whose token did not; the masks are inconsistent")

    # WHICH FRAMES BROKE, decided once. frame_atom_index holds ATOM indices into the full atom
    # array; a -1 after remapping means one of the three atoms was not kept.
    fai_old = np.asarray(lab["lf_frame_atom_index"])[kt]
    fai = atom_new[fai_old]
    broken = (fai < 0).any(axis=-1)

    hf_head = np.asarray(z["ci_feat_has_frame"]).reshape(-1)[kt].copy()
    if broken.any():
        hf_head[broken] = 0
    feat_head = {
        "asym_id": T(np.asarray(z["ci_feat_asym_id"]).reshape(-1)[kt]),
        "has_frame": T(hf_head),
        "atom_to_token_idx": T(a2t),
        "atom_to_tokatom_idx": T(np.asarray(z["ci_feat_atom_to_tokatom_idx"]).reshape(-1)[ka]),
        "distogram_rep_atom_mask": T(np.asarray(z["ci_feat_distogram_rep_atom_mask"]).reshape(-1)[ka]),
        "is_ligand": T(np.asarray(z["ci_feat_is_ligand"]).reshape(-1)[ka]),
    }
    s_inputs = T(np.asarray(z["ci_s_inputs"])[kt]).float()
    s_trunk = T(np.asarray(z["ci_s_trunk_f32"])[kt]).float()
    # READ ONLY THE ROWS THE CROP KEEPS, when a mapping is offered.
    #
    # np.asarray(z["z_trunk"]) materialises the WHOLE pair representation -- 1,650 x 1,650 x c_z
    # is ~100 MB -- and then keeps a 256 x 256 corner, throwing away 97% of what it just read.
    # That is the single largest cost in the cropped path: cpucrop_slice measures 117 min of
    # thread time per rank per epoch. A memmap makes np.ix_ touch only the kept ROWS, so a
    # 256-of-1,650 crop reads ~15% of the bytes instead of 100%.
    #
    # zt_src IS THE MAPPING, OR None. Passing it rather than reading a flag keeps this function
    # ignorant of argparse, and None reproduces the historical path exactly.
    _zt = z["z_trunk"] if zt_src is None else zt_src
    zt_u16 = np.asarray(_zt[np.ix_(kt, kt)]) if zt_src is not None \
        else np.asarray(_zt)[np.ix_(kt, kt)]
    z_trunk = torch.from_numpy(np.ascontiguousarray(zt_u16)).to(dev).view(torch.bfloat16)
    poses = T(np.asarray(z["ci_coordinate"])[:, ka, :]).float()
    # THE REST OF THE UNIT'S POSES, SLICED BY THE SAME MASK. ci_coordinate holds 5; a 30-pose label
    # describes 25 more that live in the regenerated batch directories. This is the only place that
    # knows `ka`, and both of the trainer's crop paths (the prefetch worker and the inline recrop)
    # come through here -- widening in either caller instead meant reaching for a mask the prefetch
    # path never computes, which is exactly the UnboundLocalError that sent it here.
    if extras:
        _x = label_ordered_extra_poses(pdb, seed, lab, int(poses.shape[0]), extras, roots=roots,
                                       atom_mask=ka, trunk_z=z)
        if _x is not None:
            poses = torch.cat([poses, T(_x).float().to(poses.device)], 0)

    # THE NINE LOSS FEATURES, sliced on their own axis. resolution is a scalar; frame_atom_index
    # was remapped above; everything else is per-atom or per-token.
    hf = np.asarray(lab["lf_has_frame"]).reshape(-1)[kt].copy()
    if broken.any():
        hf[broken] = 0
        fai[broken] = 0            # never read where has_frame is 0, but must stay in range
    feat_loss = {
        "resolution": T(np.asarray(lab["lf_resolution"])),
        "is_rna": T(np.asarray(lab["lf_is_rna"]).reshape(-1)[ka]),
        "is_dna": T(np.asarray(lab["lf_is_dna"]).reshape(-1)[ka]),
        "is_ligand": T(np.asarray(lab["lf_is_ligand"]).reshape(-1)[ka]),
        "plddt_m_rep_atom_mask": T(np.asarray(lab["lf_plddt_m_rep_atom_mask"]).reshape(-1)[ka]),
        "distogram_rep_atom_mask": T(np.asarray(lab["lf_distogram_rep_atom_mask"]).reshape(-1)[ka]),
        "pae_rep_atom_mask": T(np.asarray(lab["lf_pae_rep_atom_mask"]).reshape(-1)[ka]),
        "frame_atom_index": T(fai),
        "has_frame": T(hf),
    }
    coords = np.asarray(lab["label_coordinate"])[:, ka, :]
    cmask = np.asarray(lab["label_coordinate_mask"])[:, ka]
    return (feat_head, s_inputs, s_trunk, z_trunk, poses, int(z["ci_N_cycle"]),
            feat_loss, (coords, cmask), int(broken.sum()))


def minimal_loss_inputs(lab, pose_i, dev, torch, np_mod=None):
    """The loss's ENTIRE input, from the cached label npz alone. No dataset item.

    WHY THIS EXISTS. phase_k_train cached each structure's full dataset item to supply feat_ds and
    label_dict to ProtenixLoss. That cache is the training run's memory: measured at 331-886 MB per
    item, 164 structures per rank, so 82-95 GB per rank and ~264 GB across three -- which is what
    kept breaching the box's free-RAM budget, what made the cache stop growing at --max-rss-gb, and
    therefore what degraded the pace from 2.8 to 3.4 min/step as structures began to be rebuilt
    instead of reused.

    MEASURED 2026-10-17, by recording every key access during a real calculate_losses call on four
    structures spanning 128-1,581 tokens and 2-5 chains: the loss reads exactly NINE feature keys
    and TWO label keys, and all eleven are already in the cached label npz. feat_ds and label_dict
    contributed nothing. So the item is not needed to compute the loss -- only to run
    check_alignment, which is a provenance assertion and belongs in a preflight.

    The nine are LOSS_FEATS, stored as lf_<name>; the two are label_coordinate and
    label_coordinate_mask, which phase_k_train was already overwriting from this same file.

    Returns (feat, label_dict). Everything lands on `dev`, because a numpy array left as numpy is
    converted by Protenix with torch.as_tensor into a CPU tensor and then PDELoss builds its bin
    boundaries on the CPU too, computing the whole loss there.
    """
    import numpy as np
    feat = {}
    for k in LOSS_FEATS:
        v = np.asarray(lab[f"lf_{k}"])
        feat[k] = torch.as_tensor(v).to(dev) if v.dtype != object else lab[f"lf_{k}"]
    ld = {"coordinate": torch.as_tensor(lab["label_coordinate"][pose_i], dtype=torch.float32,
                                        device=dev),
          "coordinate_mask": torch.as_tensor(
              lab["label_coordinate_mask"][pose_i].astype(np.float32), device=dev)}
    return feat, ld


# Every array a cached unit must carry for the replay and the loss to read it. A payload missing one
# of these is not reusable however good its fingerprint looks.
#
# THE lf_* ARRAYS ARE PART OF THIS. They were left out, so an npz holding only the five structural
# members passed reuse and was then REFUSED by the replay -- the gate that runs later caught what the
# gate that decides reuse did not, which is the wrong way round.
REQUIRED = ("fingerprint", "schema", "label_coordinate", "label_coordinate_mask", "sample_index")


def stale(out, want, n_pose=None):
    """True when `out` cannot be reused: absent, unreadable, incomplete, or built from other inputs.

    THE FINGERPRINT ALONE IS NOT INTEGRITY. This checked only that the `fingerprint` member matched,
    so an npz holding nothing BUT a correct fingerprint was considered a usable label -- and a
    truncated write that happened to keep that member would be reused forever. The required arrays
    must be present, agree with each other on the pose count, and carry no non-finite coordinate.
    """
    if not os.path.exists(out):
        return True
    try:
        with np.load(out, allow_pickle=False) as z:
            if any(k not in z.files for k in REQUIRED):
                return True
            if str(z["fingerprint"]) != want:
                return True
            if int(z["schema"]) != SCHEMA:
                return True
            if any(f"lf_{k}" not in z.files for k in LOSS_FEATS):
                return True
            lc, lm, ks = z["label_coordinate"], z["label_coordinate_mask"], z["sample_index"]
            if lc.ndim != 3 or lc.shape[:2] != lm.shape[:2] or lc.shape[0] != ks.shape[0]:
                return True
            if n_pose is not None and lc.shape[0] != n_pose:
                return True
            # resolution has to be a single finite number inside the loss window, or the confidence
            # terms are silently zero for every pose of this unit
            rr = np.asarray(z["lf_resolution"]).reshape(-1)
            if rr.size < 1 or not np.isfinite(rr[0]):
                return True
            if not np.isfinite(lc[lm.astype(bool)]).all():
                return True
            if len(set(int(v) for v in ks)) != len(ks):
                return True
    except Exception:                                   # truncated or not an npz
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--out-dir", default=None,
                    help="where label npz files are written. DEFAULTS TO <fold>/labels, so it "
                         "follows --fold. It used to be hardcoded to training/fold/labels, which "
                         "meant --fold training/fold_regen wrote its labels into the fold root's "
                         "label directory -- labels built from one root's trunks, filed under "
                         "another. The fingerprint stores trunk=sha(trunk_p) so a mismatch would be "
                         "caught on the next run rather than trained on, but the files would "
                         "already be in the wrong place.")
    ap.add_argument("--indices", default=f"{ROOT}/training/prep/job_indices.csv")
    ap.add_argument("--bio-dir", default=f"{ROOT}/training/prep/job_bioassembly")
    ap.add_argument("--mmcif-dir", default=f"{ROOT}/training/prep/job_cifs")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index", default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400)
    ap.add_argument("--coord-tol", type=float, default=0.01,
                    help="max |pose - cif| A for a sample match; cif coordinates have 3 decimals")
    ap.add_argument("--coord-margin", type=float, default=0.5,
                    help="every OTHER pose must be at least this far from a matched cif")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated pdb ids")
    ap.add_argument("--unit-seeds", default="",
                    help="lo-hi inclusive: label only units whose SEED is in this range. Needed to "
                         "backfill while a fold is still writing: --only takes a structure and then "
                         "labels every trunk it has, including one the folder may be partway "
                         "through writing. A torn npz is not reliably a load error, so the safe "
                         "move is to not read the seed currently being folded at all.")
    ap.add_argument("--require-complete", action="store_true",
                    help="fail unless every unit of the MANIFEST has a label in one of "
                         "--label-dirs. Successful completion otherwise means only that the units "
                         "which had trunks were labelled, which is not training-set completeness. "
                         "Pass this before training; leave it off for incremental builds.")
    ap.add_argument("--manifest-selection", default=f"{ROOT}/train_val_splits/cache_train_structures.csv",
                    help="THE MANIFEST IS THE SELECTION TIMES THE SEEDS, NOT ANY queue.tsv. Measured "
                         "2026-10-15: training/fold, fold_regen and fold_deferred hold queues of "
                         "733, 723 and 1180 units, summing to 2636 against an intended 5010 -- each "
                         "queue is the REMNANT of one stage, whatever was left to fold at the time. "
                         "Asserting completeness against one of them would pass over 733 units "
                         "while 4277 went unchecked.")
    ap.add_argument("--manifest-seeds", default="500000-500009",
                    help="the seed range the manifest expects per structure, inclusive.")
    ap.add_argument("--label-dirs", default="",
                    help="comma-separated label directories to satisfy the manifest from. The "
                         "trunks live in several roots and so do their labels, so completeness is a "
                         "question about the UNION. Defaults to --out-dir alone.")
    ap.add_argument("--manifest-skip", default="",
                    help="comma-separated pdb ids the manifest must NOT expect, each a deliberate, "
                         "documented drop -- 9mx1 is one: 2941 residues against Protenix's 2560 "
                         "token limit (runner/inference.py:399), so it cannot be folded at all.")
    # THE SCORED INTERFACES. The resolver chooses the copy arrangement that minimises the fit
    # error over these, so the builder has to know them; it previously did not need a pool at all.
    # Comma-separated and paired positionally, because a cohort spans both folds.
    ap.add_argument("--pool-csv", default=f"{ROOT}/training/fold/pool.csv,"
                                          f"{ROOT}/validation/fold/pool.csv")
    ap.add_argument("--roles", default=f"{ROOT}/training/fold/chain_roles_all.csv,"
                                       f"{ROOT}/validation/fold/chain_roles_all83.csv")
    # THE POSE SOURCES, AS "<dir>:<base>" SPECS. Defaults to EXTRA_SPECS, so every existing caller
    # -- rescue_ost_mapping.py reads that constant's spelling -- keeps the behaviour it had.
    ap.add_argument("--extra", default=",".join(EXTRA_SPECS),
                    help="comma-separated <dir>:<base> pose sources appended to the trunk's own "
                         "poses. Pose i of <dir>/<pdb>/free_<seed>.npz IS sample <base>+i, which "
                         "is rediffuse_batch.py's --sample-base. Empty string disables.")
    # AN ID LIST, NOT A COUNT. A count passes on 27 wanted ids plus 3 strays, which is exactly the
    # state a seed caught mid-generation is in. Parsed by phase_k_eval.parse_sample_ids.
    ap.add_argument("--pose-ids", default="",
                    help="the sample ids a unit must hold EXACTLY, e.g. '0-4,100-109,200-214' for "
                         "the 30-pose pool. Missing, unexpected or duplicated ids are a refusal. "
                         "Empty = accept whatever is on disk (the old behaviour).")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--report", default=None, help="csv of what was built")
    a = ap.parse_args()
    # THE POSE SPEC, DERIVED ONCE. --extra names the sources, --pose-ids the exact id set a unit
    # must hold. The ids are parsed by phase_k_eval.parse_sample_ids, the same function
    # phase_k_train uses for --sample-ids, so one range spelling describes a candidate set
    # project-wide; a second parser here is how two flags drift apart.
    import phase_k_eval as _PKE_PARSE
    _extra_specs = tuple(x.strip() for x in a.extra.split(",") if x.strip())
    _extra_roots = tuple(dict.fromkeys(os.path.abspath(path) for path in (
        a.fold, os.path.join(ROOT, "training", "fold"), os.path.join(ROOT, "validation", "fold"))))
    _want_ids = _PKE_PARSE.parse_sample_ids(a.pose_ids) if a.pose_ids else None
    if _want_ids is not None:
        _dupes = sorted({i for i in _want_ids if _want_ids.count(i) > 1})
        if _dupes:
            raise SystemExit(f"--pose-ids lists {_dupes} more than once")
        print(f"  pose spec: {len(_want_ids)} id(s) required exactly {_want_ids[:6]}"
              f"{'...' if len(_want_ids) > 6 else ''} from sources {_extra_specs}", flush=True)

    import torch
    import phase_j_dataset as DS
    from protenix.data.pipeline.dataset import get_datasets
    from protenix.utils.permutation.permutation import SymmetricPermutation
    import copy_resolver as CR
    import phase_k_eval as PKE
    from protenix.utils.permutation import atom_permutation

    cfg = DS.build_configs(a.crop_size, a.indices, a.bio_dir, a.mmcif_dir, a.msa_root,
                           a.seq_index, a.msa_root)
    err = os.path.join(ROOT, "training", "prep", "dataset_errors")
    os.makedirs(err, exist_ok=True)
    train, _ = get_datasets(cfg, err)
    global RES_MIN, RES_MAX
    RES_MIN, RES_MAX = cfg.loss.resolution.min, cfg.loss.resolution.max
    byp = merged_lookup(train)
    perm = SymmetricPermutation(cfg, error_dir=err)
    _pools = [x.strip() for x in a.pool_csv.split(",") if x.strip()]
    _roleses = [x.strip() for x in a.roles.split(",") if x.strip()]
    if len(_pools) != len(_roleses):
        raise SystemExit(f"STOP: --pool-csv names {len(_pools)} file(s) but --roles names "
                         f"{len(_roleses)}; they are paired positionally")
    iface_pairs = {}
    print(f"dataset: {len(train)} datapoints over {len(byp)} structures")

    units = sorted(glob.glob(f"{a.fold}/trunks/*/*.npz"))
    # AN EMPTY DISCOVERY IS A FAILURE. Globbing whatever trunks exist means a wrong --fold prints
    # "0 cached unit(s) to label", writes an empty report and exits 0 -- a zero-work run that reads
    # as success.
    if not units:
        raise SystemExit(f"STOP: no trunk npz under {a.fold}/trunks. Wrong --fold, or the fold has "
                         "not written any unit yet.")
    # THE EXPECTED SET IS EXPLICIT, NOT WHATEVER IS ON DISK. Discovery cannot see a unit that has no
    # trunk file, so a fold that died partway looks complete. The queue is the contract.
    queue = f"{a.fold}/queue.tsv"
    want_units = set()          # the queue's contract, empty when the queue is not consulted
    if os.path.exists(queue) and not (a.only or a.limit or a.stride != 1):
        # queue.tsv columns are: mode, pdb, target, tag, SEED. Reading the seed from f[0] took the
        # mode instead, so every queued unit looked absent and the note fired on all 501.
        for line in open(queue):
            f = line.split()
            if len(f) >= 5:
                want_units.add((f[1].strip().lower(), f[4].strip()))
        have = {(os.path.basename(os.path.dirname(u)).lower(),
                 os.path.basename(u)[:-4].split("_")[-1]) for u in units}
        gap = want_units - have
        if gap:
            # A NOTE IS NOT A GATE. Incremental builds are the normal case while a fold is in
            # flight, so this cannot be fatal by default -- but a run that finishes having labelled
            # a SUBSET exits 0, and "build_cache succeeded" then reads as "the training set is
            # complete" when it is not. --require-complete makes the queue's contract enforceable.
            msg = (f"{len(gap)} of {len(want_units)} queued unit(s) have no trunk yet, "
                   f"e.g. {sorted(gap)[:3]} -- this run labels {len(have)} of them")
            if a.require_complete:
                raise SystemExit(f"STOP: {msg}\n  --require-complete was given: every queued unit "
                                 f"must have a trunk and a label before training. Re-run without "
                                 f"it to build incrementally while the fold is still going.")
            print(f"NOTE: {msg}")
            print("  (this run is INCOMPLETE by the queue's own contract; pass --require-complete "
                  "to make that fatal, and do so before training)")
        gap_units = gap
    if a.only:
        keep = {x.strip().lower() for x in a.only.split(",") if x.strip()}
        units = [u for u in units if os.path.basename(os.path.dirname(u)).lower() in keep]
        if not units:
            raise SystemExit(f"STOP: --only {a.only} matched no unit under {a.fold}/trunks")
    if a.unit_seeds:
        try:
            _lo, _hi = (int(x) for x in a.unit_seeds.split("-"))
        except ValueError:
            raise SystemExit(f"STOP: --unit-seeds {a.unit_seeds!r} is not lo-hi")
        _before = len(units)
        def _sd(u):
            try:
                return int(os.path.basename(u)[:-4].split("_")[-1])
            except ValueError:
                return None
        units = [u for u in units if _sd(u) is not None and _lo <= _sd(u) <= _hi]
        print(f"--unit-seeds {_lo}-{_hi}: {len(units)} of {_before} discovered unit(s) kept")
        if not units:
            raise SystemExit(f"STOP: --unit-seeds {a.unit_seeds} matched no unit")
    units = units[a.offset::a.stride]
    if a.limit:
        units = units[:a.limit]
    print(f"{len(units)} cached unit(s) to label")
    # ONE FINGERPRINT OF THE CODE AND THE LOSS CONFIG, shared by every unit of this run.
    # THE EXTERNAL CODE IS PART OF THE LABEL. Hashing only our three local scripts left out what
    # actually derives the label: Protenix's mmCIF parser, its training dataset and the symmetric
    # permutation. A change there -- including the local patch we carry -- would not have
    # invalidated a single cached label.
    _PX = os.environ.get("PROTENIX_ROOT", os.path.expanduser("~/Protenix"))
    code_fp, loss_fp = fingerprint_context(cfg)

    # --out-dir FOLLOWS --fold unless given explicitly. Resolved here, after parsing, so the
    # default tracks whatever --fold ended up being.
    if not a.out_dir:
        a.out_dir = os.path.join(a.fold, "labels")
    print(f"fold root {a.fold}\nlabels -> {a.out_dir}")
    os.makedirs(a.out_dir, exist_ok=True)
    rows, skipped, t0, reused = [], [], time.time(), 0
    # THE DATASET ITEM IS BUILT ONCE PER STRUCTURE, not once per unit: every seed of a structure
    # shares the same label, and building it is the expensive half.
    # THE JOB CIF'S OWN RECORD of residues it could not place, per structure. It is the only reason
    # a label atom may legitimately be absent from the cif, so it is the budget for masking one.
    dropped_residues, masked_rows = {}, []
    _ur = os.path.join(os.path.dirname(a.mmcif_dir), "unplaced_residues.csv")
    if os.path.exists(_ur):
        import csv as _csv2
        for _r in _csv2.DictReader(open(_ur)):
            dropped_residues[_r["pdb"]] = dropped_residues.get(_r["pdb"], 0) + \
                int(_r.get("unplaced") or 0) + int(_r.get("misplaced") or 0)
        print(f"drop record: {_ur} -> {sum(1 for v in dropped_residues.values() if v)} structure(s) "
              f"with at least one deliberately dropped residue")
    else:
        print(f"WARNING no drop record at {_ur}; no label atom may be masked, so a structure whose "
              f"job cif vetoed a residue will be refused rather than supervised without it")
    cached_item, cif_atoms = {}, {}
    for n, up in enumerate(units, 1):
        pdb = os.path.basename(os.path.dirname(up))
        arm_seed = os.path.basename(up)[:-4]
        out = os.path.join(a.out_dir, pdb, f"{arm_seed}.npz")
        # REUSE ONLY WHAT WAS BUILT FROM THESE INPUTS. `os.path.exists(out)` let a label written
        # before an upstream fix survive it untouched.
        fprint = unit_fingerprint(a, pdb, up, code_fp, loss_fp)
        # THE TRUNK'S POSE COUNT, so a label that does not describe this unit's poses is not reused.
        try:
            with np.load(up, allow_pickle=False) as _z:
                _np_pose = int(np.asarray(_z["ci_coordinate"]).shape[0]) \
                    if "ci_coordinate" in _z.files else None
        except Exception:
            _np_pose = None
        # THE EXPECTED COUNT, NOT THE TRUNK'S. With --pose-ids the label is meant to hold the whole
        # pool, so reusing a label built at the trunk's 5 is exactly the bug this change fixes:
        # the 3,542 labels already on disk would all have read as fresh.
        if _want_ids is not None:
            _np_pose = len(_want_ids)
        if not a.overwrite and not stale(out, fprint, n_pose=_np_pose):
            reused += 1
            continue
        try:
            if pdb not in byp:
                raise ValueError(f"no dataset datapoint for {pdb}")
            if pdb not in cached_item:
                # FIRST DATAPOINT OF THE STRUCTURE. With crop_size past the largest job there is no
                # crop, so every datapoint of a structure describes the whole system; which interface
                # was the sampling reason does not change the atoms.
                cached_item[pdb] = train[byp[pdb][0]]
            item = cached_item[pdb]
            feat_ds, label_dict, label_full = (item["input_feature_dict"], item["label_dict"],
                                               item["label_full_dict"])
            z, feat_npz, poses = load_trunk(up)
            check_alignment(feat_npz, feat_ds, pdb)
            # The pose directory is resolved BY THE TRUNK, not by seed_dir's "exactly one finished
            # directory": a refold leaves a second finished directory for the same seed, which
            # seed_dir refuses and poses/index.tsv mis-names. On a seed with one directory this is
            # the same work seed_dir + sample_indices did, so no training label changes.
            ud, ks = resolve_seed_dir(a.fold, pdb, arm_seed.split("_")[-1], poses,
                                      a.coord_tol, a.coord_margin)
            # THEN WIDEN TO THE BATCHES ON DISK. The line above decided the directory against the
            # trunk; this one adds the regenerated poses to it without a count requirement, which
            # is the only way a 30-pose label can come off a 5-pose trunk. See append_extra_poses.
            poses, ks, pose_src = append_extra_poses(
                pdb, arm_seed.split("_")[-1], poses, ks, z, _extra_specs,
                roots=_extra_roots, want_ids=_want_ids)

            # PER POSE. The chain and atom permutation is chosen to match THIS pose, so a label
            # permuted for one pose is the wrong label for another. permute_label_to_match_mini_
            # rollout MUTATES label_dict via dict.update, so each pose gets its own copy and the
            # structure's pristine label is never consumed.
            # THE COPY ARRANGEMENT IS THE RESOLVER'S, NOT THE VENDOR PERMUTATION'S.
            #
            # permute_label_to_match_mini_rollout was called here once per pose with that pose's
            # coordinates, and both of its gate flags are enabled, so it ran and did update the
            # label. It nonetheless returned the IDENTITY arrangement on all 60 ambiguous
            # candidates of the overfit set -- it never permuted -- leaving the deposit-order
            # correspondence in place. The resulting labels fit 10.3-19.7 A where the other
            # arrangement fits 1.37-1.47 A, and the true table built from them compressed one
            # blueprint's sibling spread to 0.107-0.270 instead of 0.157-0.973.
            #
            # The resolver enumerates the arrangements of chemically identical chains and takes
            # the one with the lowest mean scored-interface fit error. Measured after this
            # change: 2vyr/500000's true table against DockQ under the same arrangement goes from
            # r=0.279 to r=0.994, and 18 of 20 overfit units come out byte-identical because they
            # have no interchangeable copies to resolve.
            #
            # ATOM permutation is still the vendor's: this replaces the CHAIN-level decision
            # only, and the two are independent steps.
            if pdb not in iface_pairs:
                _pp = []
                for _pool, _roles in zip(_pools, _roleses):
                    _m, _u = PKE.interface_chain_pairs(_pool, _roles)
                    _pp += _m.get(pdb, [])
                if not _pp:
                    raise ValueError(f"{pdb}: no scored interface in {_pools}; the resolver "
                                     f"cannot choose an arrangement without one")
                iface_pairs[pdb] = _pp
            lc, lm, carr = [], [], []
            for i in range(len(poses)):
                x = torch.as_tensor(poses[i], dtype=torch.float32)[None]
                ld = copy.deepcopy(label_dict)
                _res = CR.resolve(feat_ds,
                                  np.asarray(ld["coordinate"], dtype=np.float64),
                                  np.asarray(ld["coordinate_mask"]).astype(bool),
                                  np.asarray(poses[i], dtype=np.float64),
                                  iface_pairs[pdb])
                if not _res.resolvable:
                    raise ValueError(f"{pdb}/{arm_seed} pose {i}: the copy arrangement is "
                                     f"unresolvable ({_res.why}); a hard error by design")
                ld["coordinate"] = torch.as_tensor(_res.coord, dtype=torch.float32)
                ld["coordinate_mask"] = torch.as_tensor(_res.mask.astype(np.float32))
                # ATOM PERMUTATION ONLY, CALLED DIRECTLY.
                #
                # NOT permute_label_to_match_mini_rollout. That wrapper runs the chain step and
                # then the atom step, and its chain step rebuilds the coordinates from
                # `label_full_dict` -- the pristine, deposit-order label -- so it OVERWRITES
                # whatever the resolver just assigned. Verified: with the wrapper still in place
                # the builder's output was byte-identical to the pre-resolver labels (max
                # difference 0.0000) and differed from the resolver's own rebuild by the full
                # swap distance of 51.444 A. The wiring looked correct and did nothing.
                #
                # So the atom step is invoked on its own, with exactly the arguments the wrapper
                # passes it, on the chain arrangement the resolver chose.
                _apd, _log, _ = atom_permutation.run(
                    pred_coord=x[0],
                    true_coord=ld["coordinate"],
                    true_coord_mask=ld["coordinate_mask"],
                    ref_space_uid=feat_ds["ref_space_uid"],
                    atom_perm_list=feat_ds["atom_perm_list"],
                    permute_label=True,
                    error_dir=os.path.join(err, "atom_permutation"),
                    global_align_wo_symmetric_atom=(
                        cfg.atom_permutation.global_align_wo_symmetric_atom))
                if cfg.atom_permutation.train.mini_rollout:
                    ld.update(_apd)
                lc.append(ld["coordinate"].detach().cpu().numpy().astype(np.float32))
                lm.append(ld["coordinate_mask"].detach().cpu().numpy().astype(np.uint8))
                # THE ARRANGEMENT TRAVELS WITH THE LABEL. Stored as {model chain: label chain it
                # takes its truth from}, so a consumer can say which REFERENCE chain each model
                # chain's truth belongs to without re-deriving anything. Without it, a reader has
                # only the static roles table, which still calls an interface by the chains it
                # had in deposit order -- and a join on that name silently pairs one interface's
                # score with another interface's label whenever the copies were swapped.
                carr.append(json.dumps({str(k): int(v) for k, v
                                        in sorted(_res.arrangement.items())}))

            if pdb not in cif_atoms:
                cif_atoms[pdb] = label_atom_coords(os.path.join(a.mmcif_dir, f"{pdb}.cif"))
            _cif_pts, _max_res_atoms = cif_atoms[pdb]
            _budget = dropped_residues.get(pdb, 0) * _max_res_atoms
            lm, n_unresolved = check_label(lc, lm, _cif_pts, pdb, arm_seed,
                                           budget_atoms=_budget)
            if n_unresolved:
                masked_rows.append({"pdb": pdb, "unit": arm_seed, "atoms_masked": n_unresolved,
                                    "budget_atoms": _budget,
                                    "dropped_residues": dropped_residues.get(pdb, 0)})
            payload = {"fingerprint": np.array(fprint), "schema": np.array(SCHEMA),
                       "label_coordinate": np.stack(lc), "label_coordinate_mask": np.stack(lm),
                       "copy_arrangement": np.array(carr),
                       "sample_index": ks, "pdb": pdb, "unit": arm_seed,
                       "dataset_index": byp[pdb][0], "n_pose": len(poses),
                       # WHICH GENERATION SET EACH POSE CAME FROM, and the trunk it was built on.
                       # Needed so the fixed-noise poses are never pooled with the free ones as
                       # ordinary siblings, and so a label can be traced to its structure file.
                       "pose_source": np.array(pose_src),
                       "trunk_sha": np.array(sha(up)),
                       "trunk_path": np.array(os.path.relpath(up, ROOT))}
            # THE RESOLUTION GATE, CHECKED RATHER THAN DISCOVERED. loss.py:1735-1752 compares
            # feat["resolution"] against loss.resolution and ZEROES all four confidence terms when it
            # falls outside -- no error, no warning, a total loss of exactly 0.000000. Every prepared
            # row read -1.0 until the job cif was given its resolution, so this is a measured failure
            # mode, not a hypothetical. A unit the loss would ignore is refused here instead, where
            # it is counted.
            rr = float(np.asarray(feat_ds["resolution"]).reshape(-1)[0])
            if not (RES_MIN <= rr <= RES_MAX):
                raise ValueError(f"resolution {rr} is outside the loss's [{RES_MIN}, {RES_MAX}]; "
                                 "the confidence loss would be zero for every pose of this unit")
            for k in LOSS_FEATS:
                if k not in feat_ds:
                    raise ValueError(f"the dataset item has no {k}, which the confidence loss reads")
                v = feat_ds[k]
                payload[f"lf_{k}"] = (v.detach().cpu().numpy() if torch.is_tensor(v)
                                      else np.asarray(v))
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # WRITTEN THROUGH A FILE HANDLE. np.savez_compressed given a PATH appends ".npz" to
            # it, so a temp name ending in ".part" became "....part.npz" and the rename failed.
            tmp = out + ".part"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, **payload)
            os.replace(tmp, out)       # atomic: a reader never sees a half-written label
            rows.append({"pdb": pdb, "unit": arm_seed, "n_pose": len(poses),
                         "sample_index": " ".join(str(int(x)) for x in ks),
                         "n_atom": int(poses.shape[1]),
                         "resolved_atoms": int(np.stack(lm).sum(1).max())})
        except Exception as e:                      # noqa: BLE001 -- the reason is the output
            skipped.append({"pdb": pdb, "unit": arm_seed, "why": str(e).replace("\n", " ")[:300]})
            print(f"  SKIP {pdb}/{arm_seed}: {str(e)[:200]}")
        if n % 25 == 0 or n == len(units):
            el = time.time() - t0
            print(f"  {n}/{len(units)}  built {len(rows)}  skipped {len(skipped)}  "
                  f"{el/n:.2f} s/unit")

    print(f"\nbuilt {len(rows)} label set(s), reused {reused} already matching their inputs, "
          f"skipped {len(skipped)}")
    if masked_rows:
        import collections as _c2
        byp = _c2.Counter(r["pdb"] for r in masked_rows)
        tot = sum(r["atoms_masked"] for r in masked_rows)
        print(f"MASKED UNRESOLVED: {tot} label atom(s) over {len(masked_rows)} unit(s) and "
              f"{len(byp)} structure(s) had no counterpart in the job cif and were marked "
              f"unresolved rather than supervised. Each is within that structure's recorded drop "
              f"budget; see unplaced_residues.csv.")
        for _p, _n in byp.most_common(8):
            _ex = next(r for r in masked_rows if r["pdb"] == _p)
            print(f"    {_p}: {_n} unit(s), {_ex['atoms_masked']} atom(s) each, "
                  f"{_ex['dropped_residues']} dropped residue(s), budget {_ex['budget_atoms']}")
    if a.report:
        import csv
        with open(a.report, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["pdb", "unit", "n_pose", "sample_index", "n_atom",
                                               "resolved_atoms"], lineterminator="\n")
            w.writeheader(); w.writerows(rows)
        print(f"wrote {a.report}")
        if skipped:
            sp = a.report.replace(".csv", "_skipped.csv")
            with open(sp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["pdb", "unit", "why"], lineterminator="\n")
                w.writeheader(); w.writerows(skipped)
            print(f"wrote {sp}")
    # THE MANIFEST MUST ACCOUNT FOR EVERY INTENDED UNIT, AND BY LABEL ON DISK, not by what this run
    # happened to do. A run that reused 3,000 labels and built 11 is a success and says nothing about
    # the other 2,000; conversely a label can be absent because its trunk never arrived, because it
    # skipped, or because an earlier run wrote it somewhere else (see --out-dir, which used not to
    # follow --fold). Only looking for the file distinguishes "complete" from "this run worked".
    if a.require_complete:
        import csv as _csv
        lo, hi = (int(x) for x in a.manifest_seeds.split("-"))
        skip = {x.strip().lower() for x in a.manifest_skip.split(",") if x.strip()}
        with open(a.manifest_selection) as fh:
            pdbs = [r["pdb"].strip().lower() for r in _csv.DictReader(fh)]
        intended = {(p, str(sd)) for p in pdbs if p not in skip for sd in range(lo, hi + 1)}
        dirs = [d.strip() for d in a.label_dirs.split(",") if d.strip()] or [a.out_dir]
        found, missing = set(), []
        for u in sorted(intended):
            if any(os.path.exists(os.path.join(d, u[0], f"free_{u[1]}.npz")) for d in dirs):
                found.add(u)
            else:
                missing.append(u)
        print(f"\nMANIFEST: {len(found)} of {len(intended)} intended unit(s) have a label")
        print(f"  manifest = {len(pdbs) - len(skip & set(pdbs))} structure(s) x seeds "
              f"{lo}-{hi}, from {a.manifest_selection}")
        print(f"  skipped by name: {sorted(skip) or 'none'}")
        print(f"  label dirs searched: {dirs}")
        if missing:
            import collections as _c
            byp = _c.Counter(u[0] for u in missing)
            raise SystemExit(
                f"STOP: {len(missing)} intended unit(s) over {len(byp)} structure(s) have NO label "
                f"in any of {dirs}.\n  worst: {byp.most_common(5)}\n"
                f"  The training set is INCOMPLETE. Either build them, or add a deliberate drop to "
                f"--manifest-skip and record it in docs/cached_training.md.")

    # A SKIP IS A FAILURE, not a statistic. Training on a subset chosen by which labels happened to
    # build is the kind of silent selection this project keeps finding; the caller decides.
    if skipped:
        raise SystemExit(f"STOP: {len(skipped)} unit(s) have no label. Each reason is in the skipped "
                         "csv; investigate before training, and record anything genuinely dropped "
                         "in docs/cached_training.md.")


if __name__ == "__main__":
    main()


def label_ordered_extra_poses(pdb, seed, lab, n_trunk, extras, roots=(), atom_mask=None,
                              trunk_z=None):
    """The pose coordinates for label rows `n_trunk`..end, IN THE LABEL'S OWN ROW ORDER.

    WHY THE TRAINER NEEDS THIS AT ALL. Every trunk npz stores 5 poses in `ci_coordinate`, and that is
    the only pose source the trainer ever had; the other 25 of a 30-pose unit live in the regenerated
    batch directories. So a 30-pose label could be trained against at most 5 poses, and asking for
    more drew from five rows while the label described thirty. append_extra_poses solves the same
    problem at BUILD time; this is its read-time counterpart, and it deliberately reuses
    extra_pose_sources and same_trunk rather than re-deriving where a pose lives.

    THE LABEL IS THE ORDER, NOT sorted(ids). Row r of `label_coordinate` belongs to pose
    `sample_index[r]`, and the trunk's own rows are NOT in id order -- a 5-pose unit's ids come back
    [0, 4, 3, 2, 1]. So the rows here are built by walking the label's `sample_index` from n_trunk
    onward and fetching that id, never by sorting. Position for id is the substitution this file
    already records going unnoticed once, when 5 poses made the two coincide.

    AND THE LABEL'S OWN PROVENANCE IS CHECKED, not just the id. `pose_source[r]` says which
    directory the label took that pose from; if the bank offers the same id from a different
    directory, the two disagree about what pose r IS and this refuses. That is the failure a bare id
    lookup cannot see, because ids are reused across batches by construction.

    Returns a float32 array [n_extra, n_atom_kept, 3], already sliced by `atom_mask` when given, so
    it concatenates onto the cropped trunk poses the slicer returned.
    """
    ids = [int(x) for x in np.asarray(lab["sample_index"]).reshape(-1)]
    if "pose_source" not in getattr(lab, "files", []):
        raise ValueError(f"{pdb}/{seed}: the label stores no `pose_source`, so which generation set "
                         f"each pose came from is unknown and rows cannot be verified. Rebuild it.")
    srcs = [str(x) for x in np.asarray(lab["pose_source"]).reshape(-1)]
    if len(srcs) != len(ids):
        raise ValueError(f"{pdb}/{seed}: {len(ids)} sample_index but {len(srcs)} pose_source")
    want = ids[int(n_trunk):]
    want_src = srcs[int(n_trunk):]
    if not want:
        return None
    bank = extra_pose_sources(extras, pdb, seed, roots=roots) if extras else {}
    missing = [i for i in want if i not in bank]
    if missing:
        raise ValueError(
            f"{pdb}/{seed}: {len(missing)} pose(s) the label describes are not in any batch "
            f"directory, e.g. {missing[:6]}. The label was built from a pose set that is no longer "
            f"on disk, or --extra-poses names fewer directories than the build did.")
    bad = [(i, bank[i][1], s) for i, s in zip(want, want_src) if bank[i][1] != s]
    if bad:
        raise ValueError(
            f"{pdb}/{seed}: {len(bad)} pose(s) resolve to a DIFFERENT generation set than the label "
            f"recorded, e.g. {bad[:3]} (id, found, label). Ids repeat across batches, so this would "
            f"train the head on one pose against another pose's label.")
    # THE BATCHES MUST BELONG TO THIS TRUNK, asked once per distinct file rather than per pose.
    if trunk_z is not None:
        for path in sorted({bank[i][2] for i in want}):
            same_trunk(path, trunk_z, pdb, seed)
    rows = []
    for i in want:
        c = np.asarray(bank[i][0], dtype=np.float32)
        rows.append(c if atom_mask is None else c[atom_mask, :])
    return np.stack(rows, 0)
