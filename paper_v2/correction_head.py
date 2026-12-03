#!/usr/bin/env python
"""A SMALL CORRECTION HEAD on top of a frozen confidence score, and the ablation harness for it.

WHY. The frozen score is driven by the shared context, not by the candidate's own geometry: 78.8%
of its variance sits between targets, 19.7% between seeds of one target, 1.4% within a seed, and
inside a seed it tracks sibling agreement (R^2 0.148) far better than true quality (R^2 0.020).
This head adds a correction so the score can respond to geometry, while leaving the across-target
calibration intact -- which is why it is a CORRECTION on the frozen score and not a replacement,
and why it is initialised to emit exactly zero.

WHAT THE PROBE IS FOR. The real question is what a full-scale cache should store. So every input
block is switchable from the command line (--inputs, --bins, --near-only) and the experiment that
matters first is "which ablation still fits", not "which ablation generalises". --overfit runs
that, and --shuffle-within-seed is its control: a head that fits shuffled labels just as well has
only shown capacity.

LAYOUT (one record = one interface x one candidate pose):
    pair inputs -> shared MLP per ordered cross-chain pair -> (vector, importance)
    -> softmax-weighted average over pairs -> one vector per record
    -> final layer(vector, sizes, frozen score) -> scalar correction
    -> final score = frozen score + alpha * correction

NOTHING HERE TOUCHES A GPU BY DEFAULT (--device cpu) and nothing here writes into training/fold.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------
# The frozen score's own arithmetic, reproduced from the stored bins.
# ----------------------------------------------------------------------------------------------
# Pinned against protenix.model.sample_confidence: get_bin_centers(0, 32, 64) is
# arange(64)*0.5 + 0.25, and calculate_normalization(N) is 1.24*(max(N,19)-15)^(1/3) - 1.8.
# The max(N, 19) guard is NOT cosmetic -- below 19 tokens the cube root goes negative and d0 would
# flip sign -- so it is carried here rather than simplified away.


def bin_centers(min_bin=0.0, max_bin=32.0, no_bins=64, dtype=torch.float32, device="cpu"):
    width = (max_bin - min_bin) / no_bins
    return torch.arange(no_bins, dtype=dtype, device=device) * width + min_bin + 0.5 * width


def d0_of(n_pair_tokens):
    return 1.24 * (max(int(n_pair_tokens), 19) - 15) ** (1.0 / 3.0) - 1.8


def tm_weights(n_pair_tokens, min_bin=0.0, max_bin=32.0, no_bins=64,
               dtype=torch.float32, device="cpu"):
    """w(e) = 1 / (1 + (e/d0)^2) at the bin centres -- the frozen score's own per-bin weight."""
    c = bin_centers(min_bin, max_bin, no_bins, dtype=dtype, device=device)
    return 1.0 / (1.0 + (c / d0_of(n_pair_tokens)) ** 2)


def frozen_iptm_from_bins(ab_ag, ag_ab, n_pair_tokens, live_rows_ab=None, live_rows_ag=None,
                          min_bin=0.0, max_bin=32.0):
    """Reproduce the frozen score from the cached probabilities. [..., R, C, B] -> [...].

    s[i,j] = sum_b p[i,j,b] * w(b); the row value is the mean of s over the row's cross-chain
    partners; the score is the max over KEPT rows, and kept rows are the live rows of BOTH chains
    -- which is why both directions are needed and neither block alone reproduces the score.

    live_rows_* are bool masks over the rows of each block. Columns are NOT filtered: the target
    mask in the cache writer is "every token of the other chain", live or not.
    """
    w = tm_weights(n_pair_tokens, min_bin, max_bin, ab_ag.shape[-1],
                   dtype=torch.float32, device=ab_ag.device)
    s_ab = (ab_ag.float() * w).sum(-1).mean(-1)          # [..., R]
    s_ag = (ag_ab.float() * w).sum(-1).mean(-1)          # [..., C]
    neg = torch.finfo(torch.float32).min
    if live_rows_ab is not None:
        s_ab = s_ab.masked_fill(~live_rows_ab, neg)
    if live_rows_ag is not None:
        s_ag = s_ag.masked_fill(~live_rows_ag, neg)
    return torch.maximum(s_ab.max(-1).values, s_ag.max(-1).values)


# ----------------------------------------------------------------------------------------------
# Bin merging. A NAMED TABLE, not a formula.
# ----------------------------------------------------------------------------------------------
# Each scheme is a list of (start, stop) half-open groups covering 0..63 exactly once; merging ADDS
# probabilities inside a group, so total probability is preserved by construction and the unit test
# asserts it. A named table rather than a stride, because the one scheme that was actually asked
# for (optimal32) is not a stride: it spends resolution where the weight curve w(e) is steep and
# collapses the tail where w(e) is already flat.


def _groups_singles_then(spans):
    out = []
    for start, stop, step in spans:
        for a in range(start, stop, step):
            out.append((a, min(a + step, stop)))
    return out


BIN_SCHEMES = {
    # 64 bins, untouched.
    "none": _groups_singles_then([(0, 64, 1)]),
    # ASKED FOR: 0-19 singly, 20-35 in twos, 36-63 in sevens  ->  20 + 8 + 4 = 32.
    "optimal32": _groups_singles_then([(0, 20, 1), (20, 36, 2), (36, 64, 7)]),
    # The stride control for optimal32 -- same budget, resolution spread evenly.
    "uniform32": _groups_singles_then([(0, 64, 2)]),
    "uniform16": _groups_singles_then([(0, 64, 4)]),
    # MY CONSTRUCTION, NOT THE BRIEF'S. The brief named only optimal32. optimal16 follows the same
    # principle at half the budget -- fine where w(e) is steep, one bucket for the flat tail --
    # 0-9 singly, 10-19 in twos, 20-63 as a single tail bin  ->  10 + 5 + 1 = 16.
    "optimal16": _groups_singles_then([(0, 10, 1), (10, 20, 2), (20, 64, 44)]),
}
BINS_SHORTCUT = {64: "none", 32: "optimal32", 16: "optimal16"}


def merge_matrix(scheme, no_bins=64, dtype=torch.float32, device="cpu"):
    """[no_bins, n_groups] 0/1 matrix M with p_merged = p @ M. Each input bin in exactly one group."""
    groups = BIN_SCHEMES[scheme]
    # THE TABLE'S SPAN MUST MATCH no_bins. Checking coverage and emptiness is not enough: at
    # no_bins=32 optimal16's tail group (20, 64) just gets CLIPPED to (20, 32), every row still
    # sums to 1 and no group is empty, and the scheme passes while meaning something else
    # entirely. The tables are written for the 64-bin cache; say so instead of silently adapting.
    span = max(b for _a, b in groups)
    if span != no_bins:
        raise ValueError(f"bin scheme {scheme!r} spans {span} bins, not no_bins={no_bins}")
    m = torch.zeros(no_bins, len(groups), dtype=dtype, device=device)
    for g, (a, b) in enumerate(groups):
        m[a:b, g] = 1.0
    if not torch.all(m.sum(1) == 1.0):
        raise ValueError(f"bin scheme {scheme!r} does not cover 0..{no_bins-1} exactly once")
    # AND no empty output group. Rows alone were not enough: merge_matrix('optimal32', 32) passed
    # while returning 6 all-zero columns, i.e. 6 input features that are constant zero forever.
    empty = (m.sum(0) == 0).nonzero().reshape(-1).tolist()
    if empty:
        raise ValueError(f"bin scheme {scheme!r} has empty group(s) {empty} at no_bins={no_bins}; "
                         f"the table is written for 64 bins")
    return m


# ----------------------------------------------------------------------------------------------
# Pair features
# ----------------------------------------------------------------------------------------------
# BLOCKS, in a fixed order, so --inputs is a column selection and nothing silently reorders:
#   summaries : s(i,j), E[e], sd[e], direction flag          (4)
#   distance  : d(i,j), d_valid                              (2)
#   bins      : the merged distribution                      (n_groups)
#
# THE SUMMARIES ARE ALWAYS COMPUTED FROM THE FULL 64 BINS, even under --bins 32/16. That is what
# makes the --bins ablation answer the question it is for: "beyond s/mean/spread, does the SHAPE of
# the distribution matter, and at what resolution" -- if the summaries degraded with the bins the
# two effects would be confounded.
#
# THE DIRECTION FLAG IS MINE, not the brief's. Both directions of an ordered pair go through the
# same shared MLP, and PAE is asymmetric, so without a flag the MLP cannot tell i->j from j->i and
# the pooled vector is forced to be symmetric in a quantity that is not. --no-direction-flag turns
# it off so the choice can be measured rather than assumed.

SUMMARY_NAMES = ["s", "e_mean", "e_sd", "direction"]
DISTANCE_NAMES = ["dist", "dist_valid"]
# "s" ON ITS OWN, the pair TM score without E[e] and its spread. The summaries are three views of
# the same 64 numbers the bins block already carries in full, so with bins on they are redundant
# detail the head has to learn to ignore; s is kept because it is the ONE number ipTM is actually
# built from -- the row mean of s, maximised over rows, IS the frozen score.
S_ONLY_NAMES = ["s"]


def pair_summaries(p, w, centers, need_moments=True):
    """p [..., B] probabilities -> (s, mean, sd) each [...]. Computed at FULL bin resolution.

    need_moments=False RETURNS (s, None, None) and skips three of the four reductions. The
    default input layout is --inputs s,bins,distance, which uses s and never looks at the mean or
    the spread, and each reduction is a full pass over a block that reaches 276,816 x 64 x 15
    values -- so computing them unconditionally was most of this function's cost for nothing.
    """
    s = (p * w).sum(-1)
    if not need_moments:
        return s, None, None
    mu = (p * centers).sum(-1)
    var = (p * centers * centers).sum(-1) - mu * mu
    return s, mu, var.clamp_min(0.0).sqrt()


DIST_DIR = os.environ.get(
    "PAE_DIST_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "extra_training", "training", "fold", "pae_dist_probe50"))


def load_distances(pdb, seed, poses, rows_idx, cols_idx, iface, dist_dir=None):
    """[P, n_i, n_j] representative-atom distances for this group, from the sidecar cache.

    PRECOMPUTED, NOT DERIVED HERE. The coordinates for poses 0-4, 100-104 and 105-109 live in
    three places with three index conventions; run_logging/pae_distances.py resolves all three
    through the SAME pose_bank that pae_cache.py used, so the distance and the PAE are guaranteed
    to describe the same pose. Re-deriving the conventions here would be a second place to get
    them wrong.

    IT IS THE MODEL'S OWN DISTANCE: cdist over each token's distogram representative atom, CB for
    a standard residue and CA for glycine, which is exactly what the confidence head's pose
    pathway sees. Any other atom choice would feed the head a geometry it never looks at.

    ONE DIRECTION IS STORED because d(i, j) == d(j, i); the caller transposes for the ag_ab block.
    """
    f = os.path.join(dist_dir or DIST_DIR, f"{iface}__{int(seed)}.npz")
    if not os.path.exists(f):
        raise FileNotFoundError(
            f"--inputs distance needs the distance sidecar, and {f} is missing. Build it with "
            f"run_logging/pae_distances.py --cache-dir <pae cache> --out-dir <this dir>, or drop "
            f"'distance' from --inputs (or pass --no-distance).")
    z = np.load(f, allow_pickle=True)
    # THE INDEX ARRAYS MUST MATCH THE PAE FILE EXACTLY, or the distances would attach to the wrong
    # pairs -- silently, because the shapes would still agree.
    if not (np.array_equal(np.asarray(z["rows_idx"]), np.asarray(rows_idx))
            and np.array_equal(np.asarray(z["cols_idx"]), np.asarray(cols_idx))):
        raise ValueError(f"{f}: row/column token indices differ from the PAE file")
    # CANDIDATES ARE SELECTED BY IDENTITY, NOT BY POSITION. The caller's pose list may be a
    # SUBSET of the cached one -- --drop-frozen-gap and a missing label both remove candidates
    # before this point -- so requiring equality would reject a legitimately filtered group,
    # while indexing positionally would silently pair candidate k's distances with candidate k's
    # table after different things had been dropped from each.
    have = {int(p): i for i, p in enumerate(np.asarray(z["poses"]))}
    want = [int(p) for p in np.asarray(poses)]
    missing = [p for p in want if p not in have]
    if missing:
        raise ValueError(f"{f}: no distances cached for candidate(s) {missing}")
    sel = np.array([have[p] for p in want], dtype=np.int64)
    return torch.from_numpy(np.asarray(z["dist"], dtype=np.float32)[sel])


class FeatureSpec:
    """Which blocks are on, how bins are merged, and the resulting column layout."""

    def __init__(self, inputs=("summaries", "bins"), bin_scheme="none", near_only=0,
                 direction_flag=True, dist_scale=10.0, dist_valid_flag=False):
        inputs = tuple(dict.fromkeys(inputs))
        bad = [i for i in inputs if i not in ("summaries", "s", "bins", "distance")]
        if "summaries" in inputs and "s" in inputs:
            raise ValueError("--inputs: 'summaries' already contains s; pick one of them")
        if bad:
            raise ValueError(f"unknown --inputs block(s): {bad}")
        if not inputs:
            raise ValueError("--inputs selected nothing; the head would have no pair input at all")
        self.inputs = inputs
        self.bin_scheme = bin_scheme
        self.near_only = int(near_only)
        self.direction_flag = bool(direction_flag)
        # DIVIDED BY ~10 so a 40 A distance does not arrive as 40 next to probabilities in [0, 1];
        # with a single hidden layer and no input norm, one column two orders of magnitude larger
        # than the rest dominates the first layer's gradient.
        self.dist_scale = float(dist_scale)
        self.dist_valid_flag = bool(dist_valid_flag)
        if self.near_only and "bins" not in inputs:
            raise ValueError("--near-only only masks the bins block, but 'bins' is not in --inputs")
        self.n_groups = len(BIN_SCHEMES[bin_scheme]) if "bins" in inputs else 0
        names = []
        if "summaries" in inputs:
            names += [n for n in SUMMARY_NAMES if n != "direction" or self.direction_flag]
        if "s" in inputs:
            names += S_ONLY_NAMES
            if self.direction_flag:
                names += ["direction"]
        if "distance" in inputs:
            # THE VALID FLAG IS OFF BY DEFAULT because the distances now come from real
            # coordinates for every cached pose, so it is the constant 1 in every row -- a dead
            # column, and a dead column in a 10k-weight model is not free.
            names += DISTANCE_NAMES if self.dist_valid_flag else DISTANCE_NAMES[:1]
        if "bins" in inputs:
            names += [f"bin{g}" for g in range(self.n_groups)]
            if self.near_only:
                names += ["near_kept"]
        self.names = names

    @property
    def dim(self):
        return len(self.names)

    def describe(self):
        return (f"inputs={','.join(self.inputs)} bin_scheme={self.bin_scheme} "
                f"n_groups={self.n_groups} near_only={self.near_only} "
                f"direction_flag={self.direction_flag} dim={self.dim}")


def near_keep_mask(key, k):
    """[P, R, C] bool: the k NEAREST partners of each row, by `key` (lower = nearer)."""
    idx = key.topk(min(k, key.shape[-1]), dim=-1, largest=False).indices
    keep = torch.zeros_like(key, dtype=torch.bool)
    keep.scatter_(-1, idx, True)
    return keep


def build_pair_features(block, w, centers, merge, spec, direction, dist=None, keep=None):
    """Pair features for one direction. -> [P_pose, n_pairs, D].

    `block` is either the full [P, R, C, B] matrix or an ALREADY-GATHERED [P, k, B] subsample.
    The gathered form is what the dataset uses: building the full feature tensor and subsampling
    afterwards cost 3.8 GB of peak RSS on the largest cached interface to return 17 MB.

    `keep` is the near-only mask, in whichever shape `block` is.
    """
    if block.dim() == 4:
        n_pose, R, C, B = block.shape
        if spec.near_only and keep is None:
            key = dist if (dist is not None and "distance" in spec.inputs) \
                else (block * centers).sum(-1)
            keep = near_keep_mask(key, spec.near_only)
        block = block.reshape(n_pose, R * C, B)
        if keep is not None:
            keep = keep.reshape(n_pose, R * C)
        if dist is not None and dist.dim() == 3:
            dist = dist.reshape(n_pose, R * C)
    n_pose, n_pair, B = block.shape
    if spec.near_only and keep is None:
        raise ValueError("near_only needs a keep mask; it cannot be derived from gathered pairs "
                         "because the row structure is gone")
    cols = []
    s, mu, sd = pair_summaries(block, w, centers, need_moments="summaries" in spec.inputs)
    if "summaries" in spec.inputs:
        cols += [s, mu, sd]
        if spec.direction_flag:
            cols.append(torch.full_like(s, float(direction)))
    if "s" in spec.inputs:
        cols.append(s)
        if spec.direction_flag:
            cols.append(torch.full_like(s, float(direction)))
    if "distance" in spec.inputs:
        if dist is None:
            raise ValueError("distance block requested but no distances supplied")
        cols.append(dist / spec.dist_scale)
        if spec.dist_valid_flag:
            cols.append(torch.isfinite(dist).float())
    out = [torch.stack(cols, dim=-1)] if cols else []
    if "bins" in spec.inputs:
        # THE IDENTITY MERGE IS SKIPPED, not multiplied. bin_scheme "none" makes `merge` the 64x64
        # identity, so this matmul was 34 GFLOP of provable no-op on the largest group -- single
        # biggest cost in the feature build, and it computed exactly its own input. Any real
        # scheme still goes through the matmul.
        if merge.shape[0] == merge.shape[1] and torch.equal(merge, torch.eye(
                merge.shape[0], dtype=merge.dtype, device=merge.device)):
            merged = block
        else:
            merged = (block.reshape(-1, B) @ merge).reshape(n_pose, n_pair, -1)
        if spec.near_only:
            # NEAR-ONLY: keep the distribution for the K nearest partners of each row and zero it
            # elsewhere; the SUMMARIES for the dropped pairs survive, which is the point -- the
            # ablation asks whether the shape is needed everywhere or only up close. "Nearest" is
            # the true distance when distances are on, otherwise E[e], the cache's only proximity
            # signal. The kept/dropped flag rides along so an all-zero distribution is not read as
            # a confident one.
            merged = merged * keep.unsqueeze(-1)
            out.append(torch.cat([merged, keep.unsqueeze(-1).float()], dim=-1))
        else:
            out.append(merged)
    return torch.cat(out, dim=-1)


# ----------------------------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------------------------
# THE UNIT IS ONE (interface, seed) FILE, not one record. That is the unit the cache is written in,
# the unit the pairwise loss needs (its pairs are within-seed), and the unit the frozen score's
# selection is defined over. One file holds all 15 candidates of a seed.
#
# ONE PAIR SUBSET PER GROUP, SHARED BY ALL 15 CANDIDATES. A full record carries up to 2*R*C =
# 151,200 ordered pairs on this set; --max-pairs subsamples. Sampling independently per candidate
# would make a within-seed comparison partly a comparison of two different pair subsets, which is
# exactly the signal the rank loss is supposed to be reading.


def cache_files(cache_dir):
    """Every finished cache file, and NOT the writer's in-flight ones.

    pae_cache.py writes <iface>__<seed>.tmp.npz and then os.replace()s it into place, so while the
    job is running a plain *.npz glob picks up half-written zips. parse_cache_name then died on
    "500013.tmp", and --sanity-check (which never parses the name) np.load'ed a truncated file.
    """
    return sorted(f for f in glob.glob(os.path.join(cache_dir, "*.npz"))
                  if not f.endswith(".tmp.npz"))


def parse_cache_name(path):
    base = os.path.basename(path)[:-4]
    iface, seed = base.split("__")
    return iface, int(seed)


DOCKQ_STORES = (
    "extra_training/training/fold/dockq_components.csv",
    "extra_training/training/fold/poses_extra/dockq_extra.csv",
    "extra_training/training/fold/poses_extra2/dockq_extra.csv",
    "extra_training/training/fold/poses_extra3/dockq_extra.csv",
)


def _asym_pair(model_chains):
    """"B+D" -> (1, 3), the same model asym indices rank_loss.parse_iface and pae_cache.py use.

    write_job_cif letters model chains in asym_id order, so the letter IS the index. Anything that
    is not two distinct single letters returns None rather than a guess -- a structure with more
    than 26 chains would therefore lose every record, which the LABEL PAIR line names structure by
    structure rather than hiding in a total.
    """
    parts = [p.strip() for p in str(model_chains).split("+") if p.strip()]
    if len(parts) != 2 or any(len(p) != 1 for p in parts):
        return None
    a, b = (ord(p) - ord("A") for p in parts)
    return (min(a, b), max(a, b)) if a != b else None


def load_label_pairs(paths, root=None):
    """{(iface, seed, pose): {(asym pair, dockq rounded to 4dp)}} from the DockQ stores.

    WHY THE PAIR HAS TO TRAVEL WITH THE QUALITY LABEL. DockQ is scored by enumerating every model
    chain pair whose sequences match the interface's two REFERENCE chains and keeping the best --
    run_logging/dockq_poses_extra.py:205 builds the candidates, :239 takes the argmax. With two
    identical antigen copies in the model both copies pass cov_ident, so the winning pair is
    whichever copy that pose happened to place better, and the winner is recorded in the store's
    `model_chains` column and nowhere else. The features and the frozen score are NOT free to
    follow it: pae_cache.py builds them over the one pair parse_iface assigns to the interface
    name. On 1,220 of the probe's 22,950 records those two pairs differ, so the record pairs one
    model pair's PAE with another model pair's quality, and only 394 of them are visible as a
    frozen-score gap. The value is carried too because the label table's poses 0-4 come from an
    older whole-complex OST pass with no model_chains column at all: 79 records carry a quality
    no canonical-pair scoring row reproduces (9o4n_DF seed 500000 pose 0 is 0.005 in the label
    table against 0.895 when its own interface is scored alone).
    """
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = {}
    for rel in paths:
        p = rel if os.path.isabs(rel) else os.path.join(root, rel)
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            for r in csv.DictReader(fh):
                pair = _asym_pair(r.get("model_chains") or "")
                if pair is None:
                    continue
                try:
                    k = (r["iface"].strip(), int(r["seed"]), int(r["sample"]))
                    v = (pair, round(float(r["dockq"]), 4))
                except (KeyError, TypeError, ValueError):
                    continue
                out.setdefault(k, set()).add(v)
    return out


def label_pair_ok(label_pairs, iface, seed, pose, asym, dockq, tol=0.002):
    """True if some DockQ row measured THIS record's quality on THIS record's model pair."""
    rows = label_pairs.get((iface, int(seed), int(pose)))
    if not rows:
        return False
    want = (min(asym), max(asym))
    return any(pr == want and abs(dq - float(dockq)) <= tol for pr, dq in rows)


def label_pair_scan(files, labels, label_pairs, tol=0.002):
    """-> (usable files, the (iface, seed, pose) that pass, dropped per structure, empty files).

    RUN OVER THE FILES ONCE, NOT INSIDE THE LOADER, FOR TWO REASONS. load_group raises when a file
    has no labelled candidate left, which inside a DataLoader worker takes the whole run down; 51
    of the probe's 1,530 files lose every candidate to this check, so they have to be named and
    left out before the split. And the decision has to be made on the REAL quality values:
    --shuffle-within-seed permutes them, and a check that compared a permuted value against the
    store would throw the control arm away instead of the defect. Reading iface / seed / poses /
    asym out of all 1,530 zips costs 0.2 s.

    z["asym"] is the authority for what a file describes -- pae_cache.py writes it from the same
    parse_iface call it builds rows_idx, cols_idx and the frozen score from.
    """
    keep, empty, ok = [], [], set()
    dropped = collections.Counter()
    for f in files:
        z = np.load(f, allow_pickle=False)
        if "asym" not in z.files:
            raise SystemExit(f"STOP: {f} has no 'asym' array, so the model pair it describes is "
                             f"unknown and its quality labels cannot be checked against it. "
                             f"Rebuild the cache with pae_cache.py, or pass "
                             f"--no-require-label-pair and record that in the run log.")
        iface, seed = str(z["iface"]), int(z["seed"])
        asym = tuple(int(v) for v in np.asarray(z["asym"]).reshape(-1))
        n_ok = 0
        for pz in z["poses"].astype(np.int64):
            v = labels.get((iface, seed, int(pz)))
            if v is None:
                continue                                 # unlabelled: load_group drops it anyway
            if label_pair_ok(label_pairs, iface, seed, int(pz), asym, v[0], tol):
                ok.add((iface, seed, int(pz)))
                n_ok += 1
            else:
                dropped[iface.split("_")[0]] += 1
        (keep if n_ok else empty).append(f)
    return keep, ok, dropped, empty


class SeedGroupDataset(torch.utils.data.Dataset):
    def __init__(self, files, labels, spec, max_pairs=4096, sample_seed=0, pose_subset=None,
                 check_repro=False, drop_frozen_gap=0.01, keep_records=None):
        self.files = list(files)
        self.labels = labels            # dict (iface, seed, pose) -> (dockq, frozen iptm)
        self.spec = spec
        self.max_pairs = int(max_pairs)
        self.sample_seed = int(sample_seed)
        self.pose_subset = pose_subset
        self.check_repro = bool(check_repro)
        self.drop_frozen_gap = float(drop_frozen_gap)
        # (iface, seed, pose) whose quality label was measured on the pair the features describe;
        # None switches the check off. See label_pair_scan.
        self.keep_records = keep_records
        self.raw = False

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return load_group(self.files[i], self.labels, self.spec, self.max_pairs,
                          self.sample_seed + i, self.pose_subset, self.check_repro,
                          self.drop_frozen_gap, self.raw, self.keep_records)


def _expected_error_np(arr, centers_np, out_dtype=np.float32):
    """E[e] for a whole [P, R, C, B] fp16 block, one pose at a time.

    Pose by pose because the fp32 cast of the largest cached block is 531 MB in one go and only
    the [P, R, C] reduction is kept. Needed for --near-only, which has to rank a whole row.
    """
    out = np.empty(arr.shape[:3], dtype=out_dtype)
    for p in range(arr.shape[0]):
        out[p] = (arr[p].astype(np.float32) * centers_np).sum(-1)
    return out


def _frozen_from_npz(arr_ab, arr_ag, n_pair_tokens, live_ab, live_ag, min_bin, max_bin):
    """The frozen score from the fp16 blocks, one pose at a time (same memory argument)."""
    out = np.empty(arr_ab.shape[0], dtype=np.float32)
    for p in range(arr_ab.shape[0]):
        out[p] = float(frozen_iptm_from_bins(
            torch.from_numpy(arr_ab[p].astype(np.float32)).unsqueeze(0),
            torch.from_numpy(arr_ag[p].astype(np.float32)).unsqueeze(0),
            n_pair_tokens, live_ab, live_ag, min_bin, max_bin)[0])
    return torch.from_numpy(out)


def load_group(path, labels, spec, max_pairs, sample_seed, pose_subset=None, check_repro=False,
               drop_frozen_gap=0.01, raw=False, keep_records=None):
    """One (interface, seed) cache file -> the features and labels of its candidates.

    PAIRS ARE SUBSAMPLED BEFORE THE FEATURES ARE BUILT, and the gather happens on the stored fp16
    array. Building the full [P, 2*n_i*n_j, D] tensor and slicing it afterwards peaked at 3.8 GB
    of RSS on the largest cached interface (219 x 632 tokens) to hand back 17 MB -- and the loader
    runs in several workers at once.

    ONE PAIR SUBSET PER FILE, SHARED BY ALL ITS CANDIDATES. Sampling per candidate would make a
    within-seed comparison partly a comparison of two different pair subsets, which is exactly the
    signal the rank loss is there to read.
    """
    z = np.load(path, allow_pickle=False)
    iface, pdb, seed = str(z["iface"]), str(z["pdb"]), int(z["seed"])
    poses = z["poses"].astype(np.int64)
    rows_idx, cols_idx, live_idx = z["rows_idx"], z["cols_idx"], z["live_idx"]
    n_i, n_j = len(rows_idx), len(cols_idx)
    n_pair_tokens = n_i + n_j
    min_bin, max_bin, no_bins = [float(v) for v in z["bins"]]
    no_bins = int(no_bins)

    # THE FROZEN SCORE IS THE CACHE'S, NOT THE CSV'S, and the two legitimately differ on poses
    # 0-4. Both describe the SAME coordinates -- checked directly, 120 poses across the six
    # structures where they disagree most, cached coords byte-identical to the original cifs at
    # 0.000000. What differs is which trunk computed the score: the CSV's came from the original
    # inference run, the cache's from the trunk npz that also produced this PAE. Poses 100-109
    # agree only because both of their numbers came through the cached trunk.
    #
    # So a disagreement is NOT a corrupt record and must not drop one -- an earlier version of
    # this loader treated it as stale coordinates and discarded 400 of 22,950 perfectly good
    # records, including most of 6fy3. The head must baseline against the cache's ipTM, since
    # that is the score produced by the very PAE it is reading; the CSV's would be a number from
    # a different trunk. The gap is recorded so it stays visible.
    keep_pose = np.ones(len(poses), dtype=bool)
    dockq = np.full(len(poses), np.nan, dtype=np.float32)
    agree = np.full(len(poses), np.nan, dtype=np.float32)
    cached_iptm = np.asarray(z["iptm"], dtype=np.float64)
    frozen_gap = np.zeros(len(poses), dtype=np.float64)
    for k, pz in enumerate(poses):
        v = labels.get((iface, seed, int(pz)))
        if v is None:
            keep_pose[k] = False
            continue
        dq, csv_iptm, ag = v
        if np.isfinite(csv_iptm):
            frozen_gap[k] = abs(csv_iptm - cached_iptm[k])
        dockq[k] = dq
        agree[k] = ag
    if pose_subset is not None:
        keep_pose &= np.isin(poses, pose_subset)
    # DROP THE AMBIGUOUS-MERGE RECORDS. Where the csv's score disagrees with the score
    # recomputed from the cached table, the csv row was matched to the wrong group pair: 309 of
    # the 397 such records carry the score of a DIFFERENT group pair of the same blueprint. The
    # training base is the recomputed score, so the base itself is fine -- but the quality label
    # for those records comes from the same ambiguous merge, and it is swapped at 6.5% against a
    # 1.3% background rate in the same examples. 397 of 22,950 records is 1.7%, which is cheap
    # insurance against a corrupted target. --drop-frozen-gap 0 keeps them.
    if drop_frozen_gap > 0:
        keep_pose &= ~(frozen_gap > drop_frozen_gap)
    # THE QUALITY LABEL MUST HAVE BEEN MEASURED ON THE PAIR THIS FILE DESCRIBES. z["asym"] is the
    # model pair pae_cache.py built every number in this file over; the DockQ store's
    # `model_chains` is the pair OST's best-over-symmetry pick actually scored. Where they differ
    # the record would train one pair's PAE against another pair's quality -- see
    # load_label_pairs. 1,299 of the probe's 22,950 records fail, 905 of them with a frozen gap
    # under --drop-frozen-gap, i.e. invisible to every other filter here. The membership test is
    # built by label_pair_scan, which reads z["asym"] from this same file; keep_records=None
    # keeps the old behaviour.
    if keep_records is not None:
        keep_pose &= np.array([(iface, seed, int(pz)) in keep_records for pz in poses],
                              dtype=bool)
    if not keep_pose.any():
        raise RuntimeError(f"{path}: no candidate survives the joins -- unlabelled, outside "
                           f"--drop-frozen-gap, or quality measured on another model pair. "
                           f"label_pair_scan is there to leave such a file out of the run.")

    arr_ab = z["ab_ag"][keep_pose]                       # fp16 [P, n_i, n_j, B]
    arr_ag = z["ag_ab"][keep_pose]                       # fp16 [P, n_j, n_i, B]
    poses, dockq, agree = poses[keep_pose], dockq[keep_pose], agree[keep_pose]
    n_pose = arr_ab.shape[0]

    # LIVE ROWS. row_mean/row_keep/argmax_row are in LIVE-ROW order while ab_ag is in token order;
    # live_idx is the only thing in the file that maps between them. On this probe live happens to
    # be every token, but a reader cannot know that from the file, so the mask is built either way.
    live = np.zeros(int(z["n_token"]), dtype=bool)
    live[live_idx] = True
    live_ab = torch.from_numpy(live[rows_idx].copy())
    live_ag = torch.from_numpy(live[cols_idx].copy())

    frozen_stored = torch.from_numpy(z["iptm"][keep_pose].astype(np.float32))
    frozen_repro = None
    if check_repro:
        frozen_repro = _frozen_from_npz(arr_ab, arr_ag, n_pair_tokens, live_ab, live_ag,
                                        min_bin, max_bin)
        d = float((frozen_repro - frozen_stored).abs().max())
        if d > 1e-3:
            raise RuntimeError(f"{path}: the score reproduced from the stored bins differs from "
                               f"the stored ipTM by {d:.2e}. fp16 storage alone costs ~2e-5, so "
                               f"this means the arithmetic or the masks are wrong.")

    w = tm_weights(n_pair_tokens, min_bin, max_bin, no_bins)
    centers = bin_centers(min_bin, max_bin, no_bins)
    centers_np = centers.numpy()
    merge = merge_matrix(spec.bin_scheme, no_bins) if "bins" in spec.inputs else None

    dist_full = (load_distances(pdb, seed, poses, rows_idx, cols_idx, iface)
                 if "distance" in spec.inputs else None)

    n_ab, n_ag = n_i * n_j, n_j * n_i
    total = n_ab + n_ag
    if 0 < max_pairs < total:
        g = torch.Generator().manual_seed(int(sample_seed))
        sel = torch.randperm(total, generator=g)[:max_pairs].sort().values.numpy()
        sel_ab, sel_ag = sel[sel < n_ab], sel[sel >= n_ab] - n_ab
    else:
        sel_ab = sel_ag = None

    if raw:
        # RAW MODE: hand back fp16 bins and nothing else built. The feature assembly -- the fp32
        # cast, the s reduction and the 66-column concat -- is 5.6 of the 8.3 seconds this
        # function costs on the largest group, and it runs on a CPU worker while the card sits at
        # 0% utilisation. Returning fp16 moves that work to the GPU and shrinks the payload ~8x
        # (fp16 instead of fp32, and no padding once collate_raw flattens the pair axis).
        raw_bins, raw_dist, raw_dir = [], [], []
        for arr, direction, sel_d, shape in ((arr_ab, 0, sel_ab, (n_i, n_j)),
                                             (arr_ag, 1, sel_ag, (n_j, n_i))):
            R, C = shape
            d_dir = None
            if dist_full is not None:
                d_dir = (dist_full if direction == 0 else dist_full.transpose(1, 2)).reshape(
                    n_pose, R * C)
            flat = arr.reshape(n_pose, R * C, no_bins)
            if sel_d is not None:
                flat = flat[:, sel_d]
                if d_dir is not None:
                    d_dir = d_dir[:, torch.from_numpy(sel_d)]
            raw_bins.append(torch.from_numpy(np.ascontiguousarray(flat)))     # stays fp16
            raw_dir.append(torch.full((flat.shape[1],), float(direction), dtype=torch.float16))
            if d_dir is not None:
                raw_dist.append(d_dir.half())
        size = torch.tensor([float(n_i), float(n_j)]).expand(n_pose, 2).contiguous()
        return dict(bins=torch.cat(raw_bins, dim=1),
                    dist=torch.cat(raw_dist, dim=1) if raw_dist else None,
                    direction=torch.cat(raw_dir),
                    frozen=frozen_stored, frozen_repro=frozen_repro,
                    dockq=torch.from_numpy(dockq), agree=torch.from_numpy(agree), size=size,
                    pdb=pdb, iface=iface, seed=seed, poses=torch.from_numpy(poses),
                    n_pairs_total=total, n_pair_tokens=n_pair_tokens)

    parts = []
    for arr, direction, sel_d, shape in ((arr_ab, 0, sel_ab, (n_i, n_j)),
                                         (arr_ag, 1, sel_ag, (n_j, n_i))):
        R, C = shape
        # THE SECOND DIRECTION'S DISTANCES ARE THE TRANSPOSE, not a second array: distance is
        # symmetric, so ag_ab's d(j, i) is ab_ag's d(i, j) read the other way round.
        d_dir = None
        if dist_full is not None:
            d_dir = (dist_full if direction == 0 else dist_full.transpose(1, 2)).reshape(
                n_pose, R * C)
        keep = None
        if spec.near_only:
            # The row ranking needs the WHOLE row, so it is computed on the full block (pose by
            # pose, fp32 never materialised for more than one pose) and only then subsampled.
            keep = near_keep_mask(torch.from_numpy(_expected_error_np(arr, centers_np)),
                                  spec.near_only).reshape(n_pose, R * C)
        flat = arr.reshape(n_pose, R * C, no_bins)
        if sel_d is not None:
            sub = torch.from_numpy(flat[:, sel_d].astype(np.float32))
            if keep is not None:
                keep = keep[:, torch.from_numpy(sel_d)]
            if d_dir is not None:
                d_dir = d_dir[:, torch.from_numpy(sel_d)]
        else:
            sub = torch.from_numpy(flat.astype(np.float32))
        parts.append(build_pair_features(sub, w, centers, merge, spec, direction, keep=keep,
                                         dist=d_dir))
    feats = torch.cat(parts, dim=1)

    size = torch.tensor([float(n_i), float(n_j)]).expand(n_pose, 2).contiguous()
    return dict(feats=feats, frozen=frozen_stored, frozen_repro=frozen_repro,
                dockq=torch.from_numpy(dockq), agree=torch.from_numpy(agree), size=size,
                pdb=pdb, iface=iface, seed=seed, poses=torch.from_numpy(poses),
                n_pairs_total=total, n_pair_tokens=n_pair_tokens)


def collate_groups(batch):
    """Pad the pair axis across groups and carry a mask; records stay tagged with their group."""
    pmax = max(b["feats"].shape[1] for b in batch)
    d = batch[0]["feats"].shape[2]
    feats, mask, gid = [], [], []
    for g, b in enumerate(batch):
        f = b["feats"]
        p = f.shape[1]
        if p < pmax:
            f = torch.cat([f, torch.zeros(f.shape[0], pmax - p, d)], dim=1)
        feats.append(f)
        m = torch.zeros(b["feats"].shape[0], pmax, dtype=torch.bool)
        m[:, :p] = True
        mask.append(m)
        gid.append(torch.full((b["feats"].shape[0],), g, dtype=torch.long))
    return dict(feats=torch.cat(feats), pair_mask=torch.cat(mask), group=torch.cat(gid),
                frozen=torch.cat([b["frozen"] for b in batch]),
                dockq=torch.cat([b["dockq"] for b in batch]),
                agree=torch.cat([b["agree"] for b in batch]),
                size=torch.cat([b["size"] for b in batch]),
                meta=[(b["pdb"], b["iface"], b["seed"]) for b in batch],
                poses=torch.cat([b["poses"] for b in batch]))


def collate_raw(batch):
    """RAGGED collate: one flat pair axis, no padding, fp16 payload.

    WHY NOT PADDING. The padded collate pads every group in a batch to the largest pair count, and
    pair counts here run from 8k to 277k -- so one large group inflates the whole batch. Measured:
    the running job sits at 53 GB at batch 6, where the pairs themselves are under 1 GB. A flat
    pair axis with a record index per pair costs exactly what the data costs.

    `rec_idx` maps every pair to its record, which is what the segment softmax pools over. It is
    the layout the original design sketch had, and it is what makes concurrent folds possible at
    all -- a padded batch of 8 cannot share a card with anything.

    `w_rows` is per GROUP, not per pair: the pair weight depends only on the group's token count,
    and a batch holds at most --batch-groups distinct counts. Materialising it per pair would cost
    more than the bins.
    """
    bins, dist, direction, rec_idx = [], [], [], []
    frozen, dockq, agree, size, group, meta, poses = [], [], [], [], [], [], []
    w_rows, w_idx = [], []
    n_rec = 0
    for g, b in enumerate(batch):
        n_pose, n_pair = b["bins"].shape[0], b["bins"].shape[1]
        bins.append(b["bins"].reshape(n_pose * n_pair, -1))
        rec_idx.append(torch.arange(n_rec, n_rec + n_pose).repeat_interleave(n_pair))
        if b["dist"] is not None:
            dist.append(b["dist"].reshape(n_pose * n_pair))
        direction.append(b["direction"].repeat(n_pose))
        frozen.append(b["frozen"]); dockq.append(b["dockq"]); agree.append(b["agree"])
        size.append(b["size"]); poses.append(b["poses"])
        group.append(torch.full((n_pose,), g, dtype=torch.long))
        w_rows.append(tm_weights(b["n_pair_tokens"]))
        w_idx.append(torch.full((n_pose,), g, dtype=torch.long))
        meta.append((b["pdb"], b["iface"], b["seed"]))
        n_rec += n_pose
    return dict(bins=torch.cat(bins), rec_idx=torch.cat(rec_idx),
                dist=torch.cat(dist) if dist else None,
                direction=torch.cat(direction),
                w_rows=torch.stack(w_rows), w_idx=torch.cat(w_idx),
                frozen=torch.cat(frozen), dockq=torch.cat(dockq), agree=torch.cat(agree),
                size=torch.cat(size), group=torch.cat(group), meta=meta,
                poses=torch.cat(poses), n_records=n_rec)


def build_features_on_device(bins, dist, direction, rec_idx, w_rows, w_idx, spec, centers):
    """Assemble the 66 columns ON THE DEVICE the bins already sit on.

    EXACTLY the columns build_pair_features produces, in the same order -- there is a test that
    asserts the two paths agree. The only differences are where it runs and that the input arrives
    fp16, so the fp32 cast happens here rather than on a loader worker.
    """
    p = bins.float()
    cols = []
    w_per_pair = w_rows.to(p.device)[w_idx.to(p.device)[rec_idx]]
    sv = (p * w_per_pair).sum(-1)
    if "summaries" in spec.inputs:
        c = centers.to(p.device)
        mu = (p * c).sum(-1)
        sd = ((p * c * c).sum(-1) - mu * mu).clamp_min(0.0).sqrt()
        cols += [sv, mu, sd]
        if spec.direction_flag:
            cols.append(direction.float())
    if "s" in spec.inputs:
        cols.append(sv)
        if spec.direction_flag:
            cols.append(direction.float())
    if "distance" in spec.inputs:
        if dist is None:
            raise ValueError("distance block requested but no distances supplied")
        cols.append(dist.float() / spec.dist_scale)
        if spec.dist_valid_flag:
            cols.append(torch.isfinite(dist.float()).float())
    out = [torch.stack(cols, dim=-1)] if cols else []
    if "bins" in spec.inputs:
        if spec.n_groups == bins.shape[-1]:
            out.append(p)                       # identity merge, see build_pair_features
        else:
            out.append(p @ merge_matrix(spec.bin_scheme, bins.shape[-1], device=p.device))
    return torch.cat(out, dim=-1)


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------


class CorrectionHead(nn.Module):
    """frozen + alpha * final(pool(shared_mlp(pairs)), sizes, frozen). Zero at initialisation."""

    def __init__(self, in_dim, hidden=64, vec_dim=32, layers=2, final_hidden=0, alpha=1.0,
                 size_feature="log"):
        super().__init__()
        if size_feature not in ("log", "raw"):
            raise ValueError("size_feature must be 'log' or 'raw'")
        self.alpha = float(alpha)
        # THE BASE IS CALIBRATED, NOT RAW. The frozen score is not on the quality scale at all
        # (root mean squared residual 0.307), so with a raw base the head can lower BOTH losses by
        # learning nothing but a rescale -- and a rescale with slope < 1 shrinks the score, which
        # lowers L_within too, because the frozen score's within-group variation is mostly
        # unrelated to quality. Measured on this cache: a plain scale+offset fitted on train cuts
        # L_abs 0.0951 -> 0.0654 (31%) while moving L_within only 0.01941 -> 0.01898 (2.2%). So a
        # rescale looks like a large win on the total and is worth almost nothing for ranking.
        # Folding the rescale into the BASE means the network starts past it, and every gain it
        # then shows is a gain over the rescale rather than a repeat of it.
        # Buffers, not constants: they belong to the checkpoint, or a reloaded model would score
        # on a different scale than it was trained on.
        self.register_buffer("base_scale", torch.tensor(1.0))
        self.register_buffer("base_offset", torch.tensor(0.0))
        self.size_feature = size_feature
        self.vec_dim = int(vec_dim)
        if layers < 1:
            raise ValueError("--layers must be >= 1; there is no 'shared MLP off' ablation")
        mlp, d = [], in_dim
        for _ in range(layers):
            mlp += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        self.trunk = nn.Sequential(*mlp)
        self.to_vec = nn.Linear(hidden, vec_dim)
        self.to_imp = nn.Linear(hidden, 1)
        fin_in = vec_dim + 2 + 1                       # pooled vector, two sizes, frozen score
        if final_hidden > 0:
            self.final = nn.Sequential(nn.Linear(fin_in, final_hidden), nn.SiLU(),
                                       nn.Linear(final_hidden, 1))
            last = self.final[-1]
        else:
            self.final = nn.Linear(fin_in, 1)
            last = self.final
        # ZERO-INIT THE FINAL LAYER ONLY. Weight AND bias, so the correction is exactly 0.0 at step
        # 0 and an untrained head reproduces the frozen model bit for bit -- not approximately, and
        # not "small". The trunk keeps its ordinary init, so gradients still flow on the first step
        # (the final layer's own weight gradient is the pooled vector, which is nonzero).
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def pool(self, feats, pair_mask=None, chunk=None):
        """Softmax-importance-weighted average over pairs -> [N, vec_dim].

        PERMUTATION INVARIANT over the pair axis by construction: softmax and the weighted sum are
        both symmetric, and nothing else reads the pair order.
        """
        if chunk is None or torch.is_grad_enabled():
            h = self.trunk(feats)
            vec, imp = self.to_vec(h), self.to_imp(h).squeeze(-1)
            if pair_mask is not None:
                imp = imp.masked_fill(~pair_mask, torch.finfo(imp.dtype).min)
            return (torch.softmax(imp, dim=-1).unsqueeze(-1) * vec).sum(1)
        # STREAMING SOFTMAX for eval on every pair without materialising them all. Online
        # renormalisation (running max) rather than a two-pass trunk, so the trunk runs once.
        n, _, _ = feats.shape
        m = torch.full((n,), -float("inf"), device=feats.device)
        acc_s = torch.zeros(n, device=feats.device)
        acc_v = None
        for lo in range(0, feats.shape[1], chunk):
            hi = min(lo + chunk, feats.shape[1])
            h = self.trunk(feats[:, lo:hi])
            vec, imp = self.to_vec(h), self.to_imp(h).squeeze(-1)
            if pair_mask is not None:
                imp = imp.masked_fill(~pair_mask[:, lo:hi], torch.finfo(imp.dtype).min)
            cm = torch.maximum(m, imp.max(dim=1).values)
            scale = torch.exp(m - cm)
            scale = torch.nan_to_num(scale, nan=0.0)
            e = torch.exp(imp - cm.unsqueeze(1))
            acc_s = acc_s * scale + e.sum(1)
            upd = (e.unsqueeze(-1) * vec).sum(1)
            acc_v = upd if acc_v is None else acc_v * scale.unsqueeze(-1) + upd
            m = cm
        return acc_v / acc_s.clamp_min(torch.finfo(acc_s.dtype).tiny).unsqueeze(-1)

    def pool_ragged(self, feats, rec_idx, n_rec, chunk=None):
        """Segment softmax over a FLAT pair axis -> [n_rec, vec_dim]. No padding anywhere.

        Mathematically identical to pool() on the padded layout: per-record max subtracted,
        exponentiated, normalised by the per-record sum, then a weighted index_add. Asserted
        against the padded path in a test, because a wrong segment index gives the right SHAPE
        and silently mixes records.

        THE MAX IS SUBTRACTED PER RECORD, not globally. A global max still normalises correctly in
        exact arithmetic but underflows any record whose importances sit far below the batch
        maximum, which is precisely what happens when a 277k-pair record shares a batch with an
        8k-pair one.

        A record with no pairs would divide by zero; the sum is clamped to tiny for that reason,
        and its pooled vector is then exactly zero rather than a nan that poisons the whole batch.
        """
        if chunk is None or torch.is_grad_enabled():
            h = self.trunk(feats)
            vec, imp = self.to_vec(h), self.to_imp(h).squeeze(-1)
            return self._segment_pool(vec, imp, rec_idx, n_rec)
        outs, parts = [], []
        for lo in range(0, feats.shape[0], chunk):
            hi = min(lo + chunk, feats.shape[0])
            h = self.trunk(feats[lo:hi])
            outs.append(self.to_vec(h))
            parts.append(self.to_imp(h).squeeze(-1))
        return self._segment_pool(torch.cat(outs), torch.cat(parts), rec_idx, n_rec)

    @staticmethod
    def _segment_pool(vec, imp, rec_idx, n_rec):
        amax = torch.full((n_rec,), -float("inf"), device=imp.device, dtype=imp.dtype)
        amax = amax.scatter_reduce(0, rec_idx, imp, reduce="amax", include_self=False)
        e = torch.exp(imp - amax[rec_idx])
        den = torch.zeros(n_rec, device=imp.device, dtype=imp.dtype).index_add(0, rec_idx, e)
        wgt = e / den.clamp_min(torch.finfo(imp.dtype).tiny)[rec_idx]
        pooled = torch.zeros(n_rec, vec.shape[-1], device=vec.device, dtype=vec.dtype)
        return pooled.index_add(0, rec_idx, vec * wgt.unsqueeze(-1))

    def forward_ragged(self, feats, rec_idx, n_rec, frozen, size, chunk=None):
        base = self.base(frozen)
        v = self.pool_ragged(feats, rec_idx, n_rec, chunk)
        sz = torch.log1p(size) if self.size_feature == "log" else size
        corr = self.alpha * self.final(
            torch.cat([v, sz, base.unsqueeze(-1)], dim=-1)).squeeze(-1)
        return base + corr

    def correction(self, feats, frozen, size, pair_mask=None, chunk=None):
        v = self.pool(feats, pair_mask, chunk)
        sz = torch.log1p(size) if self.size_feature == "log" else size
        return self.alpha * self.final(torch.cat([v, sz, frozen.unsqueeze(-1)], dim=-1)).squeeze(-1)

    @staticmethod
    def _ess_from_logits(imp, rec_idx=None, n_rec=None, mask=None):
        """1 / sum(p^2) per record, where p is the softmax over that record's pairs.

        WHAT IT ANSWERS. The pooling is an importance-weighted average, and this is how many pairs
        it effectively averages over. 1.0 means one pair decides the record -- the same failure the
        frozen score has, where a maximum over rows lets one element set the score. A value near
        the pair count means the head has degenerated to a plain mean. It also sets how far a pair
        subsample could ever be trusted, since the sampling bias of a ratio estimator scales with
        1 / (m * ESS / N).

        Computed from the same logits the pooling uses, under no_grad, and returned rather than
        stored: nothing here feeds the loss.
        """
        with torch.no_grad():
            if rec_idx is not None:
                amax = torch.full((n_rec,), -float("inf"), device=imp.device, dtype=imp.dtype)
                amax = amax.scatter_reduce(0, rec_idx, imp, reduce="amax", include_self=False)
                e = torch.exp(imp - amax[rec_idx])
                den = torch.zeros(n_rec, device=imp.device, dtype=imp.dtype).index_add(
                    0, rec_idx, e)
                pr = e / den.clamp_min(torch.finfo(imp.dtype).tiny)[rec_idx]
                s2 = torch.zeros(n_rec, device=imp.device, dtype=imp.dtype).index_add(
                    0, rec_idx, pr * pr)
            else:
                if mask is not None:
                    imp = imp.masked_fill(~mask, torch.finfo(imp.dtype).min)
                pr = torch.softmax(imp, dim=-1)
                s2 = (pr * pr).sum(-1)
            return 1.0 / s2.clamp_min(torch.finfo(imp.dtype).tiny)

    def ess(self, feats, rec_idx=None, n_rec=None, pair_mask=None, chunk=None):
        """Per-record effective pair count. READ-ONLY: runs the trunk under no_grad."""
        with torch.no_grad():
            if rec_idx is not None:
                if chunk is None:
                    imp = self.to_imp(self.trunk(feats)).squeeze(-1)
                else:
                    imp = torch.cat([self.to_imp(self.trunk(feats[lo:lo + chunk])).squeeze(-1)
                                     for lo in range(0, feats.shape[0], chunk)])
                return self._ess_from_logits(imp, rec_idx, n_rec)
            if chunk is None:
                imp = self.to_imp(self.trunk(feats)).squeeze(-1)
            else:
                imp = torch.cat([self.to_imp(self.trunk(feats[:, lo:lo + chunk])).squeeze(-1)
                                 for lo in range(0, feats.shape[1], chunk)], dim=-1)
            return self._ess_from_logits(imp, mask=pair_mask)

    def base_weight(self):
        """The final layer's weight on the calibrated base column -- READ-ONLY, no grad.

        WHY IT MATTERS. The base enters `final` as the last input column, so this single number
        says how much the head is reading its own starting point. Near 0 means the correction
        ignores the base. Near -1 times the base's own scale means the head is CANCELLING the
        base's within-group variation, which is exactly the right move when the labels carry no
        within-group signal -- so it is the number that tells a flattening head apart from a noisy
        one in the shuffled-label control.

        With --final-hidden the last layer no longer sees the base directly; None is returned
        rather than a number that would mean something else.
        """
        with torch.no_grad():
            last = self.final[-1] if isinstance(self.final, nn.Sequential) else self.final
            if last.in_features != self.vec_dim + 3:
                return None
            return float(last.weight[0, -1])

    def base(self, frozen):
        """The calibrated frozen score: the additive base AND the frozen column the head sees.

        BOTH, deliberately. If the head were shown the raw score while the base was calibrated,
        it would have to undo the calibration internally before it could use the column.
        """
        return frozen * self.base_scale + self.base_offset

    def fit_base(self, frozen, dockq):
        """Least-squares scale and offset of frozen -> quality. TRAINING RECORDS ONLY.

        Fitting on anything the model is evaluated on would hand the held-out set's level to the
        model for free, and the level is 78% of the total squared error -- by far the largest
        number in the report.
        """
        f = np.asarray(frozen, dtype=np.float64)
        d = np.asarray(dockq, dtype=np.float64)
        ok = np.isfinite(f) & np.isfinite(d)
        if ok.sum() < 2 or np.ptp(f[ok]) == 0:
            raise SystemExit("STOP: cannot fit the base calibration; frozen scores are constant")
        a, b = np.polyfit(f[ok], d[ok], 1)
        with torch.no_grad():
            self.base_scale.fill_(float(a))
            self.base_offset.fill_(float(b))
        return float(a), float(b)

    def forward(self, feats, frozen, size, pair_mask=None, chunk=None):
        base = self.base(frozen)
        return base + self.correction(feats, base, size, pair_mask, chunk)


# ----------------------------------------------------------------------------------------------
# Losses
# ----------------------------------------------------------------------------------------------


def abs_loss(score, dockq, form="huber", beta=0.1):
    """L_abs: how far the final score is from true DockQ.

    HUBER BY DEFAULT, not MSE. DockQ on this set is heavily massed near 0 with a thin high tail, so
    squared error lets the handful of high-DockQ records set the gradient for everything. Huber
    keeps those records in the loss (unlike a threshold) while bounding their pull.

    A TENSION THE BRIEF LEAVES OPEN, recorded here rather than resolved quietly: the frozen score
    is NOT DockQ-calibrated, so driving score -> DockQ in absolute terms asks the correction for a
    large, mostly target-level shift, which is the across-target calibration the head is supposed
    to leave alone. --abs-form none runs the rank term by itself as the control for that, and the
    reported metrics (Spearman, selected DockQ) are rank-based either way.
    """
    if form == "none":
        # score.sum() * 0, NOT new_zeros: a detached zero has no grad_fn, and when the rank term
        # is ALSO empty (a seed whose 15 candidates have identical DockQ -- 9 of the 1,083 cached
        # groups) loss.backward() then raises "element 0 of tensors does not require grad".
        return score.sum() * 0.0
    if form == "mse":
        return F.mse_loss(score, dockq)
    if form == "huber":
        # F.huber_loss, NOT F.smooth_l1_loss. smooth_l1 divides the quadratic branch by beta, so
        # at beta 0.1 it is 10x the Huber of the same delta and its small-residual gradient is 5x
        # MSE's -- which would silently rescale --lambda-rank by 10 and contradict the paragraph
        # above. huber_loss(delta) matches MSE's shape near 0 and caps the gradient at delta.
        return F.huber_loss(score, dockq, delta=beta)
    raise ValueError(f"unknown abs form {form!r}")


def within_loss(score, dockq, group):
    """L_within: squared residual after removing each group's mean residual.

    WHAT IT TARGETS. resid = score - dockq, one per record; subtracting the group's mean residual
    removes any error the whole group shares, so what is left is only how WRONG THE DIFFERENCES
    INSIDE a group are. That is the quantity this project cares about -- 78.8% of the frozen
    score's variance sits between targets and 1.4% within a seed, and it is the 1.4% that
    selection reads.

    WHY THIS RATHER THAN THE RANKING TERM. Ranking rewards only the order and carries two
    constants nobody has fixed -- the gap threshold and the temperature. This rewards getting the
    differences right, has no constants, and is blind to a group's overall level by construction.

    L_abs STAYS. L_within cannot see a group's level at all: adding any constant to every
    prediction in a group leaves it unchanged. Alone it would let scores drift until they are no
    longer comparable between groups, which is exactly the across-target calibration the head is
    meant to preserve.

    THE GROUP MUST BE (blueprint, group pair). Records from different blueprints, or from
    different scored pairs of one blueprint, must never be centred together -- their residuals
    have no shared component to remove. collate_groups assigns one group id per cache FILE and a
    file is exactly one (interface, seed), so that holds by construction here.
    """
    resid = score - dockq
    _, g = torch.unique(group, return_inverse=True)
    G = int(g.max()) + 1 if g.numel() else 0
    if G == 0:
        return score.sum() * 0.0, 0
    ones = torch.ones_like(resid)
    cnt = torch.zeros(G, device=resid.device, dtype=resid.dtype).index_add(0, g, ones)
    mean = torch.zeros(G, device=resid.device, dtype=resid.dtype).index_add(0, g, resid) / cnt
    return ((resid - mean[g]) ** 2).mean(), G


def rank_loss(score, dockq, group, form="logistic", tau=0.05, margin=0.05, min_gap=0.0):
    """L_rank over PAIRS OF CANDIDATES FROM THE SAME SEED, weighted by the DockQ gap.

    WEIGHT BY THE GAP, DO NOT THRESHOLD IT. A hard 0.1 gap filter would throw away 83.6% of
    within-seed pairs and 43% of seeds entirely -- the median within-seed |dDockQ| is 0.020 -- and
    those are not noise, they are the regime selection actually operates in: picking the 0.32 over
    the 0.30 is most of what a per-seed top-1 does. Weighting by |dDockQ| keeps every pair, lets
    the near-ties contribute in proportion to how much getting them right is worth, and degrades
    smoothly instead of deleting whole seeds from the objective.

    SIAMESE: both candidates have already been through the same weights; this function only sees
    their scores, so the two branches meet nowhere but here.
    """
    i, j = torch.triu_indices(len(score), len(score), offset=1, device=score.device)
    same = group[i] == group[j]
    gap = dockq[i] - dockq[j]
    ok = same & torch.isfinite(gap) & (gap.abs() > min_gap)
    if not bool(ok.any()):
        return score.sum() * 0.0, 0        # stays attached to the graph; see abs_loss
    i, j, gap = i[ok], j[ok], gap[ok]
    sign = torch.sign(gap)                      # +1 when i is the better candidate
    diff = (score[i] - score[j]) * sign         # > 0 means the better one is ranked higher
    weight = gap.abs()
    if form == "logistic":
        per = F.softplus(-diff / tau)
    elif form == "margin":
        per = F.relu(margin - diff)
    else:
        raise ValueError(f"unknown rank form {form!r}")
    return (weight * per).sum() / weight.sum(), int(len(diff))


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------


def _spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(spearmanr(a[ok], b[ok]).statistic)


def _partial_within(score, dockq, agree, by_idx):
    """Within-group correlation of score with quality AFTER removing agreement from both.

    WHY A PARTIAL CORRELATION AND NOT A REGRESSION ON THE CORRECTION. The correction contains the
    rescale, so it correlates with agreement whatever the head has learned -- regressing it on
    agreement answers nothing. The question that matters is whether the FINAL score still tracks
    quality once the part of it that agreement can explain is taken out. Residualise both the
    score and the quality on agreement inside each group, then correlate the residuals: what is
    left is the part of the score's ranking ability that agreement cannot account for.
    """
    rs = []
    for idx in by_idx.values():
        s, d, a = score[idx], dockq[idx], agree[idx]
        ok = np.isfinite(s) & np.isfinite(d) & np.isfinite(a)
        if ok.sum() < 4 or np.ptp(d[ok]) <= 0.05 or np.ptp(a[ok]) == 0:
            continue
        s, d, a = s[ok], d[ok], a[ok]
        A = np.c_[a, np.ones_like(a)]
        sr = s - A @ np.linalg.lstsq(A, s, rcond=None)[0]
        dr = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
        r = _spearman(sr, dr)
        if np.isfinite(r):
            rs.append(r)
    return (float(np.mean(rs)) if rs else float("nan")), len(rs)


def score_metrics(score, dockq, group_key, agree=None, skip_spread=0.05):
    """The headline number is the SELECTION-GAIN FRACTION; everything else is secondary.

    WHY SELECTION GAIN IS THE HEADLINE. It is what the score is actually for -- pick one candidate
    per group and keep its quality:

        gain fraction = sum over groups (quality of the top-scored - group mean quality)
                        / sum over groups (best quality in the group - group mean quality)

    1.0 is a perfect selector, 0.0 is no better than an average pick, negative is worse. It needs
    NO SKIP THRESHOLD: a group whose candidates all share one quality contributes exactly 0 to
    both sums and so drops out on its own. The mean within-group rank correlation does need a
    threshold, and the baseline moves 0.044 across a plausible range of it -- more than any
    improvement we would call a result -- so it cannot be the number a decision rests on.

    IT IS A RATIO OF SUMS, not a mean of per-group ratios. Per-group ratios divide by a tiny
    denominator whenever a group has little spread, which makes a handful of flat groups dominate
    the average; the ratio of sums weights each group by how much quality was actually available
    to win in it.
    """
    score, dockq = np.asarray(score, float), np.asarray(dockq, float)
    by_idx = {}
    for i, k in enumerate(group_key):
        by_idx.setdefault(k, []).append(i)
    by_idx = {k: np.asarray(v) for k, v in by_idx.items()}

    within, selected, num, den, oracle = {}, [], 0.0, 0.0, []
    for k, idx in by_idx.items():
        s, d = score[idx], dockq[idx]
        mu = float(np.mean(d))
        num += float(d[int(np.argmax(s))]) - mu
        den += float(np.max(d)) - mu
        oracle.append(float(np.max(d)))
        selected.append(float(d[int(np.argmax(s))]))
        if np.ptp(d) > skip_spread:
            r = _spearman(s, d)
            if np.isfinite(r):
                within[k] = r
    out = dict(gain_frac=(num / den if den > 0 else float("nan")),
               gain_abs=num / max(len(by_idx), 1),
               oracle_gain_abs=den / max(len(by_idx), 1),
               spearman_pooled=_spearman(score, dockq),
               spearman_within=float(np.mean(list(within.values()))) if within else float("nan"),
               within_by_group=within, n_within=len(within), skip_spread=skip_spread,
               n_skipped=len(by_idx) - len(within),
               selected_dockq=float(np.mean(selected)) if selected else float("nan"),
               oracle_dockq=float(np.mean(oracle)),
               n_groups=len(by_idx), n_records=len(score))
    if agree is not None:
        agree = np.asarray(agree, float)
        out["partial_within"], out["n_partial"] = _partial_within(score, dockq, agree, by_idx)
    return out


# ----------------------------------------------------------------------------------------------
# Data plumbing
# ----------------------------------------------------------------------------------------------


def load_labels(path):
    import pandas as pd
    df = pd.read_csv(path)
    need = {"structure", "split", "interface", "seed", "pose", "dockq", "iptm", "agreement"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"STOP: {path} is missing column(s) {sorted(missing)}")
    lab, by_group = {}, {}
    for r in df.itertuples(index=False):
        k = (r.interface, int(r.seed), int(r.pose))
        # (dockq, iptm). The CSV's iptm comes from the ORIGINAL inference run, the cache's from a
        # recomputation over the trunk's cached coordinates. They must agree, or the two describe
        # different geometry -- see the stale-coordinate guard in load_group.
        # AGREEMENT IS CARRIED FOR THE DIAGNOSTIC, never as a model input. The whole point is to
        # find out whether the head's ranking survives once agreement is partialled out; feeding
        # it in would make that question unanswerable.
        lab[k] = (float(r.dockq), float(r.iptm) if hasattr(r, "iptm") else float("nan"),
                  float(r.agreement))
        by_group.setdefault(k[:2], []).append(k)
    struct_of = dict(zip(df.interface, df.structure))
    split_of = dict(zip(df.structure, df.split))
    # by_group indexes (interface, seed) -> its record keys. Built once: the within-seed shuffle
    # and the --overfit record count both need it per file, and rescanning 244,710 rows per file
    # turned a one-second setup into minutes.
    return lab, struct_of, split_of, by_group


class DistinctStructureBatches(torch.utils.data.Sampler):
    """Batches of whole blueprints, at most one per STRUCTURE, reshuffled every epoch.

    WHY NOT shuffle=True. A plain shuffle draws blueprints independently, so with 50 structures a
    batch of 8 contains two blueprints of the SAME structure about 44% of the time. Those two
    share an antigen, a trunk and most of their geometry, so their gradients are strongly
    correlated: the batch costs 8 blueprints of memory and time but carries closer to 7
    blueprints of independent signal. Spending the step on 8 different structures is strictly
    more information for the same price.

    IT IS NOT A CORRECTNESS ISSUE, so this is a sampler and not a guard -- L_within centres
    within (blueprint, group pair), and two blueprints of one structure are different groups, so
    nothing leaks between them either way. The gain is purely gradient diversity per step.

    GREEDY, LARGEST-REMAINING-FIRST. Structures have unequal blueprint counts, so taking them in
    a fixed cycle would exhaust the small ones early and leave the last epochs' batches made up
    of the few large structures. Draining the structures with the most left first keeps batches
    full for as long as possible; only the tail runs short, and a short tail batch is kept rather
    than dropped so every blueprint is seen each epoch.
    """

    def __init__(self, keys, batch_size, seed=0):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.by_struct = {}
        for i, k in enumerate(keys):
            self.by_struct.setdefault(k, []).append(i)
        self._batches = None

    def set_epoch(self, e):
        self.epoch = int(e)
        self._batches = None

    def _build(self):
        rng = np.random.default_rng(self.seed * 100003 + self.epoch)
        pools = []
        for st in sorted(self.by_struct):
            idx = list(self.by_struct[st])
            rng.shuffle(idx)
            pools.append(idx)
        out = []
        while any(pools):
            # largest remaining first, ties broken randomly so the same structure does not always
            # lead the batch
            order = sorted(range(len(pools)),
                           key=lambda i: (-len(pools[i]), rng.random()))
            batch = [pools[i].pop() for i in order[:self.batch_size] if pools[i]]
            if batch:
                out.append(batch)
            pools = [p for p in pools if p]
        rng.shuffle(out)
        return out

    def __iter__(self):
        if self._batches is None:
            self._batches = self._build()
        return iter(self._batches)

    def __len__(self):
        if self._batches is None:
            self._batches = self._build()
        return len(self._batches)


def shuffle_labels_within_seed(labels, by_group, files, seed):
    """Permute DockQ WITHIN each (interface, seed) group -- the capacity control.

    The marginal distribution of DockQ, the group sizes and every input are untouched; only the
    assignment of label to candidate inside a seed is destroyed. A head that still drives training
    loss to ~0 has shown it can memorise 15 numbers per group, not that it has read geometry.
    """
    rng = np.random.default_rng(seed)
    out = dict(labels)
    for f in files:
        keys = by_group.get(parse_cache_name(f), [])
        # ONLY THE QUALITY MOVES. The tuple is (quality, csv score, agreement) and the other two
        # must stay with their own candidate:
        #   - the csv score is what --drop-frozen-gap compares against the score recomputed from
        #     the cached table. Permuting it makes almost every record look mismatched, so the
        #     drop would fire on nearly the whole training set and the control would silently
        #     become a run on whatever survived.
        #   - agreement is the partial-correlation diagnostic. Permuting it would make the
        #     control's own diagnostic meaningless.
        # Shuffling the whole tuple is a strictly weaker control that also breaks both.
        qs = [out[k][0] for k in keys]
        rng.shuffle(qs)
        for k, q in zip(keys, qs):
            out[k] = (q,) + tuple(out[k][1:])
    return out


def split_by_structure(files, struct_of, holdout_frac, seed):
    """HOLD OUT WHOLE STRUCTURES. 82% of structures carry more than one interface and they share a
    context, so splitting on interfaces would put the same shared context on both sides and the
    held-out number would be optimistic."""
    structs = sorted({struct_of.get(parse_cache_name(f)[0], parse_cache_name(f)[0].split("_")[0])
                      for f in files})
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(structs))
    n_hold = max(1, int(round(holdout_frac * len(perm))))
    hold = set(perm[:n_hold])

    def st(f):
        i = parse_cache_name(f)[0]
        return struct_of.get(i, i.split("_")[0])
    return [f for f in files if st(f) not in hold], [f for f in files if st(f) in hold], sorted(hold)


# ----------------------------------------------------------------------------------------------
# Train / evaluate
# ----------------------------------------------------------------------------------------------


def make_schedule(opt, total_steps, warmup, min_lr, base_lr):
    """Linear warmup then cosine decay to min_lr, stepped PER OPTIMISER STEP, not per epoch.

    Per step because the whole run is only ~100 steps an epoch; a per-epoch cosine would spend the
    first epoch at full learning rate, which is the opposite of a warmup.
    """
    import math

    def f(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        if total_steps <= warmup:
            return min_lr / base_lr
        t = (step - warmup) / max(total_steps - warmup, 1)
        cos = 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))
        return (min_lr + (base_lr - min_lr) * cos) / base_lr

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def run_epoch(model, loader, opt, args, device, train=True, sched=None):
    model.train(train)
    tot, n_batch, parts = 0.0, 0, dict(abs=0.0, sec=0.0, npair=0)
    rows, ess_all = [], []
    for batch in loader:
        frozen = batch["frozen"].to(device)
        dockq = batch["dockq"].to(device)
        size = batch["size"].to(device)
        grp = batch["group"].to(device)
        if args.ragged:
            # THE 66 COLUMNS ARE ASSEMBLED HERE, on the device, from fp16 bins. The loader worker
            # did nothing but read and slice -- measured 66x faster per group than building the
            # features on the CPU, which is what left the card at 0% utilisation.
            bins = batch["bins"].to(device, non_blocking=True)
            dist = batch["dist"].to(device, non_blocking=True) \
                if batch["dist"] is not None else None
            rec_idx = batch["rec_idx"].to(device, non_blocking=True)
            with torch.set_grad_enabled(train):
                feats = build_features_on_device(
                    bins, dist, batch["direction"].to(device), rec_idx,
                    batch["w_rows"].to(device), batch["w_idx"].to(device),
                    args._spec, args._centers)
                score = model.forward_ragged(feats, rec_idx, batch["n_records"], frozen, size,
                                             chunk=None if train else args.eval_chunk)
        else:
            feats = batch["feats"].to(device)
            pm = batch["pair_mask"].to(device)
            with torch.set_grad_enabled(train):
                score = model(feats, frozen, size, pm,
                              chunk=None if train else args.eval_chunk)
        with torch.set_grad_enabled(train):
            # THE LOSS IS COMPUTED ON THE UNCLIPPED OUTPUT. Clipping to [0, 1] happens only for
            # the reported metrics below: clipping inside the loss would zero the gradient for
            # every record the head has pushed outside the range, which is exactly where it most
            # needs to be pulled back.
            la = abs_loss(score, dockq, args.abs_form, args.huber_beta)
            if args.loss_form == "within":
                lsec, npair = within_loss(score, dockq, grp)
            else:
                lsec, npair = rank_loss(score, dockq, grp, args.rank_form, args.rank_tau,
                                        args.rank_margin, args.rank_min_gap)
            loss = la + args.lam * lsec
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
            opt.step()
            if sched is not None:
                sched.step()
        tot += float(loss)
        parts["abs"] += float(la)
        parts["sec"] += float(lsec)
        parts["npair"] += npair
        n_batch += 1
        if args.log_every and n_batch % args.log_every == 0:
            print(f"    step {n_batch:>5}  total {float(loss):.6f}  L_abs {float(la):.6f}  "
                  f"L_{args.loss_form} {float(lsec):.6f}  "
                  f"({'groups' if args.loss_form == 'within' else 'pairs'} {npair})", flush=True)
        gkeys = [batch["meta"][g] for g in batch["group"].tolist()]
        # CLIPPED FOR REPORTING, NOT FOR THE LOSS. DockQ lives in [0, 1], so a score outside it
        # is meaningless as a prediction even though it is a perfectly good gradient signal.
        if not train and args.report_ess:
            ess_all.append((model.ess(feats, rec_idx, batch["n_records"],
                                      chunk=args.eval_chunk) if args.ragged
                            else model.ess(feats, pair_mask=pm, chunk=args.eval_chunk))
                           .float().cpu().numpy())
        reported = score.detach() if train else score.detach().clamp(0.0, 1.0)
        rows.append((reported.cpu().numpy(), batch["frozen"].numpy(),
                     batch["dockq"].numpy(), gkeys, batch["agree"].numpy(),
                     batch["poses"].numpy()))
    score = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0)
    frozen = np.concatenate([r[1] for r in rows]) if rows else np.zeros(0)
    dockq = np.concatenate([r[2] for r in rows]) if rows else np.zeros(0)
    gkeys = [k for r in rows for k in r[3]]
    agree = np.concatenate([r[4] for r in rows]) if rows else np.zeros(0)
    cand = np.concatenate([r[5] for r in rows]) if rows else np.zeros(0)
    return (dict(loss=tot / max(n_batch, 1), abs=parts["abs"] / max(n_batch, 1),
                 sec=parts["sec"] / max(n_batch, 1), n_sec=parts["npair"],
                 loss_form=args.loss_form,
                 ess_median=(float(np.median(np.concatenate(ess_all))) if ess_all
                             else float("nan")),
                 ess_p5=(float(np.percentile(np.concatenate(ess_all), 5)) if ess_all
                         else float("nan"))),
            dict(score=score, frozen=frozen, dockq=dockq, gkeys=gkeys, agree=agree,
                 cand=cand))


def dump_records(path, out, base_scale, base_offset):
    """One row per record: enough to recompute every diagnostic afterwards, offline.

    BASE AND RAW SCORE ARE SEPARATE COLUMNS. `base` is the calibrated frozen score the head
    actually added its correction to; `frozen` is the raw score. Keeping only one of them makes
    the correction unrecoverable -- correction = score - base, and the rescale-only reference
    needs `base` while the untouched baseline needs `frozen`.

    IDS PER RECORD (example, group pair, blueprint, candidate) so folds can be pooled and joined
    back to anything, and so a per-example or per-group table can be rebuilt without rerunning.
    """
    import csv as _csv
    with open(path, "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["example", "group_pair", "blueprint", "candidate", "group",
                    "score", "base", "frozen", "quality", "agreement", "correction"])
        for gk, sc, fz, q, agv, cd in zip(out["gkeys"], out["score"], out["frozen"],
                                          out["dockq"], out["agree"], out["cand"]):
            base = fz * base_scale + base_offset
            w.writerow([gk[0], gk[1], gk[2], int(cd), f"{gk[1]}__{gk[2]}",
                        f"{sc:.6f}", f"{base:.6f}", f"{fz:.6f}", f"{q:.6f}", f"{agv:.6f}",
                        f"{sc - base:.6f}"])
    print(f"wrote {path} ({len(out['score'])} record(s))", flush=True)


def report(tag, out, base_scale=1.0, base_offset=0.0, skip_spread=0.05):
    """THE HEADLINE IS gain frac. Three rows, because two of them are traps.

    `frozen` is the raw score. `rescaled` is the SAME score through the fitted scale and offset --
    a model that learned nothing but a recalibration lands exactly there, so it is the line the
    head has to clear, not the raw one. `head` is the trained model. Reporting only frozen vs head
    would credit the head with the rescale.

    `agreement` IS THE NUMBER TO BEAT, and it is scored here from the SAME dump as the head rather
    than from a separate table, so no cohort difference can flatter either one. On the 48 examples
    its selection gain is +0.1521 against the frozen score's +0.0195, so a head that improves on
    the frozen score has still done nothing useful unless it also clears this line. It is printed
    on every held-out table for that reason: a result that omits it invites the wrong comparison.
    """
    ag = out.get("agree")
    head = score_metrics(out["score"], out["dockq"], out["gkeys"], ag, skip_spread)
    base = score_metrics(out["frozen"], out["dockq"], out["gkeys"], ag, skip_spread)
    resc = score_metrics(np.asarray(out["frozen"], float) * base_scale + base_offset,
                         out["dockq"], out["gkeys"], ag, skip_spread)
    # COMPARE THE WITHIN-SEED MEANS OVER THE SAME SEEDS. A seed whose scores are all equal has no
    # Spearman, and that can happen for one arm and not the other -- so the two raw means can be
    # averages over different subsets and their difference would not be a difference at all.
    common = sorted(set(head["within_by_group"]) & set(base["within_by_group"]))
    hw = float(np.mean([head["within_by_group"][k] for k in common])) if common else float("nan")
    bw = float(np.mean([base["within_by_group"][k] for k in common])) if common else float("nan")
    print(f"  {tag:<9} {'':<8} {'gain frac':>10} {'pooled rho':>11} {'within rho':>11} "
          f"{'partial':>9} {'sel DockQ':>10}")
    rows = [("frozen", base, bw), ("rescaled", resc, None)]
    if ag is not None and len(np.asarray(ag)) == len(np.asarray(out["dockq"])):
        rows.append(("agreement",
                     score_metrics(np.asarray(ag, float), out["dockq"], out["gkeys"], ag,
                                   skip_spread),
                     None))
    rows.append(("head", head, hw))
    for lbl, m, w in rows:
        wv = w if w is not None else m["spearman_within"]
        print(f"  {'':<9} {lbl:<8} {m['gain_frac']:>10.4f} {m['spearman_pooled']:>11.4f} "
              f"{wv:>11.4f} {m.get('partial_within', float('nan')):>9.4f} "
              f"{m['selected_dockq']:>10.4f}")
    print(f"  {'':<9} {'d(resc)':<8} {head['gain_frac']-resc['gain_frac']:>+10.4f} "
          f"{head['spearman_pooled']-resc['spearman_pooled']:>+11.4f} "
          f"{hw-bw:>+11.4f} "
          f"{head.get('partial_within', float('nan'))-resc.get('partial_within', float('nan')):>+9.4f} "
          f"{head['selected_dockq']-resc['selected_dockq']:>+10.4f}"
          f"   (oracle {head['oracle_dockq']:.4f}, {head['n_groups']} seeds, "
          f"{head['n_records']} records, within rho over {len(common)} of them)")
    # THE CORRECTION'S MAGNITUDE, PRINTED EVERY TIME. --alpha does not bound it: alpha multiplies
    # the output of an unbounded Linear, so the layer simply learns weights 1/alpha larger and the
    # reachable set is unchanged -- it is an effective learning rate on `final`, nothing more. And
    # the rank term depends only on within-seed score DIFFERENCES, so it is invariant to any
    # per-group shift and is minimised by driving |diff| to infinity. With --abs-form none and
    # weight decay forced to 0 under --overfit, nothing in the objective keeps the correction
    # small, and a head can post an excellent within-seed rho while wrecking across-target
    # calibration. Pooled rho would eventually show it; this shows it immediately.
    # THE LOSS BASELINES, because the rank columns above CANNOT show a rescale. A positive-slope
    # scale and offset is monotone, so it leaves every ordering untouched: gain frac, both rank
    # correlations and selected quality are bitwise identical for `frozen` and `rescaled`. That is
    # exactly why the headline is a rank metric -- a head that learned nothing but a recalibration
    # scores zero improvement on it by construction. The losses are the only place a rescale shows
    # up, so they are the only place it needs to be subtracted out.
    import numpy as _np
    _q = _np.asarray(out["dockq"], dtype=_np.float64)
    _gk = {}
    for _i, _k in enumerate(out["gkeys"]):
        _gk.setdefault(_k, []).append(_i)
    def _losses(pred):
        r = _np.asarray(pred, dtype=_np.float64) - _q
        c = r.copy()
        for _idx in _gk.values():
            _idx = _np.asarray(_idx)
            c[_idx] = r[_idx] - r[_idx].mean()
        return float((r ** 2).mean()), float((c ** 2).mean())
    fa, fw = _losses(out["frozen"])
    ra, rw = _losses(_np.asarray(out["frozen"], float) * base_scale + base_offset)
    ha, hw2 = _losses(out["score"])
    print(f"  {'':<9} {'losses':<8} {'L_abs':>10} {'L_within':>11}")
    for lbl, (xa, xw) in (("frozen", (fa, fw)), ("rescaled", (ra, rw)), ("head", (ha, hw2))):
        print(f"  {'':<9} {lbl:<8} {xa:>10.6f} {xw:>11.6f}")

    # WITHIN-GROUP SPREAD OF THE CORRECTION AGAINST THE BASE, and their within-group
    # correlation. Both are READ-ONLY reductions over the dump. The ratio says whether the head
    # moves candidates relative to each other at all; the correlation says in which direction.
    # Flattening the base predicts a ratio near 1 with a correlation near -1 (the correction is
    # the base's within-group variation, negated). Fitting noise predicts a ratio above 1 with a
    # correlation near 0.
    _base = np.asarray(out["frozen"], dtype=np.float64) * base_scale + base_offset
    _corr_v = np.asarray(out["score"], dtype=np.float64) - _base
    sd_c, sd_b, rs = [], [], []
    for _idx in _gk.values():
        _i = _np.asarray(_idx)
        if _i.size < 3:
            continue
        c, b = _corr_v[_i], _base[_i]
        sd_c.append(c.std()); sd_b.append(b.std())
        if c.std() > 0 and b.std() > 0:
            rs.append(float(np.corrcoef(c, b)[0, 1]))
    if sd_b:
        ratio = float(np.mean(sd_c) / max(np.mean(sd_b), 1e-12))
        print(f"  {'':<9} within-group spread: correction {np.mean(sd_c):.5f} vs base "
              f"{np.mean(sd_b):.5f}  ratio {ratio:.3f}   corr(correction, base) "
              f"{np.mean(rs) if rs else float('nan'):+.3f} over {len(rs)} group(s)")

    corr = np.asarray(out["score"], dtype=np.float64) - np.asarray(out["frozen"], dtype=np.float64)
    # GROUPED WITH A DICT, NOT np.unique. gkeys holds (interface, seed) TUPLES, so np.asarray
    # makes a 2-D array of strings and `gk == g` broadcasts element-wise instead of matching rows.
    import collections as _c
    _g = _c.defaultdict(list)
    for i, k in enumerate(out["gkeys"]):
        _g[tuple(k) if isinstance(k, (list, tuple, np.ndarray)) else k].append(i)
    per_grp = [corr[v].mean() for v in _g.values()]
    print(f"  {'':<9} {'|corr|':<6} mean {np.abs(corr).mean():.4f}  max {np.abs(corr).max():.4f}"
          f"  sd of per-seed mean {np.std(per_grp):.4f}")
    head["corr_abs_mean"] = float(np.abs(corr).mean())
    head["corr_abs_max"] = float(np.abs(corr).max())
    head["corr_group_mean_sd"] = float(np.std(per_grp))
    head["spearman_within_common"], base["spearman_within_common"] = hw, bw
    for d in (head, base):
        d.pop("within_by_group")
    return dict(head=head, frozen=base)


def sanity_check(args):
    """Reproduce the frozen score from the stored bins on real cache files. Read-only."""
    files = cache_files(args.cache_dir)[:args.sanity_n]
    if not files:
        raise SystemExit(f"STOP: no .npz under {args.cache_dir}")
    worst = 0.0
    for f in files:
        z = np.load(f, allow_pickle=False)
        rows_idx, cols_idx, live_idx = z["rows_idx"], z["cols_idx"], z["live_idx"]
        live = np.zeros(int(z["n_token"]), dtype=bool)
        live[live_idx] = True
        mn, mx, nb = [float(v) for v in z["bins"]]
        rep = frozen_iptm_from_bins(
            torch.from_numpy(z["ab_ag"].astype(np.float32)),
            torch.from_numpy(z["ag_ab"].astype(np.float32)),
            len(rows_idx) + len(cols_idx),
            torch.from_numpy(live[rows_idx].copy()), torch.from_numpy(live[cols_idx].copy()),
            mn, mx).numpy()
        e = float(np.abs(rep - z["iptm"]).max())
        worst = max(worst, e)
        print(f"  {os.path.basename(f):<28} n_pair_tokens {len(rows_idx)+len(cols_idx):>5}  "
              f"max|repro-stored| {e:.2e}")
    print(f"WORST {worst:.2e} over {len(files)} file(s) "
          f"({'OK' if worst < 1e-3 else 'TOO LARGE'}; fp16 storage alone costs ~1e-5)")
    return 0 if worst < 1e-3 else 1


def main(argv=None):
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", default=f"{ROOT}/extra_training/training/fold/pae_cache_probe50")
    ap.add_argument("--labels", default=f"{ROOT}/paper_v2/pose_agreement_free15.csv.gz")
    ap.add_argument("--out", default=None, help="write a json of the final metrics here")
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--file-order", default="roundrobin", choices=["roundrobin", "sorted"],
                    help="roundrobin interleaves one file per structure so any truncation spans "
                         "structures; sorted is the old alphabetical order, kept only to "
                         "reproduce runs made before that was fixed")

    g = ap.add_argument_group("ablation -- what the full-scale cache would have to store")
    g.add_argument("--inputs", default="summaries,bins",
                   help="comma list from summaries,s,bins,distance; 's' is the pair TM score "
                        "alone, without E[e] and its spread")
    g.add_argument("--bins", type=int, default=64, choices=[64, 32, 16],
                   help="shortcut: 64=none, 32=optimal32, 16=optimal16")
    g.add_argument("--bin-scheme", default=None, choices=sorted(BIN_SCHEMES),
                   help="name a merge table explicitly, overriding --bins")
    g.add_argument("--near-only", type=int, default=0,
                   help="keep the bin distribution for only the K nearest partners of each row")
    g.add_argument("--dist-scale", type=float, default=10.0,
                   help="divide distances by this so they sit near the other columns' range")
    g.add_argument("--dist-valid-flag", action="store_true",
                   help="add the finite-distance indicator; constant 1 for every cached pose, so "
                        "off by default")
    g.add_argument("--dist-dir", default=None, help="the distance sidecar (pae_distances.py)")
    g.add_argument("--no-distance", action="store_true",
                   help="drop 'distance' from --inputs whatever else was asked for")
    g.add_argument("--no-direction-flag", action="store_true")
    g.add_argument("--max-pairs", type=int, default=4096, help="0 = every pair")

    g = ap.add_argument_group("model")
    g.add_argument("--hidden", type=int, default=64)
    g.add_argument("--vec-dim", type=int, default=32)
    g.add_argument("--layers", type=int, default=2)
    g.add_argument("--final-hidden", type=int, default=0)
    g.add_argument("--alpha", type=float, default=1.0)
    g.add_argument("--size-feature", default="log", choices=["log", "raw"])

    g = ap.add_argument_group("loss")
    # MSE BY DEFAULT NOW, because the brief defines L_abs as the mean squared residual and the
    # identity L_abs = L_within + mean(group-mean residual)^2 that check 2 asserts only holds for
    # a squared loss. --abs-form huber remains for the earlier arm.
    g.add_argument("--abs-form", default="mse", choices=["huber", "mse", "none"])
    g.add_argument("--huber-beta", type=float, default=0.1)
    g.add_argument("--loss-form", default="within", choices=["within", "rank"],
                   help="the secondary term. within: squared residual after removing each "
                        "group's mean residual -- no constants to tune, blind to a group's "
                        "level by construction. rank: the earlier pairwise term, kept "
                        "selectable as the comparison arm.")
    g.add_argument("--lam", type=float, default=1.0,
                   help="weight on the secondary term. With within and equal group sizes, "
                        "L_abs = between + within, so the total is between + (1+lam)*within: "
                        "lam=1 counts the within part twice.")
    g.add_argument("--log-every", type=int, default=1,
                   help="print total, L_abs and the secondary term every N steps; 0 is off")
    g.add_argument("--lambda-rank", type=float, default=None,
                   help="deprecated alias for --lam, kept so older recorded commands still run")
    g.add_argument("--rank-form", default="logistic", choices=["logistic", "margin"])
    g.add_argument("--rank-tau", type=float, default=0.05)
    g.add_argument("--rank-margin", type=float, default=0.05)
    g.add_argument("--rank-min-gap", type=float, default=0.0,
                   help="LEAVE AT 0. A gap threshold deletes 83.6%% of within-seed pairs.")

    g = ap.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=20)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--warmup-steps", type=int, default=100)
    g.add_argument("--schedule-epochs", type=int, default=0,
                   help="compute the cosine horizon over this many epochs while running "
                        "--epochs. 0 means use --epochs. Set it so a short run is a true prefix "
                        "of a long one.")
    g.add_argument("--min-lr", type=float, default=1e-5,
                   help="cosine floor; 0 disables the schedule entirely")
    g.add_argument("--exclude-examples", default="",
                   help="comma list of examples to drop entirely. NO LONGER NEEDED FOR THE "
                        "MIS-PAIRED LABELS, which is what 6fy3,9o4n were excluded for: "
                        "--require-label-pair drops the 1,299 individual records whose quality "
                        "was measured on a different model pair than their features, catches "
                        "9ctu, 8ulf and 4o51 as well (which that exclusion missed), and keeps "
                        "the 1,854 sound records those five structures do have.")
    g.add_argument("--weight-decay", type=float, default=0.0)
    g.add_argument("--clip-grad", type=float, default=0.0)
    g.add_argument("--batch-groups", type=int, default=6,
                   help="whole blueprints per batch. 4-8 is the measured sweet spot: ~9 GB mean "
                        "and ~23 GB worst case at 8 on the full table, while a batch of 30 would "
                        "give only 20 updates per epoch over 600 blueprints.")
    g.add_argument("--distinct-structures", action=argparse.BooleanOptionalAction, default=True,
                   help="at most one blueprint per structure in a training batch; a plain "
                        "shuffle repeats a structure in ~44%% of batches of 8")
    g.add_argument("--workers", type=int, default=2)
    g.add_argument("--report-ess", action=argparse.BooleanOptionalAction, default=True,
                   help="per-record effective pair count on EVAL passes only; read-only, it "
                        "cannot touch the training numbers")
    g.add_argument("--prefetch", type=int, default=2,
                   help="batches queued per worker. workers x prefetch x batch bytes is what sits "
                        "in RAM, so raise this and --workers together only after counting it "
                        "against the box's limit.")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default="cpu")
    g.add_argument("--eval-chunk", type=int, default=0,
                   help="pairs per chunk for the streaming eval pool; 0 = one shot")

    g = ap.add_argument_group("experiments")
    g.add_argument("--overfit", type=int, default=0,
                   help="first experiment: fit N records with no regularisation and no holdout")
    g.add_argument("--shuffle-within-seed", action="store_true",
                   help="capacity control: permute DockQ inside each seed (training labels only)")
    g.add_argument("--hold-examples", default="",
                   help="comma list of examples to hold out, overriding --holdout-frac. The "
                        "cross-validation driver uses this so the folds partition the examples.")
    g.add_argument("--save-checkpoint", default="",
                   help="write the trained weights, the calibration and the input spec here")
    g.add_argument("--dump-train", default="",
                   help="per-record predictions on the TRAINING records, written in a separate "
                        "pass after the last step so it cannot perturb the training numbers")
    g.add_argument("--ragged", action="store_true",
                   help="flat pair axis with the 66 columns assembled on the device; the loader "
                        "worker then only reads and slices. Measured 66x faster per group.")
    g.add_argument("--dump-heldout", default="",
                   help="write the FINAL epoch's held-out per-record predictions here as csv, so "
                        "folds can be pooled into one per-example table")
    g.add_argument("--holdout-frac", type=float, default=0.20,
                   help="0.20 gives 10 held-out examples of 50. split_by_structure floors the "
                        "count at one structure, so this cannot express zero -- use --no-holdout.")
    g.add_argument("--no-holdout", action="store_true",
                   help="TRAIN ON EVERY STRUCTURE, no held-out set at all. For the capacity "
                        "question -- can this architecture fit its training set -- a held-out "
                        "number answers nothing, and --overfit's subset answers it on a few "
                        "structures rather than all of them. Implies --report-train, since "
                        "otherwise the run reports nothing but its own loss.")
    g.add_argument("--report-train", action="store_true",
                   help="also print the full report() table on the TRAINING records, on the same "
                        "cadence as the held-out table. The per-epoch loss line already carries "
                        "L_within, but not the gain fraction or the rank correlations, which is "
                        "what says whether a drop in training loss is reordering anything.")
    g.add_argument("--base-calibration", default="affine", choices=["affine", "none"],
                   help="fold a least-squares scale+offset of frozen->quality, fitted on TRAINING "
                        "records only, into the additive base. Without it a model that learns "
                        "nothing but a rescale cuts L_abs by 31%% for a 2.2%% move in L_within.")
    g.add_argument("--skip-spread", type=float, default=0.05,
                   help="groups whose quality spread is at most this are left out of the mean "
                        "within-group rank correlation ONLY. FIXED AT 0.05 BEFORE THE RUN: the "
                        "frozen baseline moves 0.044 between thresholds 0.00 and 0.10, more than "
                        "any improvement worth reporting, so choosing it afterwards would let the "
                        "threshold decide the result. The headline gain fraction needs no "
                        "threshold at all.")
    g.add_argument("--require-label-pair", action=argparse.BooleanOptionalAction, default=True,
                   help="keep a record only where a DockQ store row measured that quality on the "
                        "SAME model chain pair the cache file's features were built over. DockQ "
                        "is a best-over-symmetry pick among the model copies matching the "
                        "interface's reference chains, so with two identical antigen copies the "
                        "pair it scored is per-pose and is recorded only in the store's "
                        "model_chains column; the features are always the one pair parse_iface "
                        "names. 1,299 of 22,950 probe records fail, over 7 structures, and 905 "
                        "of them have a frozen gap too small for --drop-frozen-gap to see.")
    g.add_argument("--label-pair-stores", default=",".join(DOCKQ_STORES),
                   help="comma list of DockQ store csvs (iface, seed, sample, dockq, "
                        "model_chains) that --require-label-pair reads the scored pair from. "
                        "Relative paths are taken from the repo root.")
    g.add_argument("--label-pair-tol", type=float, default=0.002,
                   help="how far a store row's DockQ may sit from the label table's and still "
                        "count as the same measurement. The stores round to 3 decimals and the "
                        "label table to 4, so anything above 0.001 is a real disagreement.")
    g.add_argument("--drop-frozen-gap", type=float, default=0.01,
                   help="drop records whose csv score disagrees with the score recomputed from "
                        "the cached table by more than this. 397 of 22,950 records; 309 of them "
                        "carry another group pair's score, so the merge was ambiguous and their "
                        "quality label is swap-prone too. 0 keeps them.")
    g.add_argument("--split-seed", type=int, default=0)
    g.add_argument("--sanity-check", action="store_true",
                   help="reproduce the frozen score from the stored bins and exit")
    g.add_argument("--sanity-n", type=int, default=5)
    g.add_argument("--check-repro", action="store_true",
                   help="assert in the loader that the stored bins reproduce the stored ipTM; "
                        "off by default because it doubles the per-group read cost")
    a = ap.parse_args(argv)

    if a.sanity_check:
        return sanity_check(a)
    if a.file_order not in ("roundrobin", "sorted"):
        raise SystemExit(f"STOP: --file-order must be roundrobin or sorted, got {a.file_order!r}")

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.device != "cpu":
        print(f"NOTE: --device {a.device}; this script defaults to cpu and touches no card unless "
              f"asked.", flush=True)
    dev = torch.device(a.device)
    a.eval_chunk = a.eval_chunk or None

    inputs = [s for s in a.inputs.split(",") if s]
    if a.no_distance:
        inputs = [s for s in inputs if s != "distance"]
    scheme = a.bin_scheme or BINS_SHORTCUT[a.bins]
    spec = FeatureSpec(inputs, scheme, a.near_only, not a.no_direction_flag,
                       dist_scale=a.dist_scale, dist_valid_flag=a.dist_valid_flag)
    if a.dist_dir:
        global DIST_DIR
        DIST_DIR = a.dist_dir

    files = cache_files(a.cache_dir)
    if not files:
        raise SystemExit(f"STOP: no .npz under {a.cache_dir}. The cache job may still be running.")
    labels, struct_of, split_of, by_group = load_labels(a.labels)

    # THE MIS-PAIRED QUALITY LABELS, dropped per RECORD before anything selects files. This is the
    # defect --exclude-examples 6fy3,9o4n was standing in for, and the exclusion was both too
    # broad (it threw away those two structures' 657 sound records with the 693 bad ones) and too
    # narrow (9ctu 315, 8ulf 262 and 4o51 26 fail the same way and were trained on).
    keep_records = None
    if a.require_label_pair:
        stores = [s.strip() for s in a.label_pair_stores.split(",") if s.strip()]
        label_pairs = load_label_pairs(stores)
        if not label_pairs:
            raise SystemExit(f"STOP: --require-label-pair found no model_chains rows in "
                             f"{stores}. Point --label-pair-stores at the DockQ stores or pass "
                             f"--no-require-label-pair and say so in the run log.")
        before = len(files)
        files, keep_records, dropped, empty = label_pair_scan(files, labels, label_pairs,
                                                              a.label_pair_tol)
        print(f"LABEL PAIR  {sum(dropped.values())} record(s) whose quality was measured on a "
              f"different model pair than their features, over {len(dropped)} structure(s); "
              f"{len(keep_records)} record(s) kept; {len(empty)} of {before} file(s) lose every "
              f"candidate and are removed")
        if dropped:
            print("            " + "  ".join(f"{k} {v}" for k, v in sorted(dropped.items())))

    # ROUND-ROBIN BY STRUCTURE BEFORE ANY TRUNCATION. cache_files returns sorted order, so
    # --overfit 300 took 20 files that were ALL 2igf, --overfit 600 was 2igf plus 2y6s, and
    # --overfit 3000 reached 7 structures. Every ablation in the design doc uses --overfit 300,
    # which would have decided the full-scale storage format on one target with a 19-token
    # antigen. Interleaving one file per structure in turn means any prefix spans as many
    # structures as it has files, and the five size strata the probe was selected for survive
    # into the subset. --file-order sorted restores the old behaviour for reproducing anything
    # run before this fix.
    if a.exclude_examples:
        drop = {x.strip() for x in a.exclude_examples.split(",") if x.strip()}
        before = len(files)
        files = [f for f in files
                 if os.path.basename(f).split("_")[0] not in drop]
        print(f"EXCLUDE  {sorted(drop)}: {before - len(files)} of {before} file(s) removed")
    if a.file_order == "roundrobin":
        import collections as _c
        per = _c.OrderedDict()
        for f in files:
            per.setdefault(os.path.basename(f).split("_")[0], []).append(f)
        order, buckets = [], list(per.values())
        for k in range(max(len(v) for v in buckets)):
            order += [v[k] for v in buckets if k < len(v)]
        files = order
    if a.limit_files:
        files = files[:a.limit_files]

    if a.overfit:
        # WHOLE GROUPS, TRUNCATED AT N RECORDS. The rank term is defined on within-seed pairs, so a
        # half group would train a different objective than the one being tested. The actual record
        # count is printed rather than assumed to be N.
        chosen, n_rec = [], 0
        for f in files:
            if n_rec >= a.overfit:
                break
            chosen.append(f)
            n_rec += len(by_group.get(parse_cache_name(f), []))
        train_files, hold_files, hold = chosen, [], []
        a.weight_decay = 0.0
        print(f"OVERFIT: {len(train_files)} group(s), {n_rec} record(s), no holdout, "
              f"weight_decay forced to 0")
    elif a.no_holdout:
        # EVERY STRUCTURE TRAINS. split_by_structure's max(1, ...) floor cannot express this, and
        # --overfit expresses it only on a record-count prefix of the files. ho is built from an
        # empty list, so ho_dl is None and the held-out pass never runs.
        train_files, hold_files, hold = files, [], []
        print(f"NO HOLDOUT: all {len(train_files)} file(s) train; no held-out set")
    else:
        if a.hold_examples:
            # EXPLICIT SPLIT, for cross-validation. The driver owns which examples are held out,
            # so the folds are a partition rather than 5 independent random draws that would
            # leave some examples tested twice and others never.
            want = {x.strip() for x in a.hold_examples.split(",") if x.strip()}
            def _st(f):
                i = parse_cache_name(f)[0]
                return struct_of.get(i, i.split("_")[0])
            seen = {_st(f) for f in files}
            unknown = sorted(want - seen)
            if unknown:
                raise SystemExit(f"STOP: --hold-examples names example(s) not in the cache: "
                                 f"{unknown}")
            train_files = [f for f in files if _st(f) not in want]
            hold_files = [f for f in files if _st(f) in want]
            hold = sorted(want)
            if not train_files:
                raise SystemExit("STOP: --hold-examples held out every example")
        else:
            train_files, hold_files, hold = split_by_structure(files, struct_of, a.holdout_frac,
                                                               a.split_seed)
        comp = {}
        for st_ in hold:
            comp[split_of.get(st_, "?")] = comp.get(split_of.get(st_, "?"), 0) + 1
        # BOTH COUNTS, ALWAYS. A cache file is one (group pair, blueprint), and a blueprint
        # carries 2.04 group pairs on average -- its 15 candidates are SHARED across them. So the
        # file count nearly doubles the apparent number of independent candidate sets, and any
        # n reported per file overstates the evidence by about 2x. The within-group centring is
        # still right per file (different group pairs are different groups); it is the EVIDENCE
        # count that must be quoted per blueprint.
        def _nbp(fs):
            return len({(parse_cache_name(f)[0].split("_")[0], parse_cache_name(f)[1])
                        for f in fs})
        print(f"SPLIT by structure: {len(train_files)} train file(s) / {_nbp(train_files)} "
              f"blueprint(s), {len(hold_files)} held-out file(s) / {_nbp(hold_files)} "
              f"blueprint(s), over {len(hold)} held-out structure(s): {' '.join(hold)}")
        # The project's own train/val83 label, printed so a holdout that is silently all one side
        # of the real split is visible rather than assumed. This is a RANDOM structure split, not
        # the project split; on the probe set every cached structure is 'train'.
        print(f"         held-out structures by project split: "
              + ', '.join(f'{k} {v}' for k, v in sorted(comp.items())))

    train_labels = labels
    if a.shuffle_within_seed:
        train_labels = shuffle_labels_within_seed(labels, by_group, train_files, a.seed)
        print("CONTROL: DockQ permuted within each training seed; held-out labels untouched")

    print(f"FEATURES {spec.describe()}")
    print(f"PAIRS    max {a.max_pairs or 'all'} per record, shared across a seed's candidates")

    tr = SeedGroupDataset(train_files, train_labels, spec, a.max_pairs, a.seed,
                          drop_frozen_gap=a.drop_frozen_gap,
                          check_repro=a.check_repro, keep_records=keep_records)
    ho = SeedGroupDataset(hold_files, labels, spec, a.max_pairs, a.seed + 10_000,
                          drop_frozen_gap=a.drop_frozen_gap,
                          check_repro=a.check_repro, keep_records=keep_records)
    # THE RAGGED PATH IS CHOSEN ONCE, HERE, and every loader in the run uses it. Mixing the two
    # within a run would mean the calibration, the training pass and the dumps disagreed about
    # what a batch is.
    if a.ragged:
        tr.raw = ho.raw = True
        a._spec, a._centers = spec, bin_centers(min_bin=a.min_bin, max_bin=a.max_bin,
                                                no_bins=a.no_bins) \
            if hasattr(a, "no_bins") else bin_centers()
        print("LAYOUT   ragged: flat pair axis, fp16 payload, 66 columns built on the device")
    else:
        a._spec, a._centers = spec, bin_centers()
        print("LAYOUT   padded: pair axis padded to the batch maximum, columns built on the CPU")
    _collate = collate_raw if a.ragged else collate_groups
    mk = lambda ds, sh: torch.utils.data.DataLoader(
        ds, batch_size=a.batch_groups, shuffle=sh, num_workers=a.workers,
        collate_fn=_collate, drop_last=False,
        prefetch_factor=(a.prefetch if a.workers > 0 else None))
    # ONE BLUEPRINT PER STRUCTURE PER BATCH on the training side; the held-out pass is a full
    # sweep in fixed order, where batch composition cannot affect anything.
    if a.distinct_structures:
        tr_sampler = DistinctStructureBatches(
            [os.path.basename(f).split("_")[0] for f in train_files], a.batch_groups, a.seed)
        tr_dl = torch.utils.data.DataLoader(
            tr, batch_sampler=tr_sampler, num_workers=a.workers, collate_fn=_collate,
            prefetch_factor=(a.prefetch if a.workers > 0 else None))
    else:
        tr_sampler = None
        tr_dl = mk(tr, True)
    ho_dl = mk(ho, False) if len(ho) else None

    model = CorrectionHead(spec.dim, a.hidden, a.vec_dim, a.layers, a.final_hidden, a.alpha,
                           a.size_feature).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"MODEL    in_dim {spec.dim}, hidden {a.hidden}, vec {a.vec_dim}, "
          f"{n_par:,} parameters, correction zero at init")
    if a.base_calibration == "affine":
        fr, dq = [], []
        for b in torch.utils.data.DataLoader(tr, batch_size=a.batch_groups, shuffle=False,
                                             num_workers=a.workers, collate_fn=_collate):
            fr.append(b["frozen"].numpy())
            dq.append(b["dockq"].numpy())
        sc, off = model.fit_base(np.concatenate(fr), np.concatenate(dq))
        print(f"BASE     calibrated on TRAINING records only: "
              f"quality ~ {sc:.4f} * frozen + {off:.4f}")
    else:
        print("BASE     raw frozen score, no calibration (--base-calibration none)")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = len(tr_dl)
    # THE SCHEDULE'S HORIZON IS SEPARABLE FROM THE NUMBER OF EPOCHS RUN. A short timing run that
    # recomputed the cosine over its own 2 epochs would spend epoch 2 at the learning-rate floor
    # while the 20-epoch run it is compared against is still near peak -- so its losses would
    # diverge for a reason that has nothing to do with what is being tested. --schedule-epochs
    # pins the horizon to the long run's, making a 2-epoch prefix genuinely comparable.
    horizon = a.schedule_epochs if a.schedule_epochs > 0 else a.epochs
    sched = (make_schedule(opt, steps_per_epoch * horizon, a.warmup_steps, a.min_lr, a.lr)
             if a.warmup_steps >= 0 and a.min_lr > 0 else None)
    if sched is not None:
        print(f"SCHEDULE {steps_per_epoch} step(s)/epoch, horizon {horizon} epoch(s) = "
              f"{steps_per_epoch*horizon} steps; {a.warmup_steps} warmup then cosine "
              f"{a.lr:g} -> {a.min_lr:g}"
              + (f"   (running only {a.epochs} epoch(s))" if horizon != a.epochs else ""))

    hist, last, last_ho = [], None, None
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        # RESHUFFLE THE BATCH COMPOSITION, not just the order. Without this the sampler builds
        # its batches once and every epoch sees the identical 8-structure groupings, which is a
        # fixed partition masquerading as a shuffle.
        if tr_sampler is not None:
            tr_sampler.set_epoch(ep)
        st, tr_out = run_epoch(model, tr_dl, opt, a, dev, train=True, sched=sched)
        unit = "groups" if a.loss_form == "within" else "pairs"
        bw = model.base_weight()
        line = (f"epoch {ep:>3}  loss {st['loss']:.5f}  L_abs {st['abs']:.5f}  "
                f"L_{a.loss_form} {st['sec']:.5f}  base_w "
                f"{'n/a' if bw is None else f'{bw:+.4f}'}  ({st['n_sec']} {unit}, "
                f"{time.time()-t0:.1f}s)")
        print(line, flush=True)
        ep_rec = dict(epoch=ep, base_weight=bw, **st)
        due = ep % max(1, a.epochs // 10) == 0 or ep == a.epochs
        if a.overfit:
            ep_rec["train"] = report("train", tr_out, float(model.base_scale),
                                     float(model.base_offset), a.skip_spread)
        elif (a.report_train or a.no_holdout) and due:
            # tr_out IS THE TRAINING PASS ALREADY RUN, reused rather than re-forwarded, so this
            # costs no extra pass. It is the state the weights moved through during the epoch
            # rather than the state at its end, which is the honest thing to read anyway: a
            # number taken after the last step of the epoch it is scored on is half a train
            # metric and half an eval one.
            ep_rec["train"] = report("train", tr_out, float(model.base_scale),
                                     float(model.base_offset), a.skip_spread)
        if not a.overfit and ho_dl is not None and due:
            ho_st, ho_out = run_epoch(model, ho_dl, opt, a, dev, train=False)
            last_ho = ho_out
            ep_rec["heldout"] = report("held-out", ho_out, float(model.base_scale),
                                       float(model.base_offset), a.skip_spread)
            if np.isfinite(ho_st.get("ess_median", float("nan"))):
                print(f"  {'':<9} effective pairs per record: median "
                      f"{ho_st['ess_median']:.1f}, 5th pct {ho_st['ess_p5']:.1f}")
                ep_rec["ess_median"] = ho_st["ess_median"]
                ep_rec["ess_p5"] = ho_st["ess_p5"]
        hist.append(ep_rec)
        last = ep_rec

    if a.overfit:
        f0 = hist[0]["loss"]
        fN = hist[-1]["loss"]
        print(f"\nOVERFIT VERDICT: loss {f0:.5f} -> {fN:.5f} "
              f"({'reached ~0' if fN < 0.01 * max(f0, 1e-9) or fN < 1e-3 else 'did NOT reach 0'})"
              + ("   [SHUFFLED LABELS -- this is the capacity control, not a fit]"
                 if a.shuffle_within_seed else ""))
    if a.save_checkpoint:
        # EVERYTHING NEEDED TO SCORE AGAIN LATER. The calibration lives in buffers inside the
        # state dict, so it travels with the weights; the spec and args are stored beside them
        # because a reloaded model scored with a different input layout is silently wrong.
        torch.save(dict(state_dict=model.state_dict(), spec=spec.describe(),
                        inputs=list(spec.inputs), bin_scheme=spec.bin_scheme,
                        dist_scale=spec.dist_scale, dim=spec.dim,
                        base_scale=float(model.base_scale),
                        base_offset=float(model.base_offset),
                        args=vars(a), epochs_run=len(hist)), a.save_checkpoint)
        print(f"wrote {a.save_checkpoint}")
    if a.dump_train:
        # A SEPARATE PASS AFTER TRAINING, never the training pass itself. Reusing the last
        # training epoch's predictions would mean reporting scores from weights that were still
        # moving mid-epoch; and drawing a fresh pass through the training loader inside the loop
        # would consume the generator and shift every later epoch's batch composition. This runs
        # once, after the last step, in eval order, so it cannot perturb anything above it.
        tr_eval = torch.utils.data.DataLoader(
            tr, batch_size=a.batch_groups, shuffle=False, num_workers=a.workers,
            collate_fn=(collate_raw if a.ragged else collate_groups))
        _, tr_dump = run_epoch(model, tr_eval, opt, a, dev, train=False)
        dump_records(a.dump_train, tr_dump, float(model.base_scale), float(model.base_offset))
    if a.dump_heldout and last_ho is not None:
        # ONE ROW PER HELD-OUT RECORD at the final epoch. Pooling fold-level SUMMARIES would be
        # wrong for the gain fraction: it is a ratio of sums, so the folds must be pooled at the
        # record level and the ratio taken once over everything.
        dump_records(a.dump_heldout, last_ho, float(model.base_scale),
                     float(model.base_offset))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(args=vars(a), spec=spec.describe(), history=hist, final=last), fh,
                      indent=1, default=str)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
