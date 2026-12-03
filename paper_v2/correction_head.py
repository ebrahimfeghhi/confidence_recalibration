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


def pair_summaries(p, w, centers):
    """p [..., B] probabilities -> (s, mean, sd) each [...]. Computed at FULL bin resolution."""
    s = (p * w).sum(-1)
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
    # THE POSE ORDER AND THE INDEX ARRAYS MUST MATCH THE PAE FILE, or the distances would be
    # attached to the wrong pairs of the wrong candidates -- silently, since the shapes agree.
    if not np.array_equal(np.asarray(z["poses"]), np.asarray(poses)):
        raise ValueError(f"{f}: pose order differs from the PAE file")
    if not (np.array_equal(np.asarray(z["rows_idx"]), np.asarray(rows_idx))
            and np.array_equal(np.asarray(z["cols_idx"]), np.asarray(cols_idx))):
        raise ValueError(f"{f}: row/column token indices differ from the PAE file")
    return torch.from_numpy(np.asarray(z["dist"], dtype=np.float32))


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
    s, mu, sd = pair_summaries(block, w, centers)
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


class SeedGroupDataset(torch.utils.data.Dataset):
    def __init__(self, files, labels, spec, max_pairs=4096, sample_seed=0, pose_subset=None,
                 check_repro=False):
        self.files = list(files)
        self.labels = labels            # dict (iface, seed, pose) -> (dockq, frozen iptm)
        self.spec = spec
        self.max_pairs = int(max_pairs)
        self.sample_seed = int(sample_seed)
        self.pose_subset = pose_subset
        self.check_repro = bool(check_repro)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return load_group(self.files[i], self.labels, self.spec, self.max_pairs,
                          self.sample_seed + i, self.pose_subset, self.check_repro)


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


def load_group(path, labels, spec, max_pairs, sample_seed, pose_subset=None, check_repro=False):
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
    cached_iptm = np.asarray(z["iptm"], dtype=np.float64)
    frozen_gap = np.zeros(len(poses), dtype=np.float64)
    for k, pz in enumerate(poses):
        v = labels.get((iface, seed, int(pz)))
        if v is None:
            keep_pose[k] = False
            continue
        dq, csv_iptm = v
        if np.isfinite(csv_iptm):
            frozen_gap[k] = abs(csv_iptm - cached_iptm[k])
        dockq[k] = dq
    if pose_subset is not None:
        keep_pose &= np.isin(poses, pose_subset)
    if not keep_pose.any():
        raise RuntimeError(f"{path}: no candidate has a DockQ label")

    arr_ab = z["ab_ag"][keep_pose]                       # fp16 [P, n_i, n_j, B]
    arr_ag = z["ag_ab"][keep_pose]                       # fp16 [P, n_j, n_i, B]
    poses, dockq = poses[keep_pose], dockq[keep_pose]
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
                dockq=torch.from_numpy(dockq), size=size,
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
                size=torch.cat([b["size"] for b in batch]),
                meta=[(b["pdb"], b["iface"], b["seed"]) for b in batch],
                poses=torch.cat([b["poses"] for b in batch]))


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
        self.size_feature = size_feature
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

    def correction(self, feats, frozen, size, pair_mask=None, chunk=None):
        v = self.pool(feats, pair_mask, chunk)
        sz = torch.log1p(size) if self.size_feature == "log" else size
        return self.alpha * self.final(torch.cat([v, sz, frozen.unsqueeze(-1)], dim=-1)).squeeze(-1)

    def forward(self, feats, frozen, size, pair_mask=None, chunk=None):
        return frozen + self.correction(feats, frozen, size, pair_mask, chunk)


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


def score_metrics(score, dockq, group_key):
    """Pooled Spearman, mean within-seed Spearman, and selected DockQ (true DockQ of the top-1)."""
    score, dockq = np.asarray(score, float), np.asarray(dockq, float)
    by = {}
    for k, s, d in zip(group_key, score, dockq):
        by.setdefault(k, ([], []))
        by[k][0].append(s)
        by[k][1].append(d)
    within, selected = {}, []
    for k, (s, d) in by.items():
        s, d = np.asarray(s), np.asarray(d)
        r = _spearman(s, d)
        if np.isfinite(r):
            within[k] = r
        selected.append(float(d[int(np.argmax(s))]))
    return dict(spearman_pooled=_spearman(score, dockq),
                spearman_within=float(np.mean(list(within.values()))) if within else float("nan"),
                within_by_group=within, n_within=len(within),
                selected_dockq=float(np.mean(selected)) if selected else float("nan"),
                oracle_dockq=float(np.mean([float(np.max(d)) for _s, d in by.values()])),
                n_groups=len(by), n_records=len(score))


# ----------------------------------------------------------------------------------------------
# Data plumbing
# ----------------------------------------------------------------------------------------------


def load_labels(path):
    import pandas as pd
    df = pd.read_csv(path)
    need = {"structure", "split", "interface", "seed", "pose", "dockq", "iptm"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"STOP: {path} is missing column(s) {sorted(missing)}")
    lab, by_group = {}, {}
    for r in df.itertuples(index=False):
        k = (r.interface, int(r.seed), int(r.pose))
        # (dockq, iptm). The CSV's iptm comes from the ORIGINAL inference run, the cache's from a
        # recomputation over the trunk's cached coordinates. They must agree, or the two describe
        # different geometry -- see the stale-coordinate guard in load_group.
        lab[k] = (float(r.dockq), float(r.iptm) if hasattr(r, "iptm") else float("nan"))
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
        vals = [out[k] for k in keys]
        rng.shuffle(vals)
        for k, v in zip(keys, vals):
            out[k] = v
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


def run_epoch(model, loader, opt, args, device, train=True):
    model.train(train)
    tot, n_batch, parts = 0.0, 0, dict(abs=0.0, sec=0.0, npair=0)
    rows = []
    for batch in loader:
        feats = batch["feats"].to(device)
        pm = batch["pair_mask"].to(device)
        frozen = batch["frozen"].to(device)
        dockq = batch["dockq"].to(device)
        size = batch["size"].to(device)
        grp = batch["group"].to(device)
        with torch.set_grad_enabled(train):
            score = model(feats, frozen, size, pm,
                          chunk=None if train else args.eval_chunk)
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
        reported = score.detach() if train else score.detach().clamp(0.0, 1.0)
        rows.append((reported.cpu().numpy(), batch["frozen"].numpy(),
                     batch["dockq"].numpy(), gkeys))
    score = np.concatenate([r[0] for r in rows]) if rows else np.zeros(0)
    frozen = np.concatenate([r[1] for r in rows]) if rows else np.zeros(0)
    dockq = np.concatenate([r[2] for r in rows]) if rows else np.zeros(0)
    gkeys = [k for r in rows for k in r[3]]
    return (dict(loss=tot / max(n_batch, 1), abs=parts["abs"] / max(n_batch, 1),
                 sec=parts["sec"] / max(n_batch, 1), n_sec=parts["npair"],
                 loss_form=args.loss_form),
            dict(score=score, frozen=frozen, dockq=dockq, gkeys=gkeys))


def report(tag, out):
    head = score_metrics(out["score"], out["dockq"], out["gkeys"])
    base = score_metrics(out["frozen"], out["dockq"], out["gkeys"])
    # COMPARE THE WITHIN-SEED MEANS OVER THE SAME SEEDS. A seed whose scores are all equal has no
    # Spearman, and that can happen for one arm and not the other -- so the two raw means can be
    # averages over different subsets and their difference would not be a difference at all.
    common = sorted(set(head["within_by_group"]) & set(base["within_by_group"]))
    hw = float(np.mean([head["within_by_group"][k] for k in common])) if common else float("nan")
    bw = float(np.mean([base["within_by_group"][k] for k in common])) if common else float("nan")
    print(f"  {tag:<9} {'':<6} {'pooled rho':>11} {'within rho':>11} {'sel DockQ':>10}")
    print(f"  {'':<9} {'frozen':<6} {base['spearman_pooled']:>11.4f} {bw:>11.4f} "
          f"{base['selected_dockq']:>10.4f}")
    print(f"  {'':<9} {'head':<6} {head['spearman_pooled']:>11.4f} {hw:>11.4f} "
          f"{head['selected_dockq']:>10.4f}")
    print(f"  {'':<9} {'delta':<6} {head['spearman_pooled']-base['spearman_pooled']:>+11.4f} "
          f"{hw-bw:>+11.4f} {head['selected_dockq']-base['selected_dockq']:>+10.4f}"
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
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--device", default="cpu")
    g.add_argument("--eval-chunk", type=int, default=0,
                   help="pairs per chunk for the streaming eval pool; 0 = one shot")

    g = ap.add_argument_group("experiments")
    g.add_argument("--overfit", type=int, default=0,
                   help="first experiment: fit N records with no regularisation and no holdout")
    g.add_argument("--shuffle-within-seed", action="store_true",
                   help="capacity control: permute DockQ inside each seed (training labels only)")
    g.add_argument("--holdout-frac", type=float, default=0.25)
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

    # ROUND-ROBIN BY STRUCTURE BEFORE ANY TRUNCATION. cache_files returns sorted order, so
    # --overfit 300 took 20 files that were ALL 2igf, --overfit 600 was 2igf plus 2y6s, and
    # --overfit 3000 reached 7 structures. Every ablation in the design doc uses --overfit 300,
    # which would have decided the full-scale storage format on one target with a 19-token
    # antigen. Interleaving one file per structure in turn means any prefix spans as many
    # structures as it has files, and the five size strata the probe was selected for survive
    # into the subset. --file-order sorted restores the old behaviour for reproducing anything
    # run before this fix.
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
    else:
        train_files, hold_files, hold = split_by_structure(files, struct_of, a.holdout_frac,
                                                           a.split_seed)
        comp = {}
        for st_ in hold:
            comp[split_of.get(st_, "?")] = comp.get(split_of.get(st_, "?"), 0) + 1
        print(f"SPLIT by structure: {len(train_files)} train file(s), {len(hold_files)} held-out "
              f"file(s) over {len(hold)} held-out structure(s): {' '.join(hold)}")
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
                          check_repro=a.check_repro)
    ho = SeedGroupDataset(hold_files, labels, spec, a.max_pairs, a.seed + 10_000,
                          check_repro=a.check_repro)
    mk = lambda ds, sh: torch.utils.data.DataLoader(
        ds, batch_size=a.batch_groups, shuffle=sh, num_workers=a.workers,
        collate_fn=collate_groups, drop_last=False)
    # ONE BLUEPRINT PER STRUCTURE PER BATCH on the training side; the held-out pass is a full
    # sweep in fixed order, where batch composition cannot affect anything.
    if a.distinct_structures:
        tr_sampler = DistinctStructureBatches(
            [os.path.basename(f).split("_")[0] for f in train_files], a.batch_groups, a.seed)
        tr_dl = torch.utils.data.DataLoader(
            tr, batch_sampler=tr_sampler, num_workers=a.workers, collate_fn=collate_groups)
    else:
        tr_sampler = None
        tr_dl = mk(tr, True)
    ho_dl = mk(ho, False) if len(ho) else None

    model = CorrectionHead(spec.dim, a.hidden, a.vec_dim, a.layers, a.final_hidden, a.alpha,
                           a.size_feature).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"MODEL    in_dim {spec.dim}, hidden {a.hidden}, vec {a.vec_dim}, "
          f"{n_par:,} parameters, correction zero at init")
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)

    hist, last = [], None
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        # RESHUFFLE THE BATCH COMPOSITION, not just the order. Without this the sampler builds
        # its batches once and every epoch sees the identical 8-structure groupings, which is a
        # fixed partition masquerading as a shuffle.
        if tr_sampler is not None:
            tr_sampler.set_epoch(ep)
        st, tr_out = run_epoch(model, tr_dl, opt, a, dev, train=True)
        line = (f"epoch {ep:>3}  loss {st['loss']:.5f}  abs {st['abs']:.5f}  "
                f"rank {st['rank']:.5f}  ({st['n_rank_pairs']} within-seed pairs, "
                f"{time.time()-t0:.1f}s)")
        print(line, flush=True)
        ep_rec = dict(epoch=ep, **st)
        if a.overfit:
            ep_rec["train"] = report("train", tr_out)
        elif ho_dl is not None and (ep % max(1, a.epochs // 10) == 0 or ep == a.epochs):
            _, ho_out = run_epoch(model, ho_dl, opt, a, dev, train=False)
            ep_rec["heldout"] = report("held-out", ho_out)
        hist.append(ep_rec)
        last = ep_rec

    if a.overfit:
        f0 = hist[0]["loss"]
        fN = hist[-1]["loss"]
        print(f"\nOVERFIT VERDICT: loss {f0:.5f} -> {fN:.5f} "
              f"({'reached ~0' if fN < 0.01 * max(f0, 1e-9) or fN < 1e-3 else 'did NOT reach 0'})"
              + ("   [SHUFFLED LABELS -- this is the capacity control, not a fit]"
                 if a.shuffle_within_seed else ""))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(args=vars(a), spec=spec.describe(), history=hist, final=last), fh,
                      indent=1, default=str)
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
