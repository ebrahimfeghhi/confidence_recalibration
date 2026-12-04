#!/usr/bin/env python
"""SIBLING SHARE OF ACTIVATION VARIANCE INSIDE THE SCORING MODULE, BY LAYER. REPORT ONLY.

THE QUESTION. Of the activation variance that lies WITHIN one interface, how much sits among the
15 poses of one seed rather than between seeds -- measured at each stage of the confidence head.
A share that stays high through the last block and falls only at the logits or at ipTM means the
pose information is present but unused, so retraining the end is enough. A share that falls block
by block means it is being erased earlier.

CAPTURE POINTS. Seven, and the geometry of the head decides them, not a guess:
    P0  z_pair as it enters memory_efficient_forward -- the trunk pair representation with
        z_init added, BEFORE any pose distance. Pose-independent by construction, so its share
        MUST be 0. That is the pipeline's self-test, not a result.
    P1  the input to pairformer block 0 -- i.e. after BOTH additive distance terms
        (linear_no_bias_d on the one-hot and linear_no_bias_d_wo_onehot on the raw distance).
        There is exactly ONE injection site and these two terms are both at it, so one point
        after them is the whole injection.
    P2..P5  the z output of each of the four blocks.
    P6  the predicted error logits.

WHY HOOKS AND NOT AN EDIT. PairformerStack.forward returns only its FINAL z, so the per-block
outputs are not otherwise reachable. The four blocks are an nn.ModuleList and _prep_blocks wraps
each in a partial around the module itself, so a forward hook on the module still fires. Nothing
in the model is modified: hooks are registered, used, and removed.

MEMORY. Activations are never stored. Per capture point we keep, in float64 and shaped
(n_pairs, n_channels): the running sum and sum of squares over the 15 poses of the CURRENT seed,
plus running sums of the seed means. Scalars go to disk.

THE DECOMPOSITION, and why the identity is asserted. With x[s, p, e]:
    m[s, e]    = mean over the 15 poses of seed s
    g[e]       = mean over the 15 seeds of m
    SS_within  = sum over s, p, e of (x - m)^2
    SS_between = 15 * sum over s, e of (m - g)^2
    SS_total   = sum over s, p, e of (x - g)^2
and SS_within + SS_between == SS_total identically for balanced cells. The script asserts it
rather than trusting it -- if it fails the accumulation is wrong and every share is meaningless.
Per-pose sums of squares are turned into within-seed sums of squares by
sum (x-m)^2 = sumsq - n*m^2, which is why only two running arrays per seed are needed.

NOTHING IS TRAINED, CHANGED OR DELETED. Reads caches, writes one new directory.
"""
import argparse
import collections
import csv
import json
import os
import random
import sys
import glob
import time

import numpy as np

# SET BEFORE protenix IS IMPORTED, not at the call site: build_model refuses to run without it,
# and the reason it refuses is that the coordinates come out silently NaN -- which would make
# every share in this report a number computed from nothing. Spelled the way the evaluation
# paths spell it (insample_eval.py, train_eval_metrics.py, eval_fawgtu_bundles.py).
os.environ.setdefault("LAYERNORM_TYPE", "openfold")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
sys.path.insert(0, os.path.join(ROOT, "phases"))

def roots_of(fold):
    """--fold is a comma-separated LIST of roots. Split it ONCE, here, and nowhere else."""
    return [x.strip() for x in str(fold).split(",") if x.strip()]


def extra_dirs_for(a, root):
    """-> ['<root>/<subdir>:<base>', ...] for the extra candidate batches under ONE root."""
    out = []
    for item in [x.strip() for x in a.extra_rel.split(",") if x.strip()]:
        sub, _, base = item.rpartition(":")
        if not sub or not base.isdigit():
            raise SystemExit(f"STOP: --extra-rel entry {item!r} is not <subdir>:<base>")
        out.append(f"{os.path.join(root, sub)}:{base}")
    return out


def resolve_root(fold, *parts, what="path"):
    """-> the single --fold ROOT under which `<root>/<parts...>` exists.

    For helpers that take a root and do their own joining -- cross_trunk_iptm.pose_bank is one,
    and it is shared proven code that must not be edited to learn about comma lists. They get one
    real root instead. This is the THIRD site where a comma-separated fold was joined blindly
    (trunk path, pose directory, and pose_bank's own two joins), which is why resolution now has
    exactly these two entry points and the preflight exercises both.
    """
    hits = [root for root in roots_of(fold) if os.path.exists(os.path.join(root, *parts))]
    if len(hits) != 1:
        raise SystemExit(f"STOP: {os.path.join(*parts)} exists under {len(hits)} of the --fold "
                         f"roots {roots_of(fold)}: {hits}. {what} must come from exactly one.")
    return hits[0]


def resolve_one(fold, *parts, what="path"):
    """-> the single existing path `<root>/<parts...>` across every --fold root.

    os.path.join(fold, ...) on a comma-separated fold builds ONE bogus path with the
    subdirectory glued to the last root ("A,B/trunks/...") and the unit reads as missing. That
    is a bug this project already fixed in the evaluator, and it reappeared here in the trunk
    path after being fixed in the pose path -- which is why both now go through this function and
    the preflight uses it too. Zero matches and more than one distinct match are both errors.
    """
    hits = []
    for root in roots_of(fold):
        cand = os.path.join(root, *parts)
        if os.path.exists(cand):
            hits.append(os.path.realpath(cand))
    hits = list(dict.fromkeys(hits))
    if len(hits) != 1:
        raise SystemExit(f"STOP: {what} {os.path.join(*parts)} resolves to {len(hits)} "
                         f"path(s) across the --fold roots {roots_of(fold)}: {hits}")
    return hits[0]


# PD AND PH SIT BEFORE THE INJECTION LAYER, and they are what separate a weak layer from a weak
# encoding. The injection is z_pair += linear_no_bias_d(one_hot(distance)) +
# linear_no_bias_d_wo_onehot(distance), so the layer sees exactly two things:
#   PD  the RAW pairwise distance, distance_pred.unsqueeze(-1). This is the pose information
#       actually available to the injection, before anything discards any of it.
#   PH  the ONE-HOT BINNED distance. Siblings differing by a couple of angstroms can fall in the
#       same bin, so this is where binning would erase the difference.
# Read with P1 (after both layers) the three answer the question directly: a high share at PD
# that is already low at PH means the binning destroys it; high at PH but low at P1 means the
# linear layer dilutes it.
CAPS = ["P0", "PD", "PH", "P1", "P2", "P3", "P4", "P5", "P6"]


def pick_interfaces(a):
    """-> (chosen, skip_counts). One interface per complex, by a fixed seed, no score read."""
    import pandas as pd
    coh = pd.read_csv(a.cohort, usecols=["interface"], compression="gzip")
    ifaces = sorted(coh.interface.unique())
    surv = {r["pdb"]: r for r in json.load(open(a.survey))}
    # THE SECOND SCREEN, and it is what makes the static pair EXACT rather than inferred here.
    # With no identical copies the pair cannot differ between poses of a complex, so reading it
    # from the one-row table is not an assumption about the poses -- there is nothing for them to
    # disagree about. Record agreement alone would not give that: it is verified on poses 0-4
    # only, because poses 100-109 have no records yet.
    ident = json.load(open(a.identity_screen))
    by_pdb = collections.defaultdict(list)
    for i in ifaces:
        by_pdb[i.split("_")[0].lower()].append(i)
    skip = collections.Counter()
    ok = []
    for pdb, lst in sorted(by_pdb.items()):
        r = surv.get(pdb)
        if r is None:
            skip["never_surveyed"] += 1
            continue
        # THE STRICTER SCREEN. Chemical identity is the CAUSE of the ambiguity but not the test
        # for it: 7sk4 and 7sk8 carry no identical copies (worst identity 0.435 / 0.484) and
        # their per-pose records still disagree with the one-row table. The test is whether the
        # records agree everywhere, which subsumes the identity case and catches the others.
        if r["disagree_cands"] or r["disagree_ifaces"]:
            skip["records_disagree"] += 1
            continue
        if r["varying_units"]:
            skip["pair_varies_between_poses"] += 1
            continue
        iv = ident.get(pdb)
        if iv is None:
            skip["identity_unscreened"] += 1
            continue
        if iv["verdict"] != "clean":
            skip["has_identical_copies"] += 1
            continue
        ok.append(sorted(lst)[0])          # one interface per complex, lowest id, no score read
    rng = random.Random(a.pick_seed)
    chosen = sorted(rng.sample(ok, min(a.n_iface, len(ok))))
    return chosen, dict(skip), len(ok)


def stored_iptm_table(path):
    """-> {(iface, seed, sample): iptm} from the canonical results table.

    NOT from any cache that was itself sliced by the chain pair under question -- a gate that
    compares a recomputation against a value computed the same possibly-wrong way passes
    regardless, which is the opposite of a gate.
    """
    out = {}
    import pandas as pd
    d = pd.read_csv(path)
    for r in d.itertuples():
        out[(r.iface, int(r.seed), int(r.sample))] = float(r.iptm)
    return out


class Acc:
    """Running sums for ONE capture point of ONE interface, shaped (n_pairs, n_channels)."""

    def __init__(self):
        self.seed_sum = self.seed_sq = None      # over the poses of the current seed
        self.M1 = self.M2 = None                 # over seed means
        self.W = None                            # within-seed SS, PER ENTRY (needed per channel)
        self.T2 = 0.0                            # total sum of squares of every x
        self.n_seed = 0
        self.n_pose_in_seed = 0
        self.shape = None

    def add_pose(self, v):
        if self.seed_sum is None:
            self.shape = v.shape
            self.seed_sum = np.zeros(v.shape, np.float64)
            self.seed_sq = np.zeros(v.shape, np.float64)
            self.M1 = np.zeros(v.shape, np.float64)
            self.M2 = np.zeros(v.shape, np.float64)
            self.W = np.zeros(v.shape, np.float64)
        elif v.shape != self.shape:
            raise SystemExit(f"STOP: entry shape changed within one interface: {self.shape} "
                             f"-> {v.shape}. The chain pair must be identical for every pose.")
        self.seed_sum += v
        self.seed_sq += v * v
        self.T2 += float((v * v).sum())
        self.n_pose_in_seed += 1

    def close_seed(self):
        n = self.n_pose_in_seed
        if n == 0:
            raise SystemExit("STOP: close_seed with no poses accumulated.")
        m = self.seed_sum / n
        # within-seed SS per entry, from the sum of squares and the mean:
        #   sum_p (x - m)^2 == sumsq - n * m^2
        # which is why only two running arrays per seed are needed and no pose is ever stored.
        self.W += self.seed_sq - n * m * m
        self.M1 += m
        self.M2 += m * m
        self.n_seed += 1
        self.seed_sum[:] = 0.0
        self.seed_sq[:] = 0.0
        self.n_pose_in_seed = 0
        return m

    def finish(self, n_pose_per_seed):
        S = self.n_seed
        g = self.M1 / S
        ss_within = float(self.W.sum())
        ss_between = n_pose_per_seed * float((self.M2 - S * g * g).sum())
        ss_total = self.T2 - (S * n_pose_per_seed) * float((g * g).sum())
        tot = ss_within + ss_between
        share = ss_within / tot if tot > 0 else float("nan")
        return ss_within, ss_between, ss_total, share, g

    def channel_median(self, n_pose_per_seed):
        """Median over channels of the per-channel share.

        The pooled share is a ratio of sums over every entry, so a handful of channels with a
        large scale can carry it on their own. This recomputes the same ratio inside each
        channel and takes the median, which no single channel can move.
        """
        S = self.n_seed
        g = self.M1 / S
        w_ch = self.W.sum(axis=0)
        b_ch = n_pose_per_seed * (self.M2 - S * g * g).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            v = w_ch / (w_ch + b_ch)
        return float(np.nanmedian(v))


def cross_entries(z, rows, cols):
    """-> (n_pairs, n_channels) float64, the cross-interface block in BOTH directions.

    z arrives as [..., N_token, N_token, C]; leading singleton dims are dropped rather than
    indexed, so a change in how many the head emits fails loudly instead of silently slicing
    the wrong axis.
    """
    import torch
    while z.dim() > 3:
        if z.shape[0] != 1:
            raise SystemExit(f"STOP: capture tensor has a non-singleton leading dim: {tuple(z.shape)}")
        z = z[0]
    if z.dim() != 3:
        raise SystemExit(f"STOP: capture tensor is {z.dim()}-d after squeezing: {tuple(z.shape)}")
    ab = z[rows][:, cols]          # [n_r, n_c, C]
    ba = z[cols][:, rows]          # [n_c, n_r, C]  -- NOT the transpose of ab for a learned z
    C = z.shape[-1]
    out = torch.cat([ab.reshape(-1, C), ba.reshape(-1, C)], dim=0)
    return out.detach().to(torch.float64).cpu().numpy()


def static_pair(a, iface):
    """-> (asym_i, asym_j) for `iface`, from the pools. THE one definition.

    Extracted so the CPU-only injection-input pass (pose_injection_share.py) resolves an
    interface to the same two parts the GPU pass does. A second copy of this lookup is exactly
    how the two passes would come to disagree about which parts an interface is -- the defect
    class this whole run is screened against.

    interface_chain_pairs returns (mapping, unresolved) and the mapping is keyed by PDB with a
    LIST of (iface_id, asym_i, asym_j) -- not keyed by interface id. Unpacked rather than indexed
    blindly, and an unresolved entry for this complex is a hard stop: it means the roles table
    cannot name this interface's parts at all.
    """
    import phase_k_eval as PKE
    pdb = iface.split("_")[0].lower()
    hit = []
    for pool_i, roles_i in zip([x.strip() for x in a.pool_csv.split(",") if x.strip()],
                               [x.strip() for x in a.roles.split(",") if x.strip()]):
        _map, _unres = PKE.interface_chain_pairs(pool_i, roles_i)
        if any(u.split(":")[0] == pdb for u in _unres):
            raise SystemExit(f"STOP: {pdb} has unresolved pair(s) in {roles_i}: "
                             f"{[u for u in _unres if u.split(':')[0] == pdb]}")
        hit += [(i2, j2) for ifc_, i2, j2 in _map.get(pdb, []) if ifc_ == iface]
    # ONE PAIR, FROM ONE PLACE. The same interface appearing in two pools with DIFFERENT asym
    # indices would mean the two roots disagree about which parts it is, and picking either
    # silently is the whole class of defect this run is screened against.
    uniq = sorted(set(tuple(sorted(h)) for h in hit))
    if len(uniq) != 1:
        raise SystemExit(f"STOP: {iface} resolves to {len(uniq)} distinct pair(s) {uniq} across "
                         f"the pools {a.pool_csv}; expected exactly 1")
    return hit[0]


def run_interface(a, iface, seeds, gate, model, mcfg, feat, cpu_feat, dev, BC, RC, pose_bank,
                  torch, np, record_pair):
    """-> (rows, timing). One interface: 15 seeds x 15 poses, 7 capture points, scalars out."""
    pdb = iface.split("_")[0].lower()
    asym = feat["asym_id"].reshape(-1).long()
    pair_static = static_pair(a, iface)
    # THE GATE MASKS are per (interface, unit) and pose-independent, so they are built once.
    # Same construction as pae_cache.py / rank_loss.iptm_pooled: live rows are has_frame and
    # non-ligand, and a row's targets are the cross-part tokens of this pair.
    import pae_row_weight as rw
    from protenix.model import sample_confidence as SC
    import rank_loss as RKL
    hf = feat["has_frame"].reshape(-1).bool()
    lig = (torch.zeros_like(feat["asym_id"]).scatter_add(
        0, feat["atom_to_token_idx"], feat["is_ligand"].long()) > 0).reshape(-1)
    live = hf & (~lig)
    i_, j_ = pair_static
    tokm = (asym == i_) | (asym == j_)
    arow = asym[live]
    tm = (tokm.unsqueeze(0) & (arow.unsqueeze(1) != asym.unsqueeze(0))
          & ((arow == i_) | (arow == j_)).unsqueeze(1))
    npt = int(tokm.sum())
    accs = {c: Acc() for c in CAPS}
    cap = {}
    blocks = model.confidence_head.pairformer_stack.blocks
    if len(blocks) != 4:
        raise SystemExit(f"STOP: expected 4 blocks, found {len(blocks)}. The capture points "
                         f"P2..P5 are defined as one per block.")
    handles = []

    def mk_post(name):
        def h(_m, _i, o):
            cap[name] = o[1] if isinstance(o, (tuple, list)) else o
        return h

    def pre0(_m, i):
        # THE INPUT to block 0 is P1: z after BOTH additive distance terms. forward-pre, because
        # the two terms are added outside the stack and no module output equals their sum.
        cap["P1"] = i[1] if len(i) > 1 else i[0]

    def mk_pre_in(name):
        def h(_m, i):
            cap[name] = i[0]
        return h

    # THE TWO INJECTION INPUTS. Hooked on the layers themselves rather than recomputed here: a
    # second cdist and a second one_hot in this file could drift from the model's own binning
    # (lower_bins/upper_bins live on the head) and would then measure a different encoding than
    # the one the model actually uses.
    ch_inj = model.confidence_head
    for attr, nm in (("linear_no_bias_d", "PH"), ("linear_no_bias_d_wo_onehot", "PD")):
        mod = getattr(ch_inj, attr, None)
        if mod is None:
            raise SystemExit(f"STOP: confidence_head has no {attr}; {nm} is defined as that "
                             f"layer's input and cannot be captured without it.")
        handles.append(mod.register_forward_pre_hook(mk_pre_in(nm)))

    handles.append(blocks[0].register_forward_pre_hook(pre0))
    for k in range(4):
        handles.append(blocks[k].register_forward_hook(mk_post(f"P{k + 2}")))

    # P0 is the z_pair ARGUMENT of memory_efficient_forward, which is the only place the
    # pre-injection representation exists as a tensor. Wrapped, not edited; restored in finally.
    ch = model.confidence_head
    orig = ch.memory_efficient_forward

    def wrapped(*args, **kw):
        z = kw.get("z_pair")
        if z is None:
            raise SystemExit("STOP: memory_efficient_forward called positionally; P0 cannot be "
                             "captured by keyword. Pin the call site.")
        cap["P0"] = z
        return orig(*args, **kw)

    ch.memory_efficient_forward = wrapped
    t0 = time.time()
    n_pose_per_seed, gate_fail = None, []
    try:
        for sd in seeds:
            up = resolve_one(a.fold, "trunks", pdb, f"free_{sd}.npz", what="trunk")
            host = RC.read_unit_host(up, memmap=1)
            fh_, s_inputs, s_trunk, zt, _poses, _nc = RC.unit_from_host(host, dev)
            BC.check_alignment({k: (v.detach().cpu() if torch.is_tensor(v) else v)
                                for k, v in fh_.items()}, cpu_feat, pdb)
            # ONE ROOT, not the comma list: pose_bank joins the root itself.
            _rt = resolve_root(a.fold, "trunks", pdb, f"free_{sd}.npz", what="pose bank root")
            bank = pose_bank(_rt, pdb, sd, extra_dirs_for(a, _rt))
            pids = sorted(bank)
            if not pids:
                raise SystemExit(f"STOP: {pdb} seed {sd} yielded an EMPTY pose bank. The trunk "
                                 f"resolved but holds no coordinates and --extra "
                                 f"{a.extra} added none.")
            if n_pose_per_seed is None:
                n_pose_per_seed = len(pids)
            elif len(pids) != n_pose_per_seed:
                raise SystemExit(f"STOP: {pdb} seed {sd} has {len(pids)} poses, an earlier seed "
                                 f"had {n_pose_per_seed}. The decomposition needs balanced cells.")
            for pid in pids:
                # THE PAIR COMES FROM THIS POSE'S OWN RECORD and is asserted against the
                # one-row table. The screen already guarantees they agree, so a failure here
                # means the screen is wrong, which is worth stopping for.
                # THE PAIR. Every interface in this run has no identical copies, so no pose
                # CAN name a different pair and the one-row table is exact rather than assumed.
                # Where a record happens to exist (poses 0-4) it is still checked against the
                # table, because a disagreement would mean the screen is wrong -- but a MISSING
                # record is not a failure here: poses 100-109 have none yet, and recovering them
                # is a separate job that this run does not depend on.
                pr = record_pair(pdb, iface, sd, pid, required=False)
                if pr is not None and tuple(sorted(pr)) != tuple(sorted(pair_static)):
                    raise SystemExit(f"STOP: {iface} seed {sd} pose {pid}: record names pair "
                                     f"{pr} but the table names {pair_static}, on an interface "
                                     f"screened as having no identical copies. The screen is "
                                     f"wrong, which is worth stopping for.")
                pr = pair_static
                rows = torch.nonzero(asym == pr[0]).reshape(-1)
                cols = torch.nonzero(asym == pr[1]).reshape(-1)
                x = torch.as_tensor(np.asarray(bank[pid])[None], dtype=torch.float32, device=dev)
                cap.clear()
                with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _pl, pae, _pd, _rs = model.run_confidence_head(
                        input_feature_dict=feat, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=zt,
                        pair_mask=None, x_pred_coords=x,
                        triangle_multiplicative=mcfg.triangle_multiplicative,
                        triangle_attention=mcfg.triangle_attention,
                        inplace_safe=False, chunk_size=None)
                cap["P6"] = pae
                miss = [c for c in CAPS if c not in cap]
                if miss:
                    raise SystemExit(f"STOP: capture point(s) {miss} never fired. The hooks are "
                                     f"not on the path the forward actually takes.")
                # THE GATE, per pose, before anything is accumulated from it.
                got = recompute_iptm(pae, feat, asym, pr, mcfg, torch, RKL, SC,
                                     rw, live, tm, npt)
                want = gate.get((iface, int(sd), int(pid)))
                if want is None:
                    raise SystemExit(f"STOP: no stored ipTM for {iface} seed {sd} pose {pid}; "
                                     f"the gate cannot be evaluated and must not be skipped.")
                if abs(got - want) > a.iptm_tol:
                    gate_fail.append((iface, int(sd), int(pid), got, want, abs(got - want)))
                    raise SystemExit(
                        f"STOP: ipTM gate failed for {iface} seed {sd} pose {pid}: recomputed "
                        f"{got:.6f} against stored {want:.6f}, |diff| {abs(got-want):.6f} > "
                        f"{a.iptm_tol}. Not continuing to the other interfaces.")
                for c in CAPS:
                    accs[c].add_pose(cross_entries(cap[c], rows, cols))
            for c in CAPS:
                accs[c].close_seed()
            del host, s_inputs, s_trunk, zt
            torch.cuda.empty_cache()
    finally:
        ch.memory_efficient_forward = orig
        for h in handles:
            h.remove()
    dt = time.time() - t0
    out = []
    for c in CAPS:
        w, b, tot, share, g = accs[c].finish(n_pose_per_seed)
        # THE IDENTITY IS ASSERTED, not assumed.
        if abs(w + b - tot) > 1e-6 * max(abs(tot), 1.0):
            raise SystemExit(f"STOP: {iface} {c}: SS_within + SS_between = {w + b:.6e} but "
                             f"SS_total = {tot:.6e}. The accumulation is wrong.")
        med_ch = accs[c].channel_median(n_pose_per_seed)
        out.append(dict(interface=iface, capture=c, ss_within=w, ss_between=b, ss_total=tot,
                        share=share, per_channel_median_share=med_ch,
                        n_entries=int(np.prod(accs[c].shape)),
                        n_pairs=int(accs[c].shape[0]), n_channels=int(accs[c].shape[1]),
                        n_seeds=accs[c].n_seed, n_poses_per_seed=n_pose_per_seed,
                        n_residue_rows=int(len(rows)), n_residue_cols=int(len(cols))))
    return out, dt


def recompute_iptm(pae, feat, asym, pr, mcfg, torch, RKL, SC, rw, live, tm, npt):
    """-> ipTM for this pose and pair, by the SAME arithmetic every stored ipTM came through.

    row_t then max over kept rows; pae_row_weight.row_t is pinned against the vendor's own
    calculate_iptm by run_logging/test_pae_row_weight.py, so this reproduces the score rather
    than approximating it. Not re-derived here: a second spelling of the arithmetic would make
    the gate test this script instead of the forward pass.
    """
    bp = SC.get_bin_params(mcfg.loss.pae)
    lg = pae.detach().float()
    one = (lg[0:1] if lg.dim() == 4 else lg[0][0:1])
    t, cnt = rw.row_t(one, live, tm, n_pair_tokens=npt,
                      min_bin=bp["min_bin"], max_bin=bp["max_bin"])
    if t is None:
        raise SystemExit("STOP: row_t returned None; live is empty, so the masks are wrong.")
    tt = t.reshape(-1).float()
    keep = cnt.reshape(-1) > 0
    if not bool(keep.any()):
        raise SystemExit("STOP: no kept rows, so no ipTM exists to gate against.")
    return float(tt[keep].max())



def preflight(a, chosen):
    """Resolve EVERY input the run needs, for all interfaces, on CPU, with no model and no card.

    WHY THIS EXISTS. Each of the first seven attempts at this run died on a lookup -- a prep
    index without the complex, a pool without the interface, a pose directory under the other
    root -- and each cost a model build plus however many forward passes came before it. Every
    one of those failures is answerable without a card. So they are all answered here, and ALL
    of them are reported rather than the first, because fixing them one per launch is what made
    this slow.
    """
    import pandas as pd
    import phase_k_eval as PKE
    coh = pd.read_csv(a.cohort, compression="gzip",
                      usecols=["interface", "seed", "pose", "dockq", "iptm"])
    coh = coh[coh.interface.isin(chosen)]
    gate = {(r.interface, int(r.seed), int(r.pose)): float(r.iptm) for r in coh.itertuples()}
    pools = [x.strip() for x in a.pool_csv.split(",") if x.strip()]
    roles = [x.strip() for x in a.roles.split(",") if x.strip()]
    roots = roots_of(a.fold)
    if len(pools) != len(roles):
        return [f"--pool-csv names {len(pools)} file(s) but --roles names {len(roles)}; "
                f"they are paired positionally"]
    PREP = [("training/prep/all857_indices.csv",),
            ("training/prep/job_indices.csv",),
            ("validation/prep/val83_indices.csv",),
            ("validation/prep/job_indices.csv",)]
    idx = {}
    for (ind,) in PREP:
        idx[ind] = (set(pd.read_csv(ind)["pdb_id"].astype(str).str.lower())
                    if os.path.exists(ind) else set())
    pairmaps = []
    for pool_i, roles_i in zip(pools, roles):
        pairmaps.append(PKE.interface_chain_pairs(pool_i, roles_i))
    import glob as _g
    bad = []
    for iface in chosen:
        pdb = iface.split("_")[0].lower()
        if not [i for i, v in idx.items() if pdb in v]:
            bad.append(f"{iface}: in no prep index")
        hit = []
        for (m, _u) in pairmaps:
            hit += [(i2, j2) for ifc_, i2, j2 in m.get(pdb, []) if ifc_ == iface]
        uniq = sorted(set(tuple(sorted(h)) for h in hit))
        if len(uniq) != 1:
            bad.append(f"{iface}: resolves to {len(uniq)} distinct pair(s) {uniq} across the pools")
        seeds = sorted(coh[coh.interface == iface].seed.unique().tolist())
        if len(seeds) != 15:
            bad.append(f"{iface}: cohort gives {len(seeds)} blueprint(s), expected 15")
        for sd in seeds:
            dirs = []
            for root in roots:
                dirs += sorted(_g.glob(os.path.join(root, "poses", pdb, f"{int(sd)}-*")))
            dirs = list(dict.fromkeys(os.path.realpath(d) for d in dirs))
            if len(dirs) != 1:
                bad.append(f"{iface} seed {sd}: {len(dirs)} pose dir(s) across roots")
            try:
                resolve_one(a.fold, "trunks", pdb, f"free_{int(sd)}.npz", what="trunk")
            except SystemExit as e:
                bad.append(f"{iface} seed {sd}: {e}")
            poses = sorted(coh[(coh.interface == iface) & (coh.seed == sd)]["pose"].unique())
            if len(poses) != 15:
                bad.append(f"{iface} seed {sd}: cohort gives {len(poses)} candidate(s), want 15")
            # THE COORDINATES THEMSELVES, not just the paths. A resolvable trunk that yields an
            # empty bank is what killed the eighth launch, and it is answerable here for free.
            try:
                from cross_trunk_iptm import pose_bank as _pb
                rt = resolve_root(a.fold, "trunks", pdb, f"free_{int(sd)}.npz", what="bank root")
                have = sorted(_pb(rt, pdb, int(sd), extra_dirs_for(a, rt)))
                if len(have) != 15:
                    bad.append(f"{iface} seed {sd}: pose bank holds {len(have)} candidate(s) "
                               f"{have[:4]}..., want 15")
                else:
                    gone = [pp for pp in poses if int(pp) not in have]
                    if gone:
                        bad.append(f"{iface} seed {sd}: bank lacks scored candidate(s) {gone}")
            except SystemExit as e:
                bad.append(f"{iface} seed {sd}: {e}")
            miss = [pp for pp in poses if (iface, int(sd), int(pp)) not in gate]
            if miss:
                bad.append(f"{iface} seed {sd}: no stored score for candidate(s) {miss}")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", default="training/fold")
    ap.add_argument("--cohort",
                    default=os.path.join(os.path.dirname(ROOT), "paper_v2",
                                         "controlled_grid_15x15_free15.csv.gz"))
    ap.add_argument("--identity-screen", default="",
                    help="identity_screen_440.json: per complex, whether a scored part has a "
                         "chemically identical twin. Required, not optional -- it is the "
                         "condition under which the static pair is exact for every pose.")
    ap.add_argument("--survey", default="",
                    help="pair_source_survey.json -- the per-complex record-agreement survey")
    ap.add_argument("--results", default="", help="canonical results table for the ipTM gate")
    ap.add_argument("--pool-csv",
                    default=f"{ROOT}/training/fold/pool.csv,{ROOT}/validation/fold/pool.csv",
                    help="comma-separated, one per --fold root. The cohort spans both folds, so "
                         "a single pool cannot name every interface: 29tj and 7r58 are only in "
                         "the validation pool.")
    ap.add_argument("--roles",
                    default=f"{ROOT}/training/fold/chain_roles_all.csv,"
                            f"{ROOT}/validation/fold/chain_roles_all83.csv",
                    help="comma-separated, paired positionally with --pool-csv.")
    ap.add_argument("--indices", default=f"{ROOT}/training/prep/all857_indices.csv")
    ap.add_argument("--bio-dir", default=f"{ROOT}/training/prep/job_bioassembly")
    ap.add_argument("--mmcif-dir", default=f"{ROOT}/training/prep/job_cifs")
    ap.add_argument("--msa-root", default=f"{ROOT}/building_msa/work/mmcif_msa")
    ap.add_argument("--seq-index",
                    default=f"{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json")
    ap.add_argument("--crop-size", type=int, default=3400,
                    help="3400 IS THE UNCROPPED SETTING in this pipeline, and is copied from "
                         "pae_cache.py and cross_blueprint_grid.py rather than chosen: it is a "
                         "ceiling on the dataset's token budget, and the largest example in the "
                         "cohort is 1,193 positions, so nothing is ever trimmed. Passing 0 does "
                         "not mean uncropped, it breaks the dataset build. The run asserts the "
                         "margin below so this cannot rot if a bigger example is added.")
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    # THE EXTRA CANDIDATE BATCHES. Directory names and base offsets are copied from
    # pae_cache.py's --extra default, which is the spelling that produced the cached tables; the
    # default here was empty, which is why every unit yielded only its 5 original candidates.
    # They are RELATIVE to the root the unit's trunk resolved to, not absolute: both folds carry
    # a poses_extra and a poses_extra2, and passing all four would let a complex present in both
    # have its candidates 100-104 silently overwritten by the other fold's copy, since the reader
    # keys on sample id and last writer wins. One root per unit removes the ambiguity instead of
    # detecting it.
    ap.add_argument("--extra-rel", default="poses_extra:100,poses_extra2:105",
                    help="comma-separated <subdir>:<base> pairs, resolved under the unit's own "
                         "--fold root.")
    ap.add_argument("--n-iface", type=int, default=50)
    ap.add_argument("--pick-seed", type=int, default=0)
    ap.add_argument("--iptm-tol", type=float, default=1e-4)
    ap.add_argument("--out-dir", default="analysis/layer_sibling_share")
    ap.add_argument("--limit", type=int, default=0, help="stop after N interfaces (1 = the probe)")
    ap.add_argument("--claim-dir", default="",
                    help="enable multi-worker mode: each interface is claimed with an exclusive "
                         "create in this directory, so several workers on different cards share "
                         "one list without running the same interface twice. Each worker writes "
                         "<out-dir>/rows/<interface>.csv and the report is their concatenation.")
    ap.add_argument("--merge-only", action="store_true",
                    help="rebuild the single report from the per-interface CSVs and exit. No "
                         "model, no card, no selection -- safe to run while workers are live.")
    ap.add_argument("--preflight-only", action="store_true",
                    help="run every CPU-resolvable check for all interfaces and stop. This is "
                         "the cheap way to find the lookup errors that otherwise surface one "
                         "per card launch.")
    ap.add_argument("--dry", action="store_true", help="selection and gate plan only, no card")
    a = ap.parse_args()
    os.chdir(ROOT)

    if not a.merge_only:
        missing = [f"--{n}" for n, v in (("identity-screen", a.identity_screen),
                                         ("survey", a.survey), ("results", a.results)) if not v]
        if missing:
            raise SystemExit(f"STOP: {', '.join(missing)} required for a run (not for "
                             f"--merge-only)")
    if a.merge_only:
        # MERGE WITHOUT A CARD. The per-interface CSVs are written as each interface finishes, so
        # the report can be rebuilt from whatever is done at any moment -- which is what lets a
        # watcher publish partial results while both workers are still running. No model is
        # built and no GPU is touched on this path.
        nf, out = merge_rows(a.out_dir, a.cohort)
        print(f"merged {nf} interface file(s) -> {out or '(nothing yet)'}")
        return
    chosen, skip, pool_n = pick_interfaces(a)
    print(f"eligible interfaces (one per clean complex): {pool_n}")
    print(f"skipped complexes: {skip}")
    print(f"chosen {len(chosen)} by pick-seed {a.pick_seed}: {chosen[:6]} ...")
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "selection.json"), "w") as fh:
        json.dump(dict(chosen=chosen, skipped=skip, eligible=pool_n,
                       pick_seed=a.pick_seed, cohort=a.cohort, survey=a.survey), fh, indent=1)
    if a.dry:
        print("--dry: selection written, nothing else run")
        return

    # EVERY LOOKUP CHECKED BEFORE THE CARD IS TOUCHED. All failures at once, not the first.
    probs = preflight(a, chosen)
    if probs:
        print(f"\nPREFLIGHT FAILED: {len(probs)} problem(s)")
        for x in probs[:40]:
            print(f"  {x}")
        if len(probs) > 40:
            print(f"  ... and {len(probs) - 40} more")
        raise SystemExit("STOP: nothing launched. Fix these, then rerun.")
    print(f"preflight clean: {len(chosen)} interface(s), every prep index, pool, pose "
          f"directory, trunk and stored score resolved", flush=True)
    if a.preflight_only:
        return

    import pandas as pd
    coh = pd.read_csv(a.cohort, compression="gzip",
                      usecols=["interface", "seed", "pose", "dockq", "iptm"])
    gate = {(r.interface, int(r.seed), int(r.pose)): float(r.iptm) for r in coh.itertuples()}
    seeds_of = {i: sorted(g.seed.unique().tolist())
                for i, g in coh[coh.interface.isin(chosen)].groupby("interface")}

    import torch
    import phase_j_build_cache as BC
    import phase_j_dataset as DS
    import phase_j_rescore_cache as RC
    import phase_k_eval as PKE
    from protenix.data.pipeline.dataset import get_datasets
    from protenix.model.protenix import update_input_feature_dict
    from cross_trunk_iptm import pose_bank

    dev = torch.device("cuda")
    err = os.path.join(ROOT, "training", "prep", "dataset_errors")
    os.makedirs(err, exist_ok=True)

    # ONE DATASET PER PREP TRIPLE, BUILT ON DEMAND. The cohort spans both folds: 29tj and 7r58
    # are in the validation index with their OWN bioassembly and cif directories, and are absent
    # from the training index entirely. A single dataset therefore cannot featurise the cohort,
    # and excluding those complexes would mean selecting on which fold a complex landed in. The
    # triples are copied from build_overfit20_cache15.PREP_CANDIDATES rather than retyped, which
    # is the list this project already settled on for exactly this problem.
    PREP = [
        ("training/prep/all857_indices.csv", "training/prep/job_bioassembly",
         "training/prep/job_cifs"),
        ("training/prep/job_indices.csv", "training/prep/job_bioassembly",
         "training/prep/job_cifs"),
        ("validation/prep/val83_indices.csv", "validation/prep/job_bioassembly",
         "validation/prep/job_cifs"),
        ("validation/prep/job_indices.csv", "validation/prep/job_bioassembly",
         "validation/prep/job_cifs"),
    ]
    _built, _idx_pdbs = {}, {}

    def prep_for(pdb):
        """-> (dataset, lookup) for the ONE prep triple whose index carries this complex.

        More than one match is a hard stop, not a first-match: two triples can disagree about a
        complex's bioassembly, and silently taking the first is how a run ends up featurising
        one structure while scoring another.
        """
        for k, (ind, bio, cif) in enumerate(PREP):
            if k not in _idx_pdbs:
                import pandas as _pd
                _idx_pdbs[k] = (set(_pd.read_csv(ind)["pdb_id"].astype(str).str.lower())
                                if os.path.exists(ind) else set())
        hits = [k for k in range(len(PREP)) if pdb in _idx_pdbs[k]]
        if not hits:
            raise SystemExit(f"STOP: {pdb} is in no prep index: {[t[0] for t in PREP]}")
        if len(hits) > 1:
            same = {(PREP[k][1], PREP[k][2]) for k in hits}
            if len(same) > 1:
                raise SystemExit(
                    f"STOP: {pdb} is in {len(hits)} prep indices with DIFFERENT bioassembly/cif "
                    f"roots: {[PREP[k] for k in hits]}. Which one featurises it changes the "
                    f"structure, so this must be named rather than guessed.")
        k = hits[0]
        if k not in _built:
            ind, bio, cif = PREP[k]
            cfg = DS.build_configs(a.crop_size, ind, bio, cif, a.msa_root,
                                   a.seq_index, a.msa_root)
            ds, _ = get_datasets(cfg, err)
            _built[k] = (ds, BC.merged_lookup(ds))
            print(f"  dataset built for {ind}", flush=True)
        return _built[k]

    model, mcfg = RC.build_model(a.ckpt_dir, a.model_name, dev)
    model.eval()
    print(f"model up, eval mode, crop_size={a.crop_size}", flush=True)

    refs_cache = {}

    def pose_dir(pdb, seed):
        """The pose directory of (pdb, seed), searched across ALL --fold roots.

        --fold is a comma-separated LIST. A complex can sit under the validation root while the
        rest of the cohort sits under the training one -- 7r58's seeds are numbered 400xxx and it
        has no directory under the training root at all. Joining the subdirectory onto the whole
        comma string builds one bogus path and every unit reads as missing, which is the bug
        this project already fixed once in the evaluator; so the roots are walked, and resolving
        to more than one distinct directory is a hard stop rather than a silent first-match.
        """
        import glob as _g
        hits = []
        for root in roots_of(a.fold):
            hits += sorted(_g.glob(os.path.join(root, "poses", pdb, f"{int(seed)}-*")))
        hits = list(dict.fromkeys(os.path.realpath(h) for h in hits))
        if len(hits) != 1:
            raise SystemExit(
                f"STOP: {pdb}/{seed} resolves to {len(hits)} pose directory(ies) across the "
                f"--fold roots {roots_of(a.fold)}: {hits}. One unit must come from one root.")
        return hits[0]

    def record_pair(pdb, iface, seed, samp, required=True):
        """-> the pair from THIS pose's own record, or None when no record exists.

        Authoritative where it exists. `required=False` returns None for a pose that has no
        record rather than stopping, which is correct ONLY because every interface in this run
        is screened as having no identical copies -- see the call site.
        """
        if pdb not in refs_cache:
            acc = []
            for pool_i in [x.strip() for x in a.pool_csv.split(",") if x.strip()]:
                acc += PKE.pool_ref_pairs(pool_i).get(pdb, [])
            if not acc:
                raise SystemExit(f"STOP: {pdb} is in none of the pools {a.pool_csv}")
            refs_cache[pdb] = acc
        got, why = PKE.ost_chain_pairs(pose_dir(pdb, seed), pdb, int(samp), refs_cache[pdb])
        if got is None:
            if required:
                raise SystemExit(f"STOP: {pdb} {iface} pose {samp} has no usable record ({why})")
            return None
        for ifc_, i2, j2 in got:
            if ifc_ == iface:
                return (int(i2), int(j2))
        if required:
            raise SystemExit(f"STOP: {iface} absent from {pdb} pose {samp}'s record")
        return None

    rows, cur_pdb, feat, cpu_feat = [], None, None, None
    todo = chosen[:a.limit] if a.limit else chosen
    for n, iface in enumerate(todo, 1):
        if a.claim_dir and not claim(a.claim_dir, iface):
            continue
        pdb = iface.split("_")[0].lower()
        if pdb != cur_pdb:
            _ds, _byp = prep_for(pdb)
            if pdb not in _byp:
                raise SystemExit(f"STOP: {pdb} is in its prep index but merged_lookup has no "
                                 f"entry for it; the dataset filtered it out.")
            f0 = _ds[_byp[pdb][0]]["input_feature_dict"]
            feat = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in f0.items()}
            feat = model.relative_position_encoding.generate_relp(feat)
            feat = update_input_feature_dict(feat)
            cpu_feat = {k: (v.detach().cpu() if torch.is_tensor(v) else v)
                        for k, v in feat.items()}
            cur_pdb = pdb
        ntok = int(feat["asym_id"].reshape(-1).shape[0])
        if ntok >= a.crop_size:
            raise SystemExit(f"STOP: {iface} has {ntok} positions against a crop ceiling of "
                             f"{a.crop_size}, so this example WOULD be trimmed and its ipTM "
                             f"would not match the stored one. Raise --crop-size.")
        r, dt = run_interface(a, iface, seeds_of[iface], gate, model, mcfg, feat, cpu_feat,
                              dev, BC, RC, pose_bank, torch, np, record_pair)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        print(f"[{n}/{len(todo)}] {iface}: {dt / 60:.1f} min, peak {peak:.1f} GiB, "
              f"P0 share {[x for x in r if x['capture'] == 'P0'][0]['share']:.3e}", flush=True)
        p0 = [x for x in r if x["capture"] == "P0"][0]["share"]
        # P0 IS THE PIPELINE'S SELF-TEST, not a result. The trunk representation is identical
        # across siblings, so its sibling share is zero by construction. Anything else means the
        # capture is wired wrong, and the remaining interfaces would measure the same error.
        if not (abs(p0) < 1e-9 or np.isnan(p0)):
            write_rows(a, rows + r)
            raise SystemExit(f"STOP: {iface} P0 share is {p0:.6e}, not 0. The pre-injection "
                             f"representation cannot vary between siblings, so the capture is "
                             f"wired wrong. Not continuing to the other interfaces.")
        rows += r
        if a.claim_dir:
            write_iface_rows(a, iface, r)
        else:
            write_rows(a, rows)
    if a.claim_dir:
        nf, out = merge_rows(a.out_dir, a.cohort)
        print(f"this worker ran {len(rows) // len(CAPS)} interface(s); "
              f"{nf} of {len(todo)} present in {out}")
    else:
        print(f"done: {len(todo)} interface(s) -> {a.out_dir}")


def claim(claim_dir, iface):
    """-> True if THIS process won the right to run `iface`, False if another holds it.

    O_CREAT|O_EXCL is the whole mechanism: on a local filesystem the create either succeeds or
    raises FileExistsError, and exactly one of several workers can succeed. No lock file, no
    polling, no coordinator -- a worker that crashes leaves its claim behind, which is reported
    by --list-stale rather than silently reclaimed, because reclaiming a claim whose owner is
    still alive would run one interface twice and double-count it in the merge.
    """
    os.makedirs(claim_dir, exist_ok=True)
    path = os.path.join(claim_dir, f"{iface}.claim")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as fh:
        fh.write(f"pid {os.getpid()} card {os.environ.get('CUDA_VISIBLE_DEVICES', '?')} "
                 f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    return True


def write_iface_rows(a, iface, rows):
    """One CSV per interface. Two workers never write the same file, so the merge is a concat."""
    d = os.path.join(a.out_dir, "rows")
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f".{iface}.tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, os.path.join(d, f"{iface}.csv"))


def reference_shares(cohort, ifaces):
    """-> {interface: (dockq_share, iptm_share)} by the SAME definition as the layer shares.

    ITEM 11, AND THE COMPARISON THAT DECIDES THE READING. A layer share is meaningless alone: the
    question is whether the sibling variation the table carries matches what the LABEL varies by.
    So these are computed with the identical nested split -- within-seed sum of squares over the
    interface's total -- rather than a differently-normalised number from elsewhere, and the
    identity is asserted here too.

    ipTM is derived FROM the final table, so agreement between it and P6 is partly automatic and
    cannot carry much weight. DockQ is independent of the model's own scoring, which is what makes
    the DockQ-against-table gap the load-bearing comparison.
    """
    import pandas as pd
    coh = pd.read_csv(cohort, usecols=["interface", "seed", "pose", "dockq", "iptm"],
                      compression="gzip")
    coh = coh[coh.interface.isin(set(ifaces))]
    out = {}
    for iface, g in coh.groupby("interface", sort=False):
        vals = []
        for col in ("dockq", "iptm"):
            h = g.dropna(subset=[col])
            y = h[col].to_numpy(float)
            if len(y) < 2:
                vals.append(float("nan"))
                continue
            m = h.groupby("seed")[col].transform("mean").to_numpy(float)
            ssw = float(((y - m) ** 2).sum())
            ssb = float(((m - y.mean()) ** 2).sum())
            sst = float(((y - y.mean()) ** 2).sum())
            if abs(ssw + ssb - sst) > 1e-6 * max(sst, 1.0):
                raise SystemExit(f"STOP: nested identity broke for {iface}/{col}; the grouping "
                                 f"is wrong and every share would be meaningless")
            vals.append(ssw / sst if sst > 0 else float("nan"))
        out[iface] = tuple(vals)
    return out


# EVERY per-interface ROW DIRECTORY, so one CSV holds every capture point. rows/ is the GPU
# pass's (P0..P6); rows_pdph/ is the CPU injection-input pass's (PD, PH). They are separate
# directories because the two passes run at different times and neither may overwrite the
# other's file, but the report they feed is one table.
ROW_DIRS = ("rows", "rows_pdph")
# THE ORDER THE CAPTURE POINTS ARE READ IN, so the merged table reads along the forward path
# rather than alphabetically (PD and PH sit before P1, and PH before P0 would be nonsense).
CAP_ORDER = {c: i for i, c in enumerate(["P0", "PD", "PH", "P1", "P2", "P3", "P4", "P5", "P6"])}


def merge_rows(out_dir, cohort=None):
    """-> (n_files, path) concatenating every per-interface CSV into the single report."""
    files = []
    for sub in ROW_DIRS:
        files += sorted(glob.glob(os.path.join(out_dir, sub, "*.csv")))
    allr = []
    for f in files:
        with open(f) as fh:
            allr += list(csv.DictReader(fh))
    # SORTED BY INTERFACE THEN BY POSITION ALONG THE FORWARD PASS. An unknown capture point sorts
    # last rather than crashing, so adding a probe never breaks the merge.
    allr.sort(key=lambda r: (r.get("interface", ""),
                             CAP_ORDER.get(r.get("capture", ""), len(CAP_ORDER))))
    if not allr:
        return 0, ""
    # The reference columns are added AT MERGE TIME, not written by the workers, so a refresh
    # while the run is live cannot drop them and a worker does not need the cohort table.
    if cohort and os.path.exists(cohort):
        ref = reference_shares(cohort, {r["interface"] for r in allr})
        for r in allr:
            dq, ip = ref.get(r["interface"], (float("nan"), float("nan")))
            r["dockq_sibling_share"] = f"{dq:.6f}"
            r["iptm_sibling_share"] = f"{ip:.6f}"
    out = os.path.join(out_dir, "layer_sibling_share.csv")
    # THE UNION OF EVERY ROW'S KEYS, in first-seen order. Taking the first row's keys silently
    # dropped any column a later pass added -- and with two passes writing now, the CPU rows
    # would have lost whatever the GPU rows do not also have.
    cols = []
    for r in allr:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(allr)
    return len(files), out


def write_rows(a, rows):
    if not rows:
        return
    out = os.path.join(a.out_dir, "layer_sibling_share.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
