#!/usr/bin/env python
"""PAIRWISE RANKING LOSS on the statistic selection actually uses.

WHY. Selection is argmax of per-interface chain_pair_iptm over the poses of an interface; DockQ is
whatever that one pose scores. The FT3 loss instead minimises PAE -- a per-pair accuracy objective
averaged over pairs and poses. Those are different functionals of the same logits, and five arms
showed they move independently: held-out PAE fell 0.18-0.29 in every arm while the ORDERING went
nowhere or backwards. Measured mean within-interface Spearman(ipTM, DockQ): shipped head 0.196,
pose-share arm 0.271 after 50 epochs, full head 0.078 -- far BELOW untrained. Training PAE taught
the big arms to rank worse.

So this trains the ordering directly: for two poses of one interface, the one with the higher DockQ
should get the higher ipTM.

    L = - sum_ij (s_i - s_j)(dq_i - dq_j) / sum_ij |dq_i - dq_j|

over unordered pose pairs of the same interface, s = chain_pair_iptm, dq = DockQ. It is the
normalised covariance between score gaps and quality gaps: negative when the head's ordering leans
the right way.

TWO FORMS LIVE HERE. `coeffs` is the LINEAR loss above. `coeffs_softplus` is the SCALED LOGISTIC,
and it is now the recommended one. The history matters because both mistakes were real.

THE FIRST SOFTPLUS ATTEMPT WAS A UNITS ERROR, not a shape error. It used
softplus(-(s_i - s_j) * sign(dq_i - dq_j)) with no temperature. Measured on 5,400 real within-seed
pairs, the median |ipTM gap| was 0.0081 and the 90th percentile 0.034 -- that 0.0081 is a 5,400-pair
sample taken before DockQ ties were dropped and should not be quoted as the within-seed scale; the
full training set after the tie filter gives 0.0036 (measure_tau.py --pairs within). Either way the
argument below is unchanged, because softplus only bends
over arguments of order 1. At a margin of 0.02 the gradient magnitude was 0.495 for a correct pair
against 0.505 for an inverted one -- indistinguishable. Every property softplus is chosen for was
inactive and the loss was a straight line through ln2. That is why it was replaced by the straight
line it already was, which was the right call for that parameterisation.

THE LINEAR LOSS THEN FAILED FOR A DEEPER REASON. Being linear in the scores, L = sum_i c_i s_i, its
score-space gradient is a CONSTANT: it never shrinks, so it has no stopping point and cannot tell
an already-correct ordering from an incorrect one when deciding how hard to push a pair. Scaling
all scores by lambda scales L by lambda, so WIDENING THE SPREAD PAYS WITHOUT LIMIT, and it pays far
better than reordering: at the real within-seed gap scale, saturating the spread to [0,1] is worth
~71x more loss reduction than going from fully-inverted to fully-correct order. Dropping the DockQ
weighting to pure sign does NOT fix this -- sign only changes the constants, and spread still pays
exactly proportionally. Measured consequence in run ntwjfp (alpha_rank 250, trainable readout):
spread 0.0114 -> 0.0371 over 8 epochs while held-out rank loss went +0.00018 -> +0.00288, i.e. the
ordering on held-out interfaces got WORSE while the training objective improved.

Two qualifications, both fair and neither a rescue: the constancy is with respect to the SCORES,
not the parameters, so d/dtheta can still change or vanish; and 71x is specific to that score-range
comparison. The argument survives both -- increasing an already-correct margin can dominate the
benefit of correcting small-margin inversions.

THE SCALED SOFTPLUS FIXES IT. A pair's gradient weight becomes sigmoid(-m/tau), which decays to 0
once the pair is comfortably correct and saturates at 1 (not beyond) when badly inverted. So
spreading buys a bounded amount and then nothing, while every inverted pair keeps generating
full-strength gradient until it is fixed. The loss floor is 0, reachable only by ordering every
pair.

TAU IS MEASURED, NOT CHOSEN -- see run_logging/measure_tau.py. Over the full training set
(training/fold/results.csv: 497 structures, 1,028 interfaces, 1,056,035 CROSS-SEED pairs after
dropping DockQ ties) the median |ipTM gap| is 0.0305, which is the default. Cross-seed pairs are
8.5x wider than the within-seed 0.0036, so the within-seed figure does not transfer. At tau=0.0305
inverted pairs are 43.7% of pairs BY COUNT and take 74.5% of the PAIRWISE SCORE-SPACE GRADIENT
MASS, against 41.7% under the DockQ-weighted linear loss -- a redistribution of +32.8 points.
(The figures here were 81.6 / 40.4 / +41.3 until measure_tau.py's allocation block was found to
be weighting pairs by |dipTM| where the loss weights them by |dDockQ|. The redistribution is
real and smaller than was claimed.) That
redirection is the entire point.

TWO THINGS THAT MEASUREMENT IS NOT, both of which an earlier version of it got wrong. It is not
the parameter gradient: per-pair mass is |d_i - d_j| sigmoid(-m/tau) * 2/W for the softplus and
|d_i - d_j|/W for the linear form, and parameter Jacobians and cross-pose cancellation are not in
it (a probe once measured 65x cancellation between per-pose and accumulated norms). And the
baseline is NOT the raw inversion count: with the gap as the weight the linear loss does not give
every pair equal gradient magnitude, so 43.7% is the right comparison only for
--no-rank-weight-by-gap, where the figures are 44.7% -> 72.7%.

ONE GLOBAL TAU, NOT PER-INTERFACE. Per-interface median gap spans ~1,700x, which sounds fatal but
is not, because the failure modes are asymmetric: wide interfaces have their CORRECT pairs saturate
(right -- already ordered) while their inversions still push, and tight interfaces look like ties
only because the head has no opinion there. A per-interface tau would divide by that interface's
own spread, amplifying hardest where there is least signal -- the same defect that got per-group
standardisation rejected (implied multiplier 12x to 1,262x across groups).

THE 2*tau PREFACTOR IS DELIBERATE. sigmoid(-m/tau) carries an implicit 1/tau, so without it
switching forms would silently multiply the gradient by ~33 at tau=0.0305 -- changing the objective
AND the effective learning rate at once. With it, the score-space gradient AT A TIED PAIR exactly
reproduces the linear loss's, so only the shape changes. (The 2 is because sigmoid(0) = 1/2.)

WHAT THE SOFTPLUS GIVES UP is the label-only coefficients, and that is not a coincidence: a loss
whose gradient ignores the current scores is exactly a loss that is linear in them, hence one with
no stopping point. The convenience and the defect are the same property. So pass A below is
REQUIRED for this form -- see THE MEMORY CONSTRAINT.

The spread remains the thing to watch, and it is logged per epoch.

THE DockQ GAP IS THE WEIGHT, and with a linear term it folds in exactly: w_ij * sign(dq_i - dq_j)
IS (dq_i - dq_j). So the weighted loss needs no sign function. It also fixes a real defect of the
unweighted form, whose per-pose gradient is the pose's RANK: two poses at DockQ 0.136 and 0.124
are near-identical in quality but the rank form pushes the last-placed one twice as hard. The
weighted form pushes each pose by (dq_i - mean dq), which treats them alike.

THE MEMORY CONSTRAINT IS WHY THIS IS TWO PASSES. phase_k_train runs forward AND backward one pose
at a time on purpose: two fp32 pair-logit tensors at 3,400 tokens x 64 bins are ~5.5 GiB, and an
earlier version that held them across a yield overlapped the peaks for no reason. A pairwise loss
over 5 poses would need 5 graphs live at once.

It does not. The gradient factors:

    dL/dtheta = sum_i (dL/ds_i) * (ds_i/dtheta)

dL/ds_i is a scalar per pose, so only the GROUP'S ipTM VALUES are needed to compute it -- never the
graphs. So:

  pass A  forward every pose in the group under no_grad, collect s_i   (no graph, +1 forward/pose)
  coeffs  autograd on an n-element leaf tensor gives c_i = dL/ds_i exactly
  pass B  the EXISTING per-pose forward adds alpha_rank * c_i * s_i to its own backward

One graph at a time, exact gradient, and the only new cost is pass A's forward -- measured at
roughly a third of a pose's GPU time (gpu_forward 0.5m vs gpu_backward 1.0m per 450 poses).

PASS A IS REQUIRED FOR THE SOFTPLUS AND SKIPPED FOR THE LINEAR FORM. The linear c_i depend on the
DockQ labels alone, so the trainer computes them before the model runs; a pass A there was dead
weight and was removed in 04503a9e after the review of cd8e6ab7 caught it. The softplus c_i contain
sigmoid(-m/tau), which needs the current margins, so pass A comes back for that form only.

PASS A AND PASS B MUST PRODUCE THE SAME s_i, or c_i was computed for a different function than the
one being differentiated. The confidence head has dropout, so the RNG state is captured before pass
A and restored before pass B. Silently drifting scalars would give a wrong gradient that still
trains and still looks plausible.

CROSS-SEED GROUPS SPAN RANKS, AND THAT IS FREE. build_epoch hands every rank the SAME structures in
the same order, differing only in which seed of each it takes, so the poses of one structure's
several seeds are already in flight simultaneously across the ranks. Pass A therefore ends in one
all_gather of a few floats per rank, after which every rank holds the whole group's scores and
computes identical coefficients; each rank then backprops only its own poses. No extra trunks are
co-resident on any GPU, whatever the group size.

HOW MANY SEEDS PER GROUP IS A MEASURED TRADEOFF. Agreement between a subsample's gradient direction
and the full 10-seed group's, as cosine over the poses they share (400 interfaces, 8 draws each):

     3 seeds (15 poses,   75 pairs): mean 0.856  median 0.949  p10 0.544
     5 seeds (25 poses,  250 pairs): mean 0.925  median 0.981  p10 0.823
    10 seeds (50 poses, 1125 pairs): exact by construction

The median 3-seed group is already close, but one group in ten points substantially wrong. Taking
all ten seeds of a structure into one group is exact and costs nothing extra in batch size -- a
step is ~20 units either way, so it buys exactness by covering 2 structures per step instead of 6.
That trades structure diversity per step for an exact ranking signal, which is the intended
configuration for the cross-seed arm.

ipTM IS COMPUTED THE SAME WAY THE EVALUATOR COMPUTES IT -- sample_confidence.calculate_chain_based_ptm
over softmax(PAE) with get_bin_params(configs.loss.pae), which is exactly what
phase_j_rescore_cache.pair_iptm_only does and what phase_k_eval's self-check validates against the
fold's stored ipTM to 2e-3. A loss that optimised a near-miss of the selection statistic would be a
different experiment.
"""
import collections
import csv
import math
import os
import re

import torch

# `10fj_AB` -> pdb `10fj`, REFERENCE chains `A`,`B`. NOT model chains: results.csv names an
# interface by the chains of the REFERENCE structure, while chain_pair_iptm is indexed by the
# model's asym ids. The two differ for most interfaces -- 7sfw_EO is reference E/O and model C/A.
IFACE = re.compile(r"^(?P<pdb>[0-9a-zA-Z]+)_(?P<c1>[A-Za-z])(?P<c2>[A-Za-z])$")


def load_roles(path):
    """{pdb: {ref_chain: model_chain}} from a fold's chain_roles.csv, the same join the trainer
    uses for --pae-scored-pairs and phase_k_eval uses for its own."""
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            out.setdefault(r["pdb"], {})[r["ref_chain"]] = r["model_chain"]
    return out


def parse_iface(iface, roles):
    """(pdb, (asym_lo, asym_hi)) in MODEL asym indices, or None.

    THE JOIN IS NOT OPTIONAL AND NOT A LETTER CAST. The first version of this function read the
    iface letters as asym indices directly -- `7sfw_EO` became (4, 14). The real model pair is
    (0, 2), because write_job_cif letters model chains A, B, C... in asym_id order and
    chain_roles.csv maps reference chain -> model chain. Measured consequence on the overfit30
    pool: of 770 scored (pdb, seed, interface) groups the trainer would look up, the letter cast
    found 190, and the ones it did find matched by coincidence where the letters happened to
    collide. That is the error phase_k_eval refuses outright -- reading one interface's ipTM
    against another's DockQ -- arriving through the labels instead.

    NORMALISED LOW-HIGH so the tuple is hashable one way, matching phase_k_train's _scored_asym.
    chain_pair_iptm is symmetric (phase_k_eval reads cpi[ai, aj] in the pose's own order and
    reproduces the fold's stored ipTM to 2e-3 on every row), so the order never changes a value.
    """
    m = IFACE.match(iface.strip())
    if not m:
        return None
    rm = roles.get(m.group("pdb"))
    if not rm:
        return None
    m1, m2 = rm.get(m.group("c1")), rm.get(m.group("c2"))
    if m1 is None or m2 is None:
        return None
    a = ord(m1) - ord("A")
    b = ord(m2) - ord("A")
    return m.group("pdb"), (min(a, b), max(a, b))


def load_labels(path, roles_path):
    """{(pdb, seed, model_asym_pair): {sample: dockq}} from a fold's results.csv.

    `roles_path` is the fold's chain_roles.csv, and it is REQUIRED, not a convenience: the iface
    column names REFERENCE chains while the key must be model asym ids. See parse_iface for what
    the letter cast cost.

    KEYED BY INTERFACE, NOT STRUCTURE. A training structure can hold several scored interfaces
    (1,028 over the 488 structures), and reading one interface's ipTM against another's DockQ is
    the exact error phase_k_eval refuses to run.
    """
    roles = load_roles(roles_path)
    out = collections.defaultdict(dict)
    bad = 0
    with open(path) as fh:
        for r in csv.DictReader(fh):
            p = parse_iface(r.get("iface", ""), roles)
            if p is None:
                bad += 1
                continue
            pdb, pair = p
            try:
                out[(pdb, int(r["seed"]), pair)][int(r["sample"])] = float(r["dockq"])
            except (ValueError, KeyError, TypeError):
                bad += 1
    return dict(out), bad


def load_pose_quality(path, asym_path, interfaces):
    """Read the consolidated DockQ table and verified model-chain indices for a reference pool."""
    asym = {}
    with open(asym_path, newline="") as fh:
        for row in csv.DictReader(fh):
            key = (row["structure"], row["model_chain"])
            index = int(row["asym_index"])
            if key in asym and asym[key] != index:
                raise ValueError(f"{asym_path} has conflicting asym indices for {key}")
            asym[key] = index

    dockq, pairs, bad = collections.defaultdict(dict), collections.defaultdict(list), 0
    seen = set()
    with open(path, newline="") as fh:
        rows = csv.DictReader(fh)
        required = {"structure", "interface", "seed", "pose", "dockq",
                    "dockq_chains", "dockq_chains_known"}
        missing = required - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{path} misses consolidated DockQ columns {sorted(missing)}")
        for row in rows:
            pdb, interface = row["structure"], row["interface"]
            if interface not in interfaces.get(pdb, ()):
                continue
            seed, sample = int(row["seed"]), int(row["pose"])
            key = (pdb, seed, interface)
            if (*key, sample) in seen:
                raise ValueError(f"{path} has duplicate DockQ rows for {key}, sample {sample}")
            seen.add((*key, sample))
            try:
                score = float(row["dockq"])
                chain_a, chain_b = row["dockq_chains"].split("+")
                pair = sorted((asym[pdb, chain_a], asym[pdb, chain_b]))
                if (row["dockq_chains_known"] != "1" or not 0.0 <= score <= 1.0
                        or pair[0] == pair[1]):
                    raise ValueError
            except (ValueError, KeyError):
                bad += 1
                continue
            dockq[key][sample] = score
            pairs[pdb, seed, sample].append((interface, *pair))
    return dict(dockq), dict(pairs), bad


def blueprint_quality_coeffs(rows, labels, *, accept_threshold=0.0, **options):
    """Differentiate each reference interface within one seed, then average its losses."""
    if len(rows) < 2 or len({r["sample"] for r in rows}) != len(rows):
        raise ValueError("A ranking blueprint needs at least two distinct samples")
    if not labels:
        raise ValueError("A ranking blueprint needs at least one reference interface")
    for row in rows:
        if row["iptm"].keys() != labels.keys():
            raise ValueError(f"sample {row['sample']} has different scored and labelled interfaces")

    coefficients, losses = {}, []
    for interface, quality in labels.items():
        scores = {r["pose"]: r["iptm"][interface] for r in rows}
        if len(scores) != len(rows) or not all(math.isfinite(s) for s in scores.values()):
            raise ValueError(f"{interface} contains duplicate positions or nonfinite ipTM")
        try:
            targets = {r["pose"]: quality[r["sample"]] for r in rows}
        except KeyError as exc:
            raise ValueError(f"{interface} has no DockQ for sample {exc.args[0]}") from exc
        accept = ({k: v >= accept_threshold for k, v in targets.items()}
                  if accept_threshold else None)
        c, _, loss = rel_coeffs(scores, targets, accept_by=accept, **options)
        coefficients.update({(pose, interface): value / len(labels) for pose, value in c.items()})
        losses.append(loss)
    return coefficients, sum(losses) / len(losses)


def iptm(pae_logits, feat, configs, pair):
    """chain_pair_iptm[pair] for ONE pose, differentiable when pae_logits requires grad.

    Mirrors phase_j_rescore_cache.pair_iptm_only, minus its torch.no_grad: same softmax in fp32,
    same calculate_chain_based_ptm, same bin params. fp32 because the bins are weighted and summed
    over N_token^2 and bf16 accumulation there is not what the reference path does.
    """
    from protenix.model import sample_confidence
    from protenix.utils.torch_utils import autocasting_disable_decorator
    pae_prob = torch.softmax(pae_logits.float(), dim=-1)
    token_is_ligand = torch.zeros_like(feat["asym_id"]).scatter_add(
        0, feat["atom_to_token_idx"], feat["is_ligand"].long()) > 0
    out = autocasting_disable_decorator(True)(sample_confidence.calculate_chain_based_ptm)(
        pae_prob, has_frame=feat["has_frame"].bool(), asym_id=feat["asym_id"],
        token_is_ligand=token_is_ligand,
        **sample_confidence.get_bin_params(configs.loss.pae))
    cpi = out["chain_pair_iptm"]
    if cpi.dim() == 3:
        cpi = cpi[0]
    i, j = pair
    # PROTENIX COMPACTS ASYM IDS, SO THE PAIR MUST BE COMPACTED TOO.
    # calculate_chain_based_ptm remaps asym ids to 0..N-1 whenever `len(unique) != max+1` --
    # which is exactly when a crop has removed a whole chain -- and sizes chain_pair_iptm to the
    # compacted count. `pair` is in UNCROPPED model asym indices. Indexing a compacted matrix
    # with them is out of range when the dropped chain precedes a scored one, and, worse, IN
    # range and pointing at a different chain pair otherwise: a plausible number, no error.
    # phase_k_eval._cpi_index has replicated this on the eval side all along; this is the same
    # mapping, built the same way. It is the identity when the ids are already contiguous, so it
    # applies unconditionally and the cropped and uncropped paths read the same code.
    _u = torch.unique(feat["asym_id"].reshape(-1).long())
    _remap = {int(o): n for n, o in enumerate(_u.tolist())}
    if i not in _remap or j not in _remap:
        # The chain is not in this (possibly cropped) structure at all. None is correct and the
        # caller's completeness guard will refuse rather than train on a silent gap.
        return None
    i, j = _remap[i], _remap[j]
    if i >= cpi.shape[0] or j >= cpi.shape[1]:
        return None
    return cpi[i, j]
"""Median |ipTM gap| over CROSS-SEED pairs of the full training set.

training/fold/results.csv, 497 structures, 1,028 interfaces, 1,056,035 pairs after dropping DockQ
ties. Reproduce with `python -I run_logging/measure_tau.py`. For reference the 20-structure
overfit30 subset gives 0.0426 and val10 gives 0.0313; the training number is the one to use,
because tau shapes the training gradient and taking it from val would let the eval set in.
"""
"""Softmax temperature for the EXPECTED-DockQ form. NOT the same quantity as DEFAULT_TAU.

DEFAULT_TAU is a margin scale in ipTM units -- the measured median cross-seed gap -- and it sets
where the softplus stops caring. This is a temperature dividing the scores before a softmax, and
it sets how much of the probability mass sits on the current leaders. They are both called tau and
they are not interchangeable: 0.0305 here would be a far sharper selection than 0.05, and 0.05 in
the softplus would be a 1.6x wider margin. The flag is shared, so the banner prints which meaning
is in force.
"""
"""Soft-rank temperature, in the units of the quantity being ranked.

0.05 is ABAG-Rank's own training value (configs/losses/one_minus_rho.yaml), and it is applied here
to ipTM and DockQ -- both on 0..1 -- which is the space upstream runs it in. It is NOT DEFAULT_TAU:
that one is a margin scale for the softplus loss, measured as the median cross-seed ipTM gap, and
the two numbers answer different questions. Reusing it here would couple a temperature to a
measurement that has nothing to do with rank saturation.
"""
"""Relevance gate: a group's loss is scaled by clamp(std(DockQ) / 0.07, 0, 1).

Upstream's, and the reason it exists is that a complex whose poses are all equally good carries no
ordering to learn, so its gradient is noise. It matters MORE here than upstream, not less: a
within-seed group holds 5 poses rather than 50, and 59% of our training interfaces already sit
below 0.07 measured over all 50. Expect this gate to suppress a large share of within-seed groups,
and read the logged mean weight before concluding anything about the term's effect.

Set rel_scale=0.0 to disable the gate.
"""


# ---------------------------------------------------------------------------------------------
# RELATIVE (MEAN-CENTRED) iTM REGRESSION
#
# THE PROBLEM IT TARGETS, measured on d32kqp epoch 66 over 738 winnable interfaces:
#   corr(interface MEAN predicted ipTM, interface MEAN DockQ) = +0.866   <- the head HAS this
#   median WITHIN-interface Spearman vs DockQ                 = +0.317   <- the head LACKS this
#   the same quantity for the TRUE iTM                        = +0.690   <- what is available
# So the head has learned "is this complex easy" almost perfectly and barely learned "which pose
# of this complex is best", which is the only thing selection uses. The across-complex signal is
# also the LARGER one (ipTM sd 0.277 across structures against 0.208 within), so a per-pose loss
# fits it first and leaves the part we need.
#
# Subtracting each interface's own mean from BOTH the prediction and the label removes that
# signal from the objective entirely: "this complex scores around 0.6" cancels and earns nothing.
# What remains is the deviation of each pose from its own interface's mean.
#
# THE COEFFICIENTS SUM TO EXACTLY ZERO, which is worth stating because it is the loss's defining
# property and its main risk:
#   L        = (1/P) sum_i r_i^2 ,   r_i = (s_i - mean_s) - (g_i - mean_g)
#   dL/ds_i  = (2/P) sum_j r_j (delta_ij - 1/P) = (2/P) r_i      because sum_j r_j == 0
# so sum_i dL/ds_i == 0 identically. The term therefore CANNOT move the interface's overall
# level -- by design -- and its accumulated gradient is a sum of terms that cancel by
# construction. That is why alpha must be set from gradient NORMS over a whole accumulation
# window rather than from loss values, and why the per-pose alignment is worth measuring
# separately: a small accumulated norm here does not mean small per-pose gradients.
#
# NOT DIVIDED BY THE WITHIN-INTERFACE STD, deliberately. Standardising would equalise every
# interface's contribution, but interfaces do not contribute equally to the metric: measured,
# corr(std of true iTM, DockQ range) = +0.745 on the static-mapped labels; not recomputed after the remap, so treat it as indicative, so wide-spread interfaces are exactly the ones
# where a wrong pick is expensive and letting them carry more gradient is roughly correct
# importance weighting. Dividing by std also spends equal effort on interfaces where every pose
# is already acceptable (frac acceptable median 1.00 among the narrow ones). It remains a
# one-line ablation -- see rel_coeffs(standardize=True) -- rather than part of the design.
# EVERY CEILING FIGURE QUOTED IN THIS SECTION COMES FROM THE PER-POSE OST MAPPING
# (training/runs/itm_ceiling_ost), not from the static chain_roles join. The static version was
# used first and was wrong on 3,154 of 36,900 labels (8.55%) across 52 structures -- 7stf, for
# instance, maps 7stf_BC to asym (3,1) statically and (3,0) per pose, a different chain and not a
# reordering. Remapping moved the mean-vs-max result from +0.0107 (t=2.70) to +0.0140 (t=4.06),
# so the conclusion strengthened rather than reversed. run_logging/audit_chain_mapping.py
# measures the disagreement and build_itm_labels.py refuses a statically-mapped ceiling.
DEFAULT_REL_STD_FLOOR = 0.02


def iptm_pooled(pae_logits, feat, configs, pair, pool="mean", n_pair_tokens=None):
    """chain_pair ipTM for ONE pose and pair, pooled over anchor rows by `pool`.

    pool="max" with no n_pair_tokens is shipped ipTM and reproduces iptm() exactly; with a
    pinned n_pair_tokens it is the same row_t construction as the mean, reduced by max instead,
    which is the only way to hold d0 fixed across crop sizes (the vendor kernel recomputes it). pool="mean" averages the anchor
    rows instead, which measured +0.0140 +- 0.0034 (t=4.06) better than the max at the ORACLE and
    -0.0130 +- 0.0048 (t=-2.68) WORSE on the current trained head -- i.e. better if trained for,
    worse if swapped in. Differentiable when pae_logits requires grad.

    THE ARITHMETIC IS pae_row_weight.row_t's, pinned against Protenix's own calculate_iptm by
    run_logging/test_pae_row_weight.py, and the mean is pinned against row_t by
    run_logging/test_pool_mean.py. Rows with no scored target in this pair are EXCLUDED from the
    mean; their t_i is 0 by construction and including them would drag the mean toward zero by an
    amount set by crop size rather than by pose quality.
    """
    # THE LEGACY MAX PATH IS UNCHANGED WHEN NO d0 IS PINNED. iptm() delegates to Protenix's
    # calculate_chain_based_ptm, which derives d0 from the asym_id it is handed, so on an
    # UNCROPPED pass that is already the uncropped chain-pair length and the two agree. Kept
    # byte-identical for backward compatibility: every number this project has reported on the
    # max pooling came through here.
    if pool == "max" and not n_pair_tokens:
        return iptm(pae_logits, feat, configs, pair)
    if pool not in ("mean", "max"):
        raise ValueError(f"pool must be 'mean' or 'max', got {pool!r}")
    # MAX WITH A PINNED d0 GOES THROUGH row_t, NOT THROUGH iptm(). This used to be a hard refusal,
    # because under --crop-pool the vendor function would silently recompute d0 from the cropped
    # asym_id and score the prediction with a different TM kernel than the target -- at a
    # 600 -> 256 pair-token crop, w(10 A) moves 0.423 -> 0.259. Removing the guard while still
    # calling iptm() would reintroduce exactly that bug, so the fixed-d0 max is built from the
    # SAME differentiable construction the mean uses (model asym IDs, has_frame, ligand
    # exclusion, cross-chain targets, pinned n_pair_tokens) and differs from it in the pooling
    # reduction alone. Decided for the joint reranker on 2026-11-24, GitHub issue #16: the
    # reranker's residual baseline is max-pooled ipTM because that is what selection deploys.
    import pae_row_weight as rw
    from protenix.model import sample_confidence
    bp = sample_confidence.get_bin_params(configs.loss.pae)
    asym = feat["asym_id"].reshape(-1).long()
    hf = feat["has_frame"].reshape(-1).bool()
    lig = (torch.zeros_like(feat["asym_id"]).scatter_add(
        0, feat["atom_to_token_idx"], feat["is_ligand"].long()) > 0).reshape(-1)
    live = hf & (~lig)
    i, j = pair
    tok = (asym == i) | (asym == j)
    if int(tok.sum()) == 0 or int(live.sum()) == 0:
        return None
    arow = asym[live]
    tm = (tok.unsqueeze(0) & (arow.unsqueeze(1) != asym.unsqueeze(0))
          & ((arow == i) | (arow == j)).unsqueeze(1))
    if int(tm.sum()) == 0:
        return None
    # d0 COMES FROM THE UNCROPPED PAIR WHEN ONE IS GIVEN. feat's asym_id is the
    # CROPPED token set under --crop-pool, so int(tok.sum()) is the cropped chain-pair
    # length and calculate_normalization would shrink d0 with the crop -- while the rel
    # TARGET pins d0 at the uncropped count. Prediction and target would then use
    # different kernels: at a 600 -> 256 pair-token crop, w(10 A) moves 0.423 -> 0.259.
    # Caught in external review before any cropped run started.
    _npt = int(n_pair_tokens) if n_pair_tokens else int(tok.sum())
    t, cnt = rw.row_t(pae_logits, live, tm, n_pair_tokens=_npt,
                      min_bin=bp["min_bin"], max_bin=bp["max_bin"])
    if t is None:
        return None
    keep = cnt > 0
    if not bool(keep.any()):
        return None
    # ROWS WITH NO SCORED TARGET ARE EXCLUDED FROM BOTH REDUCTIONS. Their t_i is 0 by
    # construction, which drags a mean toward zero by an amount set by crop size rather than pose
    # quality; for the max it is harmless but excluding them keeps the two pooled statistics
    # defined over exactly the same row set, which is what makes them comparable.
    return t[keep].max() if pool == "max" else t[keep].mean()


def _wmean(w, err):
    """sum(w * err) / sum(w), or an exact zero when the interface carries no weight.

    A clamped denominator was the first version and it is subtly wrong: with sum(w) below the
    clamp the result is the true weighted mean SCALED by sum(w)/clamp -- a small number that
    reads like a small loss rather than like an interface nothing can be learned from. Review
    found it: all-zero labels at POW=2 gave 5.0e-6 where the weighted mean is ~1.0.

    Returning a zero that is still attached to the graph keeps the gradient defined (it is zero,
    which is the right answer when no pose carries weight) without special-casing the caller.
    """
    tot = w.sum()
    if float(tot) <= 1e-12:
        return (w * err).sum() * 0.0
    return (w * err).sum() / tot


def rel_coeffs(s_by_key, g_by_key, standardize=False, std_floor=DEFAULT_REL_STD_FLOOR,
               sd_weight=False, g_weight=0.0, g_sigmoid=None, accept_by=None):
    """Mean-centred regression coefficients for ONE interface's poses.

    s_by_key / g_by_key: {(seed, sample): float}. Returns ({key: dL/ds}, n_poses, loss).

    Only keys present in BOTH dicts are used -- a pose whose label is missing is skipped rather
    than imputed, and the caller is expected to refuse a run whose label coverage is short.

    dL/ds_i = (2/P) * r_i, and sum_i dL/ds_i == 0 identically.

    standardize=True divides the centred prediction by its own std as well. THE INVARIANCE IS
    ONLY ABOVE THE FLOOR, which the gate measured and an earlier version of this docstring got
    wrong: it claimed collapse "becomes impossible rather than merely penalised". Once a shrunk
    prediction's std falls below std_floor the clamp engages and the loss changes again -- for the
    test group, scaling the prediction by 0.1 moved it 0.3718 -> 0.3557. So scale-invariance holds
    for moderate shrinking and collapse is still penalised in the limit. That is the more useful
    behaviour, but it is not invariance, and the cost remains equalising interfaces whose outcomes
    are not equal.
    """
    keys = sorted(set(s_by_key) & set(g_by_key))
    P = len(keys)
    if P < 2:
        return {}, P, 0.0
    s = torch.tensor([float(s_by_key[k]) for k in keys], dtype=torch.float64)
    g = torch.tensor([float(g_by_key[k]) for k in keys], dtype=torch.float64)
    gc = g - g.mean()
    if standardize:
        # AUTOGRAD, NOT THE CLOSED FORM. The closed form (2/P) r_i is the gradient of the
        # UNSTANDARDISED loss. With standardize=True the denominator is a function of s, so
        # dL/ds_i picks up a term through d(std)/ds_i that the closed form omits entirely.
        # Measured on a 5-pose group: the closed form gave
        #   [-0.44738, -0.03322, 0.26788, 0.13618, 0.07654]
        # against the true
        #   [-3.33852, +0.52290, 1.12625, 1.36759, 0.32179]
        # -- wrong by ~7x AND with a SIGN FLIP on pose 1, so the term would have pushed that pose
        # the wrong way while reporting a loss that disagreed with its own gradient. Caught in
        # external review. P is at most a few hundred, so differentiating a 1-D tensor here costs
        # nothing next to the forward pass that produced s.
        sl = s.clone().requires_grad_(True)
        sc_ = sl - sl.mean()
        sc_ = sc_ / sc_.std(unbiased=False).clamp_min(std_floor)
        gc_ = gc / gc.std(unbiased=False).clamp_min(std_floor)
        if accept_by is not None:
            # CLASS BALANCE WITHIN THE LIST. Every pose is kept, but the acceptable ones as a
            # GROUP carry half the interface's loss and the unacceptable ones the other half:
            # w_i = 0.5 / n_acceptable for an acceptable pose, 0.5 / n_unacceptable otherwise.
            # In a 2-of-75 list that is 0.25 each for the two good poses against 0.00685 each for
            # the 73 bad ones -- a 36x ratio, where an unweighted mean gives the two good poses
            # 2.7% of the gradient between them.
            #
            # PER LIST, NOT ACROSS THE SET. Each interface is balanced against itself, so a list
            # with one acceptable pose and a list with forty are both half-and-half, and the
            # arithmetic never depends on how many hard lists the epoch happened to deal.
            #
            # THE SPLIT IS DockQ, NOT THE REGRESSION TARGET. The loss regresses the true iTM, but
            # "acceptable" is a DockQ statement, so the caller passes the classification and this
            # function does not guess it from g.
            _acc = [bool(accept_by[k]) for k in keys]
            _na = sum(_acc)
            _nu = len(_acc) - _na
            if _na and _nu:
                _w = torch.tensor([(0.5 / _na) if x else (0.5 / _nu) for x in _acc],
                                  dtype=torch.float64)
            else:
                # ALL ONE CLASS: there is no balance to strike, and 0.5/0 is not a weight. A
                # uniform mean is the honest limit, and it is what the unweighted loss would have
                # done with this list anyway.
                _w = torch.ones(len(_acc), dtype=torch.float64)
            L = _wmean(_w, (sc_ - gc_) ** 2)
        elif g_sigmoid is not None:
            # A SOFT THRESHOLD ON THE RAW GROUND TRUTH, w_i = sigmoid((g_i - mid) / width),
            # instead of the raw score itself. Same weighted-mean reduction, same two passes.
            #
            # WHY A THRESHOLD BEATS THE RAW SCORE HERE. The true iTM over this training set is
            # BIMODAL, not spread: measured over 1,117,590 poses, p10 0.086, p25 0.220, p50 0.670,
            # p90 0.853. Weighting by g itself therefore spends most of its contrast separating
            # 0.67 from 0.85 -- two poses that are both fine -- while a threshold at 0.23 lands in
            # the valley between the modes and asks the question that matters: is this pose good
            # at all. Measured weight spread p90/p10 is 5.2x against 9.9x for raw g, but it is
            # spent where the distribution actually splits.
            #
            # THE MIDPOINT IS THE DockQ ACCEPTABLE THRESHOLD, 0.23, carried over to the iTM axis
            # deliberately: it is where this label's own distribution separates, which is the
            # property that justifies it here, not the coincidence of the number.
            _mid, _wid = g_sigmoid
            _w = torch.sigmoid((g - _mid) / _wid)
            L = _wmean(_w, (sc_ - gc_) ** 2)
        elif g_weight > 0.0:
            # PER-POSE WEIGHT BY THE RAW GROUND TRUTH, so misplacing a pose the truth rates highly
            # costs more than misplacing a bad one. The two-pass standardisation is untouched: the
            # weight enters only the final reduction, as a weighted mean -- sum(w * err^2) / sum(w)
            # rather than mean(err^2) -- which keeps the loss on the same scale as the unweighted
            # form instead of inflating it by the average weight.
            #
            # THE RAW g, NOT THE Z-SCORED ONE. The z-scored target is centred, so half its values
            # are negative and using it as a weight would SUBTRACT the error on below-average
            # poses -- rewarding getting them wrong. iTM is already on [0, 1], which is the scale
            # that makes "how good is this pose" a weight at all.
            #
            # IT DOES NOT DEPEND ON THE PARAMETERS, so it changes the gradient by exactly the
            # factor it changes the loss by, and the shift-invariance that gives this term its
            # zero-sum gradient survives: the weights multiply a per-pose error whose argument is
            # still the CENTRED prediction.
            _w = g.clamp_min(0.0) ** g_weight
            L = _wmean(_w, (sc_ - gc_) ** 2)
        else:
            L = ((sc_ - gc_) ** 2).mean()
        L.backward()
        c = sl.grad.detach().clone()
        loss = float(L.detach())
    else:
        if g_weight > 0.0 or g_sigmoid is not None or accept_by is not None:
            # REFUSED RATHER THAN APPROXIMATED. The closed form below is the gradient of the
            # UNWEIGHTED mean; a per-pose weight changes it everywhere, and the standardised path
            # above is the only one that differentiates what it reports.
            raise ValueError("a per-pose g weight requires standardize=True")
        r = (s - s.mean()) - gc
        loss = float((r ** 2).mean())
        c = (2.0 / P) * r
    # EXPLICIT ZERO-SUM. It holds algebraically for the default path; asserting it here catches a
    # future edit that breaks the property silently, because a non-zero sum would let this term
    # shift the interface's level, which is the one thing it is defined not to do. It holds for
    # the standardised path too -- centring makes the loss invariant to a constant shift of s, so
    # its gradient is orthogonal to the all-ones direction -- and subtracting the mean removes
    # only float error.
    c = c - c.mean()
    if sd_weight:
        # WEIGHT THE INTERFACE BY HOW MUCH ITS TRUTH ACTUALLY VARIES.
        #
        # standardize=True divides both sides by their own std, which makes every interface count
        # the same. That is wrong in a measured way: corr(within-interface std of the true iTM,
        # DockQ range) = +0.745, so wide-spread interfaces are exactly the ones where picking the
        # wrong pose is expensive, and the narrow ones have frac acceptable median 1.00 -- there
        # is nothing to win there. This multiplies the standardised loss and its gradient by the
        # GROUND TRUTH's own std, restoring that ordering of importance.
        #
        # SD, NOT VARIANCE. The target was already divided by sigma_g, so weighting by sigma_g^2
        # would very nearly cancel the standardisation and land back on the unstandardised loss.
        # sigma_g restores importance while keeping the scale-invariance that is the point of
        # standardising.
        #
        # THE WEIGHT COMES FROM g, WHICH DOES NOT DEPEND ON THE PARAMETERS, so it multiplies the
        # gradient exactly and the closed form stays valid. Weighting by the PREDICTION's std
        # would add a second d(sigma)/ds_i term -- the very defect the standardize path above
        # exists to avoid -- and is deliberately not offered.
        #
        # NOT FLOORED. std_floor exists to stop a DIVISION blowing up; here the std multiplies,
        # so a genuinely flat interface should contribute nothing and flooring it would invent a
        # weight for an interface with no ordering to learn.
        _w = float(gc.std(unbiased=False))
        c = c * _w
        loss = loss * _w
    return {k: float(v) for k, v in zip(keys, c)}, P, loss


def rel_loss_value(s_by_key, g_by_key, standardize=False,
                   std_floor=DEFAULT_REL_STD_FLOOR, sd_weight=False, g_weight=0.0,
                   g_sigmoid=None, accept_by=None):
    """The loss value alone, for logging. Same arithmetic as rel_coeffs."""
    return rel_coeffs(s_by_key, g_by_key, standardize, std_floor, sd_weight, g_weight,
                      g_sigmoid, accept_by)[2]


def zsoftmax_coeffs(s_by_key, accept_by, stat=None):
    """Z-SCORED SOFTMAX LOSS for ONE item's candidates. Returns ({key: dL/ds}, n, loss).

        z_i = (s_i - m) / d          m, d = mean and std of THIS item's scores, AS CONSTANTS
        p   = softmax(z)             over the item's candidates, no temperature
        L   = -log( sum_i p_i  over the candidates with y_i = 1 )

    y_i = 1 when the candidate's quality is acceptable, which the caller decides and passes in
    `accept_by`; this function never derives it from a score.

    WHY m AND d ARE CONSTANTS, AND WHY THAT IS NOT AN APPROXIMATION. They are computed from the
    DETACHED scores, so dz_i/ds_j = delta_ij / d and the gradient is exactly the gradient of the
    loss as specified. This is deliberately unlike rel_coeffs(standardize=True), which
    differentiates THROUGH its std -- and whose docstring records what the omitted d(std)/ds term
    costs when you leave it out of a closed form by accident (~7x, with a sign flip). Here the
    omission is the objective rather than a slip: the normalisation exists to put every item's
    scores on a comparable scale, not to be optimised.

    THE TWO PASSES OF THE SPEC ARE BOTH HERE, over the scalars rather than over the model. Pass A
    in the caller already produced every candidate's score with no grad; one pose per forward
    means they cannot share a backward graph, so the gradient is delivered as a per-candidate
    COEFFICIENT dL/ds_i that the training pass multiplies its own differentiable score by. Same
    mechanism as rel_coeffs, and the reason this returns floats rather than a tensor.

    SKIPPED ITEMS RETURN ({}, 0, 0.0), which the caller turns into "no ranking gradient" while the
    bin loss is untouched:
      - every label 0 or every label 1. The softmax is over the item's own candidates, so an
        all-good item has sum(p) = 1 and L = 0 identically, and an all-bad item has no term in the
        numerator at all. Neither carries any ordering to learn.
      - d == 0. Every candidate scored identically, so z is 0/0 and the loss is undefined. It is
        skipped and COUNTED rather than floored: a std floor would be a different objective from
        the one specified, and a flat item is a fact about the head worth seeing in the epoch line.

    THE COEFFICIENTS SUM TO ZERO, like rel's, and for the same reason: L depends on s only through
    the centred z, so a constant shift of every score leaves it unchanged. Asserted, not enforced
    -- subtracting the mean here would hide the arithmetic error it is meant to catch.
    """
    keys = sorted(set(s_by_key) & set(accept_by))
    n = len(keys)
    if n < 2:
        return {}, 0, 0.0
    y = [bool(accept_by[k]) for k in keys]
    ng = sum(y)
    if ng == 0 or ng == n:
        if stat is not None:
            stat["onesided"] = stat.get("onesided", 0) + 1
        return {}, 0, 0.0
    s = torch.tensor([float(s_by_key[k]) for k in keys], dtype=torch.float64)
    m = float(s.mean())
    d = float(s.std(unbiased=False))
    if not (d > 0.0) or not math.isfinite(d) or not math.isfinite(m):
        if stat is not None:
            stat["flat"] = stat.get("flat", 0) + 1
        return {}, 0, 0.0
    sl = s.clone().requires_grad_(True)
    z = (sl - m) / d
    gm = torch.tensor(y, dtype=torch.bool)
    # -log(sum_good p) WITHOUT FORMING p. logsumexp(z) - logsumexp(z[good]) is the same number
    # and does not underflow: with 150 candidates and a 6-sigma spread the good mass can be
    # ~1e-9, where log(sum(exp(z)/Z)) loses most of its digits.
    L = torch.logsumexp(z, 0) - torch.logsumexp(z[gm], 0)
    L.backward()
    c = sl.grad.detach().clone()
    _cs = float(c.sum().abs())
    if _cs > 1e-6:
        raise ValueError(f"zsoftmax coefficients sum to {_cs:.3e}, not zero. The loss depends on "
                         f"the scores only through the centred z, so this is an arithmetic error, "
                         f"not float noise.")
    if stat is not None:
        stat["items"] = stat.get("items", 0) + 1
        stat.setdefault("zmax", []).append(float(z.detach().abs().max()))
        stat.setdefault("pgood", []).append(float(torch.exp(-L.detach())))
        stat.setdefault("ngood", []).append(ng)
        # THE SCORE SPREAD AND THE GRADIENT NORM, which are the two reads that diagnose this
        # objective and the loss value is not. Raised in external review, and both halves matter:
        #   d -- the coefficients are 1/d times a quantity bounded by 1, so a shrinking spread
        #        INFLATES the gradient without the loss saying so, and only an exactly zero
        #        spread is skipped. Every ranking arm in this repo lowered its loss by collapsing
        #        its score spread, so this is the falsifier for that in one number.
        #   sum|c| -- m and d are detached, so the loss is recomputed against a moving
        #        normalisation and can read flat while the coefficients stay large. A plateau in
        #        the loss with a live gradient norm is the all-tied symmetric stationary point,
        #        which is a trap and not convergence.
        stat.setdefault("sd_s", []).append(d)
        stat.setdefault("cabs", []).append(float(c.abs().sum()))
    return {k: float(v) for k, v in zip(keys, c)}, n, float(L.detach())


def zsoftmax_loss_value(s_by_key, accept_by):
    """The loss value alone, for logging and for tests. Same arithmetic as zsoftmax_coeffs."""
    return zsoftmax_coeffs(s_by_key, accept_by)[2]
