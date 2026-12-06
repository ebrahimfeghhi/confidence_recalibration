"""Train the Protenix confidence head on cropped groups of sibling poses.

The objective combines stock PAE cross-entropy and within-seed centred PAE.
Each pose retains its own aligned coordinates and validity mask.
"""
import argparse
import collections
import copy
import queue
import threading
import csv
import datetime as _dt
import functools
import glob
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np

# THE DEPTHS THE MANIFEST ACTUALLY DECLARED, for args.json. --seeds is only a fallback,
# so a reader who sees "500000-500009" there and infers the training set is wrong by
# however many structures declared their own deeper range.
_REALISED_SEED_DEPTHS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
import label_index as _LI
sys.path.insert(0, os.path.join(ROOT, "phases"))
import centred_pae as _CPAE      # the centred PAE term: loss, bin centres, group helper
import phase_k_preflight_cover as _PFC   # which STRUCTURES an alignment marker vouches for
print = functools.partial(print, flush=True)

TERMS = ("pae_loss", "loss")


# THE COMMIT THIS PROCESS IS ACTUALLY RUNNING, read once at import and never again.
#
# It used to be read at save time, which is wrong in the one case that matters: run 9mfb4y launched
# at 1aedd04b, HEAD moved four commits while it ran, and resume_ep3.pt therefore recorded commit
# 7b744e7a for weights produced entirely by 1aedd04b's code. Python had the old module in memory;
# only the git working tree had moved. A provenance field that reports the tree instead of the
# running code is worse than no field, because it will be believed.
_COMMIT_AT_START = None


def cache_dirs(fold, labels, cache_suffix):
    """THE ONE RESOLUTION of --fold / --labels / --cache-suffix. Returns
    (roots, trunk_subdir, label_subdir, label_dirs).

    WHY IT IS A FUNCTION AND NOT THREE EXPRESSIONS. The trainer, phase_k_eval and the check that
    the 15-candidate cache resolves at all each need the same answer, and the literal "trunks"
    used to be written out at three sites in this file alone. A second spelling of this is how a
    scoring pass ends up reading trunks/ while the training run reads trunks15/, which no number
    either of them writes would reveal.

    PER ROOT. --fold takes a comma-separated list, so the label default is built per root rather
    than by joining the subdirectory onto the whole string -- which appended it to the LAST root
    only and left the first one looking for its labels in itself.
    """
    roots = [r.strip() for r in str(fold).split(",") if r.strip()]
    tsub, lsub = f"trunks{cache_suffix}", f"labels{cache_suffix}"
    ldirs = ([x.strip() for x in str(labels).split(",") if x.strip()] if labels
             else [os.path.join(r, lsub) for r in roots])
    return roots, tsub, lsub, ldirs


def _git_commit():
    """The commit THIS PROCESS loaded its code from, cached at first call during startup."""
    global _COMMIT_AT_START
    if _COMMIT_AT_START is not None:
        return _COMMIT_AT_START
    import subprocess
    try:
        _COMMIT_AT_START = subprocess.run(
            ["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        _COMMIT_AT_START = "unknown"
    return _COMMIT_AT_START


def head_param_names(model):
    """The parameters FT3 may move, taken from the model's own module tree.

    Not a hand-written list: the confidence head is its own module, so its name prefix is the honest
    definition and a rename upstream surfaces as "no module named *confidence_head" rather than as a
    silently empty optimiser.
    """
    prefixes = [n for n, _m in model.named_modules() if n.endswith("confidence_head")]
    if not prefixes:
        raise SystemExit("STOP: the model has no module named *confidence_head, so the set of "
                         "trainable parameters cannot be established from the module tree.")
    names = [n for n, _p in model.named_parameters()
             if any(n == p or n.startswith(p + ".") for p in prefixes)]
    if not names:
        raise SystemExit(f"STOP: {prefixes} matched no parameters; the optimiser would be empty.")
    return prefixes, names


# Older bundles may carry settings for experiments that have been retired.
_INACTIVE_CHECKPOINT_SETTINGS = {
    'rank_loss': False,
    'rank_cross_seed': False,
    'l2_sp': 0.0,
    'train_only': '',
    'lora_rank': 0,
    'drop_pde': False,
    'pose_inblock': False,
    'pose_inblock_pae': False,
    'frame_direction': False,
    'pose_perblock': False,
    'pose_perblock_tied': False,
    'pose_perblock_share': False,
    'pose_perblock_copy': False,
    'pose_block_terms': '',
    'pose_readout_sites': '',
    'pose_readout_terms': '',
    'pose_mlp': False,
    'pae_row_frac': 0.0,
    'pair_dropout': -1.0,
    'pae_scored_pairs': '',
    'crop_all_poses': False,
    'epoch_balance': False,
    'token_keep_union': -1.0,
    'token_keep_other': -1.0,
    'pae_entropy': 0.0,
    'pae_balance_accept': 0.0,
    'pae_tm_weight': False,
    'tm_centered': False,
    'tm_centered_per_seed': False,
    'structures_per_step': 0,
}


def resume_adamw_state(bundle, saved_names, live_names, parameters):
    """Filter an ordered single-group AdamW checkpoint by parameter name."""
    state = bundle["opt"]
    if list(bundle["head"]) != saved_names:
        raise ValueError("The checkpoint head order differs from the original optimizer parameter order")
    if bundle.get("optimizer_parameters", saved_names) != saved_names:
        raise ValueError("The checkpoint disagrees with its recorded optimizer parameter order")
    if len(state["param_groups"]) != 1:
        raise ValueError("Expected the trainer's single AdamW parameter group")
    group = state["param_groups"][0]
    ids = group["params"]
    if len(ids) != len(saved_names) or len(set(ids)) != len(ids):
        raise ValueError("Saved AdamW parameter IDs do not match the checkpoint head")
    moments = state["state"]
    if not moments or not moments.keys() <= set(ids):
        raise ValueError("Saved AdamW moments are missing or refer to unknown parameters")
    id_by_name = dict(zip(saved_names, ids))
    removed = set(saved_names) - set(live_names)
    if [name for name in saved_names if name not in removed] != live_names:
        raise ValueError("The remaining trainable parameters changed order")
    for name, param_id in id_by_name.items():
        for key in ("exp_avg", "exp_avg_sq"):
            moment = moments.get(param_id, {}).get(key)
            if moment is not None and moment.shape != parameters[name].shape:
                raise ValueError(f"Saved AdamW {key} shape does not match {name}")
    live_ids = [id_by_name[name] for name in live_names]
    return {"param_groups": [dict(group, params=live_ids)],
            "state": {i: moments[i] for i in live_ids if i in moments}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', default=f'{ROOT}/training/fold')
    ap.add_argument('--labels', default='')
    ap.add_argument('--cache-suffix', default='')
    ap.add_argument('--out', default=f'{ROOT}/training/ft3')
    ap.add_argument('--ckpt-dir', default='/home/ebrahim/checkpoint')
    ap.add_argument('--model-name', default='protenix-v2')
    ap.add_argument('--indices', default=f'{ROOT}/training/prep/job_indices.csv')
    ap.add_argument('--bio-dir', default=f'{ROOT}/training/prep/job_bioassembly')
    ap.add_argument('--mmcif-dir', default=f'{ROOT}/training/prep/job_cifs')
    ap.add_argument('--msa-root', default=f'{ROOT}/building_msa/work/mmcif_msa')
    ap.add_argument('--seq-index', default=f'{ROOT}/building_msa/work/pdb_seqs/seq_to_pdb_index.json')
    ap.add_argument('--crop-size', type=int, default=3400)
    ap.add_argument('--alpha-pae', type=float, default=1.0)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--warmup-steps', type=int, default=20)
    ap.add_argument('--lr-decay-start-epoch', type=float, default=0.0)
    ap.add_argument('--lr-decay-end-epoch', type=float, default=0.0)
    ap.add_argument('--lr-decay-shape', default='cosine', choices=['cosine', 'exponential'])
    ap.add_argument('--lr-final', type=float, default=0.0)
    ap.add_argument('--lr-steps', default='')
    ap.add_argument('--accum', type=int, default=256)
    ap.add_argument('--epochs', type=float, default=3.0)
    ap.add_argument('--prefetch-workers', type=int, default=1)
    ap.add_argument('--prefetch-units', type=int, default=0)
    ap.add_argument('--trunk-memmap', action='store_true')
    ap.add_argument('--pae-only', action='store_true')
    ap.add_argument('--trunk-pair-drop', type=float, default=0.0,
                    help='training-only probability of dropping cached trunk pair features')
    ap.add_argument('--local-fingerprint-cache', action='store_true')
    ap.add_argument('--limit-units', type=int, default=0)
    ap.add_argument('--pose-batch-max-tokens', type=int, default=384)
    ap.add_argument('--pose-batch', type=int, default=1)
    ap.add_argument('--extra-poses', default='')
    ap.add_argument('--group-k', type=int, default=0)
    ap.add_argument('--centred-pae-lambda', type=float, default=0.0)
    ap.add_argument('--centred-log', type=int, default=0)
    ap.add_argument('--epoch-cover-all', action='store_true')
    ap.add_argument('--epoch-order', default='shuffle', choices=['shuffle', 'manifest', 'tokens'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seeds', default='500000-500009')
    ap.add_argument('--manifest-selection', default=f'{ROOT}/train_val_splits/cache_train_structures.csv')
    ap.add_argument('--manifest-skip', default='9mx1')
    ap.add_argument('--preload-items', type=int, default=0)
    ap.add_argument('--max-nonfinite', type=int, default=10)
    ap.add_argument('--max-rss-gb', type=float, default=300.0)
    ap.add_argument('--preload-min-free-gb', type=float, default=200.0)
    ap.add_argument('--grad-check-every', type=int, default=25)
    ap.add_argument('--save-every', type=int, default=250)
    ap.add_argument('--mem-log', action='store_true')
    ap.add_argument('--blocks-per-ckpt', type=int, default=1)
    ap.add_argument('--ckpt-token-threshold', type=int, default=0)
    ap.add_argument('--tf32', action='store_true')
    ap.add_argument('--lean-readouts', action='store_true')
    ap.add_argument('--lean-single', action='store_true')
    ap.add_argument('--alpha-confidence', type=float, default=1.0)
    ap.add_argument('--clip-norm', type=float, default=25.0)
    ap.add_argument('--dist-timeout-min', type=float, default=240.0)
    ap.add_argument('--dist-backend', default='gloo', choices=('gloo', 'nccl'))
    ap.add_argument('--sample-ids', default='')
    ap.add_argument('--nsample', type=int, default=5)
    ap.add_argument('--allow-code-drift', action='store_true')
    ap.add_argument('--skip-dead-ops', action='store_true', default=None,
                    help='freeze and bypass all ten shipped dead operations (default for new runs)')
    ap.add_argument('--resume', default='')
    ap.add_argument('--minimal-items', action='store_true')
    ap.add_argument('--alignment-preflight', default='')
    ap.add_argument('--resume-allow-drift', action='store_true')
    ap.add_argument('--resume-strict', action='store_true')
    ap.add_argument('--resume-override', default='')
    ap.add_argument('--resume-note', default='')
    ap.add_argument('--crop-pool', default='')
    ap.add_argument('--crop-log', default='')
    ap.add_argument('--require-replay', default='')
    a = ap.parse_args()
    if not 0 <= a.trunk_pair_drop <= 1:
        ap.error("--trunk-pair-drop must be a probability in [0, 1]")
    if not a.pae_only:
        ap.error("Current confidence-head runs require --pae-only")

    # THE INTENDED CANDIDATE IDS, resolved once, immediately after parsing, so every later check
    # reads one list. Parsed by phase_k_eval.parse_sample_ids -- the SAME function the evaluator
    # uses -- because the trainer and the evaluator disagreeing about which candidate is which is
    # precisely the defect this replaces. Keyed to --nsample: --sample-ids says WHICH, --nsample
    # says HOW MANY, and a run training 15 while calling its depth 5 is wrong everywhere it counts.
    import phase_k_eval as _PKE_IDS
    a.sample_id_list = (_PKE_IDS.parse_sample_ids(a.sample_ids) if a.sample_ids
                        else list(range(a.nsample)))
    if len(a.sample_id_list) != a.nsample:
        raise SystemExit(f"STOP: --sample-ids names {len(a.sample_id_list)} candidate(s) "
                         f"({a.sample_id_list[:4]}...) but --nsample is {a.nsample}. Pass "
                         f"--nsample {len(a.sample_id_list)}.")
    # THE CACHE DIRECTORIES, resolved ONCE through cache_dirs and then only read. Single-root
    # runs -- which is every arm to date -- get the identical --labels string they got before.
    _roots, a.trunk_subdir, a.label_subdir, _ldirs = cache_dirs(a.fold, a.labels, a.cache_suffix)
    # ONE PARSE of --extra-poses, handed to every crop site. A trunk npz stores 5 poses; a 30-pose
    # label describes 25 more in the regenerated batch directories, and slice_cached_unit widens the
    # pose tensor with them because it is the only place that holds the crop's atom mask.
    _xp_specs = tuple(t.strip() for t in str(getattr(a, "extra_poses", "") or "").split(",")
                      if t.strip())
    a.labels = ",".join(_ldirs)

    _lam_c0 = float(getattr(a, "centred_pae_lambda", 0.0) or 0.0)
    if not all(math.isfinite(x) and x >= 0 for x in (_lam_c0, a.alpha_pae, a.alpha_confidence)):
        ap.error("PAE loss weights must be finite and nonnegative")
    standard_active = a.alpha_confidence * a.alpha_pae > 0
    if not (standard_active or _lam_c0 > 0):
        ap.error("At least one PAE loss needs a positive weight")
    _gk0 = int(getattr(a, "group_k", 0) or 0)
    if _lam_c0 != 0.0 or _gk0:
        if _gk0 < 2:
            raise SystemExit(
                f"STOP: --centred-pae-lambda {_lam_c0} needs --group-k >= 2, got {_gk0}. The term "
                f"centres each entry against the mean over its group, so with one sibling the "
                f"residual is identically zero: zero loss everywhere, zero gradient, and the arm "
                f"trains on the standard term alone.")
        if int(a.pose_batch) != _gk0:
            raise SystemExit(
                f"STOP: --group-k {_gk0} with --pose-batch {int(a.pose_batch)}; they must be equal. "
                f"The mean is over the whole group, and a smaller pose batch would split the group "
                f"across separate forwards -- so the mean would be taken over a PART of it, which "
                f"is a different objective, or the siblings' graphs would have to be held across "
                f"forwards to avoid that. Equal is what lets ONE forward carry all K.")
        if _gk0 > int(a.nsample):
            raise SystemExit(
                f"STOP: --group-k {_gk0} exceeds --nsample {int(a.nsample)}; there are not that "
                f"many siblings to draw without replacement.")
        if not a.crop_pool:
            raise SystemExit(
                f"STOP: --group-k {_gk0} needs --crop-pool. The sibling draw gathers pose rows, and "
                f"only the cropped path carries its label coordinates in the same gather; "
                f"uncropped, each sibling would be scored against another pose's label.")
        if _lam_c0 == 0.0:
            # THE CONTROL ARM, AND IT IS SAID OUT LOUD. Same draw, same crop, same batch
            # composition as the centred arms with the term switched off, which is what makes the
            # three comparable -- but grouping on with a zero weight otherwise reads as a mistake.
            print(f"CONTROL ARM: --group-k {_gk0}, --centred-pae-lambda 0.0. Groups are drawn and "
                  f"scored exactly as in the centred arms; the centred term is not computed.",
                  flush=True)


    # CROPPING IS ONLY COHERENT ON THE MINIMAL PATH. The dataset item carries a FULL-SIZE
    # label_dict, so cropping the prediction while the loss reads full-size masks would either
    # raise on a shape or line up by accident and score poses against the wrong residues. The
    # minimal path builds the loss inputs from the same cached label the crop slices, so both
    # sides are cropped together or neither is. THE REFUSAL THAT ENFORCES THIS is in the
    # --crop-pool block below ("--crop-pool needs --minimal-items"); the --crop-margin version
    # that used to stand here went with the flag on 2026-11-13, and the `if False:` husk it left
    # behind -- with a half-deleted message -- is gone too.
    # EXTRA EVAL PASSES, parsed and validated HERE so a typo costs a second rather than surfacing
    # at the first epoch boundary hours in, on three ranks, after a full epoch of training.
    if a.pose_batch > 1:
        # EVERY REASON THIS CAN BE WRONG, CHECKED AT STARTUP RATHER THAN AT POSE 0 OF EPOCH 1.
        if a.nsample % a.pose_batch != 0:
            raise SystemExit(
                f"STOP: --pose-batch {a.pose_batch} does not divide --nsample {a.nsample}. The "
                f"groups would be ragged ({a.nsample // a.pose_batch} full and one short), and "
                f"since each group contributes one sample-mean scaled by its own size, the poses "
                f"in the short group would carry a different weight from the rest.")
        if a.pose_batch > a.nsample:
            raise SystemExit(f"STOP: --pose-batch {a.pose_batch} exceeds --nsample {a.nsample}; "
                             f"only poses of ONE unit may share a forward, because the trunk is "
                             f"the thing being reused.")
        if not a.crop_pool:
            raise SystemExit("STOP: --pose-batch > 1 needs a crop. Poses of one unit share a "
                             "token count either way, but the cropped label path is the only one "
                             "that slices labels by RANGE; uncropped goes through "
                             "BC.minimal_loss_inputs, which takes a single pose index.")
    if a.crop_pool:
        if not os.path.isdir(a.crop_pool):
            raise SystemExit(f"STOP: --crop-pool {a.crop_pool} is not a directory. Build it with "
                             f"run_logging/select_crop_pool.py")
        if not a.minimal_items:
            raise SystemExit("STOP: --crop-pool needs --minimal-items, for the same reason "
                             "--crop-margin does: the full dataset item carries FULL-SIZE arrays "
                             "that the crop never reaches.")
    _USE_CROP = bool(a.crop_pool)

    # _CROP_TOK_DIGEST IS GONE WITH --crop-tokens. It hashed the mask file's contents so a
    # rebuild under the same name could not resume as 'unchanged'. The crop pool's own
    # identity is covered by crop_pool in the resume guard plus the rel labels' manifest
    # digest, so nothing is left unverified by removing it.
    # A THRESHOLD WITH NOTHING TO TURN OFF IS A NO-OP THAT READS LIKE A SETTING. With
    # --blocks-per-ckpt 0 every unit is already uncheckpointed, so the rule would select between
    # "off" and "off" and the run would look configured when it is not.
    if a.ckpt_token_threshold > 0 and not a.blocks_per_ckpt:
        raise SystemExit(
            "STOP: --ckpt-token-threshold needs --blocks-per-ckpt > 0. With checkpointing already "
            "off for every unit the threshold selects between off and off, which changes nothing "
            "and hides that it changed nothing.")
    # PARSED AT STARTUP, NOT AT THE FIRST STEP. A malformed --lr-steps would otherwise surface
    # minutes in, on three ranks, after the model is built.
    try:
        # IMPORTED HERE, not relied on from later. `import lr_schedule as _LRS` happens ~850 lines
        # below, so using _LRS during startup validation raised UnboundLocalError on every rank
        # before pose 0. Caught by launching and reading epoch 1, which is what epoch 1 is for.
        import lr_schedule as _LRS0
        _LR_STEPS = tuple(_LRS0.parse_lr_steps(a.lr_steps)) if a.lr_steps else ()
    except ValueError as _e:
        raise SystemExit(f"STOP: {_e}")
    if _LR_STEPS and a.lr_final > 0:
        print(f"  NOTE: --lr-steps overrides --lr-final {a.lr_final:g} and the decay window; "
              f"the staircase is what runs.")
    if a.ckpt_token_threshold < 0:
        raise SystemExit("STOP: --ckpt-token-threshold cannot be negative.")


    if a.crop_log and not a.crop_pool:
        raise SystemExit("STOP: --crop-log was given but --crop-pool is unset, so nothing is "
                         "cropped.")

    # PIN THE COMMIT NOW, before any work, so every bundle this process writes records the code it
    # is running rather than whatever HEAD has become hours later. Caching it lazily at the first
    # epoch boundary was not enough: that is hours in, and the tree can already have moved.
    _git_commit()


    if os.environ.get("LAYERNORM_TYPE") != "openfold":
        raise SystemExit("STOP: set LAYERNORM_TYPE=openfold. Without it the trunk's coordinates are "
                         "silently NaN -- phase_j_replay.py's guard fired on this first.")

    if a.require_replay != "skip":
        if not a.require_replay:
            raise SystemExit(
                "STOP: --require-replay not given. Run\n"
                "  CUDA_VISIBLE_DEVICES=0 LAYERNORM_TYPE=openfold python phases/phase_j_replay.py "
                "--unit <pdb>/free_<seed> > replay.log\n"
                "and pass that log, or pass --require-replay skip with a reason recorded.")
        if not os.path.exists(a.require_replay):
            raise SystemExit(f"STOP: no replay result at {a.require_replay}")
        txt = open(a.require_replay).read()
        if "PASS:" not in txt:
            raise SystemExit(f"STOP: {a.require_replay} does not say PASS. Cached training would be "
                             f"optimising something other than FT3.")
        print(f"replay gate: PASS ({a.require_replay})")

    import torch
    if getattr(a, "tf32", False):
        # BOTH SWITCHES. allow_tf32 covers cuBLAS; set_float32_matmul_precision covers the ATen
        # matmul path, and setting only one leaves half the matmuls in fp32 -- which would have
        # looked like "tf32 did nothing" rather than like a half-applied flag.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"TF32: ON. matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
              f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32} "
              f"float32_matmul_precision={torch.get_float32_matmul_precision()} "
              f"-- NOT bit-identical to an fp32 run; every arm of a comparison must match.")
    import phase_j_dataset as DS
    import phase_j_build_cache as BC
    import phase_j_rescore_cache as RC
    from protenix.model.loss import PAELoss
    from protenix.utils.permutation.permutation import SymmetricPermutation

    os.makedirs(a.out, exist_ok=True)

    # ---- MULTI-GPU: SYNCHRONOUS REPLICAS, NOT DistributedDataParallel ----
    #
    # DDP wraps a module's forward, and ours is RC.confidence(model, configs, ...) over a FROZEN
    # trunk. DDP's hooks would both fight that custom call and expect gradients for the 444M
    # parameters that deliberately have none. So every rank holds an identical replica -- same
    # checkpoint, hence identical initial parameters -- and only the HEAD gradients are summed
    # across ranks before each step.
    #
    # WHY A SUM AND NOT A MEAN. Each pose is already scaled by the global accumulation at
    # backward(), so summing the ranks' accumulated gradients reconstructs exactly the mean over all
    # --accum poses that one GPU would have computed. After the all-reduce every rank holds
    # bit-identical gradients, so the clip, the non-finite decision, the AdamW state and therefore
    # the parameters stay in lockstep with no further communication and no parameter broadcast.
    #
    # RANKS MUST TAKE THE SAME NUMBER OF STEPS or they deadlock on the all-reduce. That is enforced
    # two ways: shards are whole structures truncated to an equal count (shard_by_structure), and
    # each unit is asserted to hold the same number of poses as every other.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    dist = None
    if world > 1:
        import torch.distributed as dist
        import datetime
        dist.init_process_group(backend=a.dist_backend,
                                timeout=datetime.timedelta(minutes=a.dist_timeout_min))
        torch.cuda.set_device(local_rank)
        print(f"[rank {rank}/{world}] cuda:{local_rank} backend={a.dist_backend} "
              f"timeout={a.dist_timeout_min:.0f} min", flush=True)
    dev = torch.device(f"cuda:{local_rank}") if world > 1 else torch.device("cuda")

    # The effective batch is what the ranks actually sum to, which is not --accum when the world
    # size does not divide it. It is reported rather than silently assumed, and it is what the loss
    # is scaled by, so the gradient is a true mean over the poses that contributed.
    # THE STEP IS K WHOLE STRUCTURES, ONE SEED OF EACH PER RANK. Every seed of a structure crops
    # to the IDENTICAL token count -- the interface crop is defined on the ground-truth interface,
    # not on the predicted pose, and 0 of 488 structures disagree across their ten seeds -- so
    # giving each rank one seed of the same K structures makes the per-step work equal across
    # ranks BY CONSTRUCTION rather than on average. --accum is honoured as a REQUEST: K is the
    # nearest whole number of structures to it.
    structs_per_step = max(
        1, int(round(a.accum / float(world * a.nsample))))
    accum_local = structs_per_step * a.nsample
    accum_eff = accum_local * world
    print(f"  accum: {a.accum} requested -> K={structs_per_step} structure(s)/step x {world} "
          f"rank(s) x {a.nsample} pose(s) = {accum_eff} poses per step ({accum_local}/rank)")
    _t_cuda = time.time()
    try:
        model, configs = RC.build_model(a.ckpt_dir, a.model_name, dev)
    except Exception as _e:                       # noqa: BLE001
        # The traceback alone cost us the diagnosis last time. Say what the device state was at
        # the moment it failed, then re-raise unchanged so the caller's handling is untouched.
        print(f"  CHILD BUILD FAILED after {time.time() - _t_cuda:.2f}s: "
              f"{type(_e).__name__}: {_e}", flush=True)
        try:
            import torch as _t
            print(f"  at failure: device_count={_t.cuda.device_count()} "
                  f"is_available={_t.cuda.is_available()} "
                  f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}", flush=True)
        except Exception:                         # noqa: BLE001
            pass
        raise
    configs.train_confidence_only = True
    configs.loss.weight.alpha_pae = float(a.alpha_pae)
    configs.loss.weight.alpha_confidence = float(a.alpha_confidence)

    # THE HEAD WE ARE TRAINING MUST BE IN TRAINING MODE.
    #
    # build_model() comes from phase_j_rescore_cache, which exists to RESCORE, so it ends with
    # model.eval(). Training through it left confidence_head.training == False, and Protenix's
    # confidence head has an inference-only memory optimisation keyed on exactly that flag
    # (modules/confidence.py:233): above PROTENIX_CONF_OFFLOAD_TOKENS tokens (default 2000) and when
    # `not self.training`, it moves pae and pde to the CPU and empties the cache. The loss then gets
    # two of its four logit tensors on the CPU while the labels are on the GPU and dies inside
    # Protenix's PDE loss as "cuda:2 and cpu" -- pointing at the loss rather than at the mode flag.
    # Data-dependent, so it killed two runs 20-24 min in, once the shuffle reached a structure over
    # 2000 tokens (9dzf).
    #
    # Switching the mode changes NO ARITHMETIC, which is why the steps already taken were valid:
    # the head's four Dropout modules all have p=0 and it holds no BatchNorm, so train() and eval()
    # compute the same function. The trunk stays in eval, which is what FT3 requires.
    model.confidence_head.train()
    from trunk_pair_drop import TrunkPairDrop
    pair_drop = TrunkPairDrop(a.trunk_pair_drop, a.seed, rank)
    if a.trunk_pair_drop:
        import inspect
        if "use_embedding" not in inspect.signature(model.confidence_head.forward).parameters:
            raise SystemExit("The confidence head must support use_embedding for --trunk-pair-drop")
        print(f"Trunk pair drop {a.trunk_pair_drop:g} per training blueprint")

    # ACTIVATION CHECKPOINTING ON THE HEAD'S PAIR STACK. Set here rather than at construction,
    # because build_model comes from the rescoring helper. PairformerStack reads this attribute at
    # forward time and ignores it when grad is off, so the evaluator is unaffected.
    # 0 DISABLES IT, rather than silently leaving whatever the config set. The first version was
    # `if a.blocks_per_ckpt:`, which skipped the assignment on 0 -- and Protenix's config already
    # sets blocks_per_ckpt=1, so checkpointing was ALWAYS on, --blocks-per-ckpt 1 was a no-op, and
    # --blocks-per-ckpt 0 did not turn it off. Every conclusion drawn about what checkpointing cost
    # or saved was drawn from two identical configurations.
    model.confidence_head.pairformer_stack.blocks_per_ckpt = (a.blocks_per_ckpt
                                                              if a.blocks_per_ckpt else None)
    _nblk = len(getattr(model.confidence_head.pairformer_stack, "blocks", []) or [])
    print(f"pair stack: {_nblk} block(s), blocks_per_ckpt="
          f"{model.confidence_head.pairformer_stack.blocks_per_ckpt}, chunking off")
    print(f"confidence_head.training = {model.confidence_head.training} "
          f"(trunk stays eval; train_confidence_only={configs.train_confidence_only})")
    if a.lean_readouts:
        import lean_readouts
        _lr_sha = lean_readouts.install(model, pae_only=a.pae_only)
        print(f"LEAN READOUTS: pde, pLDDT and resolved are NOT COMPUTED. "
              f"memory_efficient_forward pinned at {_lr_sha[:16]}")
    # THE COMPUTE THAT FED THE DEAD READOUTS, which --lean-readouts did not touch. See
    # lean_readouts.drop_single_pathway for why z never depends on s and why this is an attribute
    # flip rather than a rebuild. MUST run after install(), because install() refuses to be the top
    # of the patch chain and this reads the same module tree.
    _dead_head = []
    if a.lean_single:
        import lean_readouts as _LS
        if not (a.lean_readouts and a.pae_only):
            raise SystemExit(
                "STOP: --lean-single requires --lean-readouts AND --pae-only. It turns off the "
                "pairformer's single track, which is what feeds pLDDT and resolved; without both "
                "of those the two heads ARE trained and would be trained against a representation "
                "that is no longer updated -- silently, since the shapes still line up.")
        _n_blk, _n_dead = _LS.drop_single_pathway(model)
        _dead_head = _LS.dead_head_params(model.confidence_head, single_dropped=True)
        print(f"LEAN SINGLE: attention_pair_bias and single_transition are NOT CALLED in "
              f"{_n_blk} pairformer block(s) (c_s set to 0; the modules stay in the tree, so the "
              f"checkpoint's key set is unchanged). {_n_dead/1e6:.3f}M head parameter(s) across "
              f"{len(_dead_head)} tensor(s) now provably receive no gradient; they are dropped "
              f"from the optimiser below. PairformerBlock.forward pinned at "
              f"{_LS.PINNED_BLOCK_SHA[:16]}, PairformerStack.forward at "
              f"{_LS.PINNED_STACK_SHA[:16]}")
    pae_loss = PAELoss(**configs.loss.pae)
    standard_weight = a.alpha_confidence * a.alpha_pae
    print(f"Standard PAE weight {standard_weight:g}, centred PAE weight {_lam_c0:g}")
    # THE CENTRED TERM'S STATE. _centres is the PAE bin centres, built once on the device the
    # first group needs them on; _cstat accumulates the diagnostics --centred-log prints, so the
    # arm reports whether the term had signal rather than only that it had a value.
    _centres_c = {"t": None}
    _cstat = {"n": 0, "loss": 0.0, "vfrac": 0.0, "sdp": 0.0, "sdt": 0.0, "corr": 0.0, "ncorr": 0,
              # EPOCH-BOUNDARY SNAPSHOTS. n/loss are cumulative over the whole run, so a per-epoch
              # mean has to difference against where the epoch started.
              "ep_n0": 0, "ep_loss0": 0.0,
              # EVERY GROUP'S VALUE, not every 50th. --centred-log gates only the PRINT: the
              # centred term is computed and trained on for every group, but the run.log lines were
              # the only record of it, so an epoch of 2,626 groups per rank left 2,626/50 = 52
              # samples per rank (104-106 across two ranks, against 5,252 standard-PAE rows). A
              # median over 2% of groups swings with WHICH structures happened to land on the
              # stride, and the term's magnitude tracks structure scale (corr +0.79 with sd_true),
              # so that subsample was most of the epoch-to-epoch noise in the centred curve.
              "fh": None, "w": None}
    _pae_keep = {"sq_list": [], "pm_list": []}
    if _lam_c0 != 0.0:
        calculate_label = pae_loss.calculate_label

        def _capture_calc(*args, **kw):
            # ONE ENTRY PER POSE, APPENDED. The standard PAE loss is now evaluated once per sibling
            # against that sibling's own label, so this hook fires K times per group and the centred
            # term wants all K. Overwriting (the earlier single-slot version) would have left it
            # holding only pose K-1's error and masked pairs -- and still produced a finite loss,
            # which is the failure mode worth guarding against rather than a crash.
            sq, bins, pm = calculate_label(*args, **kw)
            _pae_keep["sq_list"].append(sq)
            _pae_keep["pm_list"].append(pm)
            return sq, bins, pm

        pae_loss.calculate_label = _capture_calc
        print("CENTRED PAE: calculate_label capture installed (no scored-pair mask; the term's "
              "domain is every valid pair in the crop).", flush=True)


    _step_poses = [accum_local]
    _step_poses_g = [accum_eff]
    # THE COSINE HORIZON, in optimiser steps, filled in just before train_loop from the same
    # `_expect` the startup banner prints. A list because train_loop closes over it and the value
    # is not known until the unit list has been flattened and sharded.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lr_schedule as _LRS
    _lr_horizon = [0]
    # STEPS PER EPOCH THE HORIZON WAS CALIBRATED FROM, 0 when cross-seed packing is not in use.
    # build_epoch_cross_seed compares its own packing against it every epoch.
    from dead_ops import RESUME_OPS, SHIPPED_OPS, check_training, skip_verified, verified_modules

    _b = None
    prior_dead_ops = set()
    if a.resume:
        if not os.path.isfile(a.resume):
            raise SystemExit(f"STOP: no resume bundle at {a.resume}")
        _b = torch.load(a.resume, map_location="cpu", weights_only=False)
        if not isinstance(_b, dict) or not {"head", "opt", "epoch", "step"} <= _b.keys():
            raise SystemExit(f"STOP: {a.resume} is not an optimizer resume bundle.")
        prior_dead_ops = set((_b.get("guard") or {}).get("dead_ops", ()))
        if not prior_dead_ops <= SHIPPED_OPS:
            raise SystemExit("The checkpoint freezes operations outside the supported head.")

    prefixes, trainable = head_param_names(model)
    if _dead_head:
        _dead_abs = {f"{prefixes[0]}.{n}" for n in _dead_head}
        _before_n, _before_p = len(trainable), sum(
            p.numel() for n, p in model.named_parameters() if n in set(trainable))
        trainable = [n for n in trainable if n not in _dead_abs]
        if not trainable:
            raise SystemExit(
                "STOP: --lean-single left the trainable set EMPTY. Every tensor --train-only or "
                "LoRA selected is one nothing reads under --pae-only, so the run would report "
                "success while training nothing. Widen --train-only or drop --lean-single.")
        _after_p = sum(p.numel() for n, p in model.named_parameters() if n in set(trainable))
        print(f"--lean-single: {_before_n - len(trainable)} of {_before_n} trainable tensor(s) "
              f"dropped from the optimiser as provably gradient-free "
              f"({(_before_p - _after_p)/1e6:.3f}M of {_before_p/1e6:.3f}M parameters, "
              f"{100.0 * (_before_p - _after_p) / max(1, _before_p):.2f}%). The remaining "
              f"{len(trainable)} tensor(s) / {_after_p/1e6:.3f}M parameters are the EFFECTIVE "
              f"capacity -- which is what the line below now prints.")
    parameters = dict(model.named_parameters())
    if _b is not None:
        old_prefixes = tuple(f"{prefixes[0]}.{name}." for name in prior_dead_ops)
        saved_names = [name for name in trainable if not name.startswith(old_prefixes)]
        if list(_b["head"]) != saved_names:
            raise SystemExit("The resume checkpoint parameter set or order differs from this head.")
        frozen = _b.get("frozen_dead_head", {})
        expected_frozen = {name for name in parameters if name.startswith(old_prefixes)}
        if "frozen_dead_head" in _b and frozen.keys() != expected_frozen:
            raise SystemExit("The resume checkpoint has an inconsistent set of frozen parameters.")
        # Evaluate the loaded checkpoint. In particular, the two learned triangle operations
        # must keep their trained weights while we verify the eight legacy candidates.
        with torch.no_grad():
            for name, tensor in {**_b["head"], **frozen}.items():
                if parameters[name].shape != tensor.shape:
                    raise SystemExit(f"The resume checkpoint has the wrong shape for {name}.")
                parameters[name].copy_(tensor)

    if _b is None:
        candidates = required = SHIPPED_OPS
    elif prior_dead_ops:
        candidates = required = prior_dead_ops
    else:
        candidates, required = RESUME_OPS, frozenset()
    zero_modules = verified_modules(
        model.confidence_head, configs.triangle_multiplicative, configs.triangle_attention,
        candidates=candidates, required=required)
    zero_prefixes = tuple(f"{prefixes[0]}.{name}." for name in zero_modules)
    frozen_names = [name for name in parameters if name.startswith(zero_prefixes)]
    trainable = [name for name in trainable if not name.startswith(zero_prefixes)]
    a.skip_dead_ops = bool(zero_modules)
    print(f"Frozen dead ops ({len(zero_modules)}): {', '.join(sorted(zero_modules))}")
    if _b is not None:
        newly_frozen = sorted(set(zero_modules) - prior_dead_ops)
        if newly_frozen:
            print(f"Resume verified {len(newly_frozen)} formerly trainable dead operations. "
                  "Their optimizer slots will be removed by name.")
    head_ids = {id(p) for n, p in model.named_parameters() if n in set(trainable)}
    n_head = sum(p.numel() for n, p in model.named_parameters() if n in set(trainable))
    n_all = sum(p.numel() for _n, p in model.named_parameters())
    print(f"trainable: {len(trainable)} tensor(s), {n_head/1e6:.1f}M of {n_all/1e6:.1f}M parameters "
          f"({n_head/n_all:.1%}), under {prefixes}")
    for n, p in model.named_parameters():
        p.requires_grad_(id(p) in head_ids)


    zero_calls = skip_verified(zero_modules)

    _head_names = {n for n, _p in model.named_parameters()
                   if any(n == pr or n.startswith(pr + ".") for pr in prefixes)}

    def _head_ckpt_tensors():
        """Save the head using Protenix parameter names."""
        return {n: pp.detach().cpu() for n, pp in model.named_parameters()
                if n in _head_names}

    # -------------------------------------------------------------------------------------------

    # NO EXPERIMENT TRACKER. Runs are recorded by the files this script already writes --
    # trajectory.csv, metric_ep<N>.json, args.json -- and rendered by run_logging/render_report.py.
    # wandb was removed on 2026-10-16 at the user's direction: it needed an account, it put the
    # record somewhere the repo cannot read, and instrumenting the trainer for a viewer means a
    # restart whenever the viewer changes. The records outlive whatever reads them.

    # ---- THE MANIFEST COMES FROM THE FROZEN SELECTION, NOT FROM WHATEVER FILES EXIST ----
    # GLOBBING THE LABEL DIRECTORY CANNOT ESTABLISH COMPLETENESS. It did: the manifest was built by
    # globbing *.npz and then checking that each DISCOVERED label had a trunk, so a label that was
    # never written simply did not appear and the training set shrank with no error. Review round 8.
    # The population is now the selection csv times the seed range, minus named exclusions, and a
    # missing label is fatal.
    roots, _tsub, _lsub, label_dirs = cache_dirs(a.fold, a.labels, a.cache_suffix)
    for r in roots:
        if not os.path.isdir(r):
            raise SystemExit(f"STOP: --fold root {r} does not exist")
    # THE REDIRECTED DIRECTORIES MUST EXIST, AND SAYING SO HERE IS THE WHOLE POINT OF THE FLAG.
    # Without this the only symptom of a misspelled --cache-suffix is the per-unit completeness
    # STOP further down, which names missing UNITS and reads as "the cache was never built" --
    # sending the reader to rebuild a cache that is already there under another name. Worse, if a
    # run were ever given several roots and only one carried the suffixed directory, the units in
    # the others would resolve against whatever else matched and the arm would train on a mixture
    # of 15- and 5-candidate units with nothing in the log to show it.
    if a.cache_suffix:
        _absent = [os.path.join(r, a.trunk_subdir) for r in roots
                   if not os.path.isdir(os.path.join(r, a.trunk_subdir))]
        _absent += [d for d in label_dirs if not os.path.isdir(d)]
        if _absent:
            raise SystemExit(
                f"STOP: --cache-suffix {a.cache_suffix!r} selects trunks{a.cache_suffix}/ and "
                f"labels{a.cache_suffix}/ under each --fold root, and {len(_absent)} of them do "
                f"not exist: {_absent}.\n"
                f"  This run will NOT fall back to trunks/ or labels/. Build the suffixed cache "
                f"(run_logging/build_overfit20_cache15.py for suffix 15), name the root that "
                f"carries it, or drop --cache-suffix to train on the original caches.")
        print(f"cache: reading {a.trunk_subdir}/ and {a.label_subdir}/ under "
              f"{len(roots)} root(s) -- NOT trunks/ or labels/")
    lo_s, hi_s = (int(x) for x in a.seeds.split("-"))
    skip = {x.strip().lower() for x in a.manifest_skip.split(",") if x.strip()}
    with open(a.manifest_selection) as fh:
        _sel_rows = list(csv.DictReader(fh))
    sel_pdbs = [r["pdb"].strip().lower() for r in _sel_rows]
    # THE TOKEN COUNT, KEPT THIS TIME. It was parsed and discarded, which left --epoch-order no
    # way to sort by size -- so "manifest" order silently meant whatever order `flat` happened to
    # be in, which is sorted by pdb. Absent or non-numeric `tokens` is simply missing here and
    # sorts first, named by the builder rather than guessed at.
    _sel_tokens = {r["pdb"].strip().lower(): int(r["tokens"])
                   for r in _sel_rows if str(r.get("tokens", "")).strip().isdigit()}
    # A PER-STRUCTURE SEED SET, because the population is no longer uniform in depth. 437
    # structures carry seeds 500000-500014 and 416 carry 500000 alone -- their other trunks were
    # reclaimed on 2026-11-04 -- so a cross product with ONE range is wrong for whichever group it
    # is not describing, and the incompleteness guard below then refuses the whole run for being
    # the shape it is meant to be. An optional `seeds` column in --manifest-selection declares each
    # structure's own depth; a row without one falls back to --seeds, so every existing arm's
    # selection csv keeps its exact present meaning.
    #
    # DECLARED, NOT DISCOVERED, and that is the whole point of this file. Globbing the trunks would
    # make a lost unit look like a smaller training set instead of an error, which is the defect
    # review round 8 removed. The seeds column is a contract: if it names a seed with no label or
    # no trunk, the run stops.
    def _parse_seed_field(txt, who):
        """'500000-500014' or '500000,500003' or a mix -> a set of ints."""
        out = set()
        for part in str(txt).replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part.lstrip("-"):
                try:
                    lo, hi = (int(x) for x in part.split("-"))
                except ValueError:
                    raise SystemExit(f"STOP: {who} seed field {part!r} is not lo-hi")
                if hi < lo:
                    raise SystemExit(f"STOP: {who} seed range {part!r} runs backwards")
                out |= set(range(lo, hi + 1))
            else:
                try:
                    out.add(int(part))
                except ValueError:
                    raise SystemExit(f"STOP: {who} seed field {part!r} is not an integer")
        if not out:
            raise SystemExit(f"STOP: {who} has an empty `seeds` field; remove the column or name "
                             f"the seeds, but do not declare a structure with no depth")
        return out

    _seed_col = {}
    for _r in _sel_rows:
        _p = _r["pdb"].strip().lower()
        _txt = str(_r.get("seeds", "") or "").strip()
        if _txt:
            _seed_col[_p] = _parse_seed_field(_txt, f"{a.manifest_selection}:{_p}")
    want = [(p, sd) for p in sel_pdbs if p not in skip
            for sd in sorted(_seed_col.get(p) or range(lo_s, hi_s + 1))]
    if _seed_col:
        _depths = collections.Counter(len(_seed_col.get(p) or range(lo_s, hi_s + 1))
                                      for p in sel_pdbs if p not in skip)
        globals()["_REALISED_SEED_DEPTHS"] = dict(sorted(_depths.items()))
        print(f"manifest: per-structure seed depths from {a.manifest_selection}: "
              f"{dict(sorted(_depths.items()))} "
              f"({len(_seed_col)} of {len(sel_pdbs)} row(s) declare `seeds`)")
    print(f"manifest: {len(sel_pdbs)} selected structure(s) minus {sorted(skip) or 'none'} "
          f"x seeds {lo_s}-{hi_s} (fallback for rows with no `seeds` column) = {len(want)} "
          f"intended unit(s), from {a.manifest_selection}")

    manifest, no_label, no_trunk = [], [], []
    for pdb, sd in want:
        arm_seed = f"free_{sd}"
        lp = next((os.path.join(d, pdb, f"{arm_seed}.npz") for d in label_dirs
                   if os.path.exists(os.path.join(d, pdb, f"{arm_seed}.npz"))), None)
        if lp is None:
            no_label.append(f"{pdb}/{arm_seed}"); continue
        cands = [os.path.join(r, a.trunk_subdir, pdb, f"{arm_seed}.npz") for r in roots
                 if os.path.exists(os.path.join(r, a.trunk_subdir, pdb, f"{arm_seed}.npz"))]
        if not cands:
            no_trunk.append(f"{pdb}/{arm_seed}"); continue
        manifest.append((pdb, lp, cands))        # ALL candidates; provenance picks below
    if no_label or no_trunk:
        raise SystemExit(
            f"STOP: the training set is INCOMPLETE.\n"
            f"  {len(no_label)} intended unit(s) have no label, e.g. {no_label[:5]}\n"
            f"  {len(no_trunk)} have no trunk under {[os.path.join(r, a.trunk_subdir) for r in roots]}, "
            f"e.g. {no_trunk[:5]}\n"
            f"  Build them, or name a deliberate exclusion in --manifest-skip and record it in "
            f"docs/build_cache_exclusions.md.")

    bypdb = {}
    for pdb, lp, cands in manifest:
        bypdb.setdefault(pdb, []).append((lp, cands))
    order = sorted(bypdb)
    rng = random.Random(a.seed)
    rng.shuffle(order)
    for pp in order:
        rng.shuffle(bypdb[pp])
    flat = [(pp, lp, cands) for pp in order for lp, cands in bypdb[pp]]
    if a.limit_units:
        flat = flat[:a.limit_units]
    _manifest_digest = hashlib.sha256(
        "\n".join(f"{p}/{os.path.basename(lp)}" for p, lp, _c in sorted(flat)).encode()
    ).hexdigest()[:16]
    print(f"  manifest digest {_manifest_digest} over {len(flat)} unit(s)")
    # THE PREFLIGHT IS REQUIRED, AND IT MUST BE THIS POPULATION'S. A marker from a different
    # manifest proves nothing about the structures this run will train on.
    # UNCONDITIONAL NOW, NOT GATED ON --minimal-items. The dataset-item path is gone, so the
    # minimal path is the ONLY path and check_alignment can no longer run per structure. Leaving
    # this behind the flag meant omitting --minimal-items silently dropped the alignment check
    # altogether instead of falling back to the per-structure one that used to exist.
    if not a.alignment_preflight:
        raise SystemExit(
            "STOP: --alignment-preflight is REQUIRED. It is not conditional on "
            "--minimal-items: the full dataset-item path is gone, so the minimal path is the "
            "only path and check_alignment can no longer run per structure. Omitting "
            "--minimal-items does NOT avoid this -- the message used to say it did, and that "
            "cost a launch attempt. check_alignment is what proves the trunk's features agree "
            "atom for atom with the dataset's, the one failure that would pair a pose with "
            "another molecule's label. Run:\n"
            "  phases/phase_k_alignment_preflight.py --out <marker>\n"
            "and pass that marker.")
    if not os.path.exists(a.alignment_preflight):
        raise SystemExit(f"STOP: no alignment preflight marker at {a.alignment_preflight}")
    _pf = json.load(open(a.alignment_preflight))
    # A SUPERSET MARKER AUTHORISES A SUBSET RUN, which exact digest equality cannot express.
    # Raised by the owner: a memory probe or a --limit-units benchmark builds a SHORT manifest,
    # so its digest differs from the full marker's and the run was refused -- even though a
    # marker proving alignment for 851 structures plainly vouches for the 2 a probe touches.
    # That made short runs impossible and blocked re-measuring --ckpt-token-threshold for a new
    # population, which is what let an OOM reach 2.6 h into an epoch.
    #
    # THE SUBSET TEST IS BY NAME AND STRICTER THAN THE DIGEST, not looser: every structure this
    # run will train must appear in the marker's `checked` list, and the marker must still
    # record ok and complete. A marker with no `checked` list cannot be used this way and falls
    # back to requiring digest equality, so an old marker never silently authorises more than
    # it did before.
    # THE MARKER ALREADY PROVES THIS WITHOUT A NAME LIST, which is the cheap version I missed
    # first. `complete: true` means the preflight checked EVERY structure in the selection it
    # names, after that selection's skips. So a run using the SAME --manifest-selection and the
    # SAME --manifest-skip is necessarily a subset of what was checked, whatever subset of UNITS
    # it walks. No per-structure list is needed and no rebuild of the marker is needed; I
    # regenerated one for 20 minutes of CPU, competing with a live trainer, before noticing.
    #
    # The `checked` list the preflight now also writes is a strictly tighter check and is used
    # when present -- it covers the case of a run whose selection differs but whose structures
    # happen to be covered. Reading it, and recomputing the set for an older marker that has
    # none, lives in phase_k_preflight_cover.marker_cover; that file explains why the marker's
    # claim is per-structure and what makes the recomputation evidence rather than assertion.
    _run_pdbs = {p for p, _lp, _c in flat}

    def _skipset(txt):
        return {x.strip().lower() for x in (txt or "").split(",") if x.strip()}

    # A WIDER SKIP LIST OVER THE SAME SELECTION IS STILL A SUBSET, which equality cannot see.
    # The marker is `complete` over (selection - its own skip). This run trains
    # (selection - this run's skip). So whenever the run's skip set CONTAINS the marker's,
    # the run's structures are a subset of what was checked -- set algebra, not a heuristic:
    #     run_skip >= pf_skip  =>  (sel - run_skip) <= (sel - pf_skip) = checked
    #
    # THE CASE THAT FORCED IT: ten structures were excluded for not fitting uncropped, so the
    # skip went from '9mx1,4zto,9q5m' to that plus ten names. Same selection, 841 of the 851
    # already-checked structures, and the digest changed -- so this refused a marker that
    # plainly vouched for every structure in the run. Equality of the skip STRING is also
    # order- and whitespace-sensitive, which would refuse a reordered list of identical names.
    #
    # STRICTLY NARROWER THAN THE DIGEST, never wider: a skip list that REMOVES a name the
    # marker skipped means the run trains a structure the preflight never saw, and that fails
    # this test and is refused as before.
    _pf_skip, _run_skip = _skipset(_pf.get("manifest_skip")), _skipset(a.manifest_skip)
    _same_population = (
        bool(_pf.get("complete"))
        and (_pf.get("manifest_selection") or "") == (a.manifest_selection or "")
        and _run_skip >= _pf_skip)
    # A COMPLETE MARKER VOUCHES FOR A SET OF STRUCTURES, AND THAT SET CAN BE PROVEN FROM DISK.
    #
    # The two tests above both fail for a perfectly safe case: a DIFFERENT selection file whose
    # structures are all inside the marker's. _same_population compares the selection PATH, and
    # the `checked` name list is something older markers simply do not carry
    # (training/full_train/alignment_preflight.json has only counts: n_structures 488,
    # complete true, mismatches []). So a manifest listing the same 488 structures with
    # different per-structure SEED lists was refused four times on 2026-11-19, even though atom
    # order -- the only thing this preflight checks, and it checks it from ONE trunk per
    # structure -- is a property of the molecule and says nothing about which seeds produced
    # its poses. The digest therefore claimed MORE than the preflight checked (per-seed) while
    # authorising LESS than it proved (per-structure), and the gap was paid at every launch.
    #
    # THE CLAIM IS NOW READ AS PER-STRUCTURE. phase_k_preflight_cover.marker_cover returns the
    # structures a marker vouches for: its `checked` names when it has them, otherwise the
    # population recomputed from the selection csv the marker names -- accepted ONLY if that
    # recomputation reproduces the digest the marker carries. That reproduction is what makes
    # this evidence rather than trusting a path string: a selection csv rewritten since the
    # marker was written hashes differently, marker_cover returns None, and the run is refused
    # exactly as before.
    #
    # NOT A LOOSENING, and deliberately not a no-op. The run is accepted only when EVERY
    # structure it will touch is in that set; one structure outside it refuses and prints the
    # names. A marker with any mismatch or missing trunk authorises nothing, and neither does
    # an incomplete one -- marker_cover refuses those itself, because an incomplete marker
    # carries the whole population's digest over a slice of the structures.
    _cover, _cover_how = _PFC.marker_cover(_pf, a.alignment_preflight)
    _run_lc = {p.strip().lower() for p in _run_pdbs}
    _cover_clean = not (_pf.get("mismatches") or []) and not (_pf.get("missing_trunks") or [])
    _uncovered = sorted(_run_lc - _cover) if _cover is not None else sorted(_run_lc)
    _cover_ok = _cover is not None and not _uncovered and _cover_clean
    _subset_ok = _same_population or _cover_ok
    if _pf.get("manifest_digest") != _manifest_digest and _subset_ok:
        _why = ((f"it is COMPLETE over the same selection and this run skips "
                 f"{len(_run_skip)} structure(s) against the marker's {len(_pf_skip)} "
                 f"(a superset: {sorted(_run_skip - _pf_skip) or 'identical'}), so every "
                 f"structure this run touches was checked") if _same_population else
                f"it {_cover_how}, and all {len(_run_lc)} structure(s) this run touches are "
                f"inside that set; alignment is a per-structure property, and the seed "
                f"lists the two digests disagree about are not what was checked")
        print(f"  alignment preflight: digest differs ({_pf.get('manifest_digest')} vs "
              f"{_manifest_digest}) but {_why}, so it authorises this run.")
    elif _pf.get("manifest_digest") != _manifest_digest:
        raise SystemExit(
            f"STOP: the alignment preflight was run over manifest "
            f"{_pf.get('manifest_digest')}, this run is {_manifest_digest}, and it does not "
            f"cover every structure this run will train on; re-run it.\n"
            f"  Its selection/skip are {_pf.get('manifest_selection')!r} / "
            f"{_pf.get('manifest_skip')!r} against this run's "
            f"{a.manifest_selection!r} / {a.manifest_skip!r}.\n"
            + (f"  The marker vouches for no KNOWN set of structures: it {_cover_how}."
               if _cover is None else
               f"  It {_cover_how}, and {len(_uncovered)} of this run's structure(s) are NOT "
               f"among them, e.g. {_uncovered[:5]}. Run the preflight for those."
               if _uncovered else
               f"  It {_cover_how} and covers all of them, but records "
               f"{len(_pf.get('mismatches') or [])} mismatch(es) and "
               f"{len(_pf.get('missing_trunks') or [])} missing trunk(s), so it authorises "
               f"nothing."))
    if not _pf.get("ok"):
        raise SystemExit(f"STOP: {a.alignment_preflight} does not record a pass.")
    # THE MARKER MUST COVER THE WHOLE MANIFEST, not just carry its digest. The digest is
    # computed over every unit even when the preflight ran with --limit, so a one-structure
    # debug marker used to pass both checks above and authorise all 491. Asserted on BOTH
    # sides: the preflight now refuses to write ok=true when incomplete, and this refuses a
    # marker that does not say so -- including one written before that change existed.
    if not _pf.get("complete"):
        _lim = _pf.get("limit")
        raise SystemExit(
            f"STOP: {a.alignment_preflight} does not record complete=true. It checked "
            f"{_pf.get('n_structures')} of {_pf.get('n_manifest_structures', '?')} structure(s)"
            + (f" (--limit {_lim})" if _lim else "")
            + ", so it says nothing about the rest. Re-run the preflight without --limit.")
    print(f"  alignment preflight: PASS over {_pf.get('n_structures')} structure(s), "
          f"digest {_pf.get('manifest_digest')}")
    print(f"  MINIMAL ITEMS: the dataset item is not built; the loss reads the cached label "
          f"only ({len(BC.LOSS_FEATS)} features + coordinate/coordinate_mask)")
    print(f"  resolved {len(flat)} unit(s) over {len(set(x[0] for x in flat))} structure(s) "
          f"from {len(roots)} fold root(s), shuffle=structure, seed={a.seed}")

    cfg = DS.build_configs(a.crop_size, a.indices, a.bio_dir, a.mmcif_dir, a.msa_root,
                           a.seq_index, a.msa_root)
    cfg.train_confidence_only = True
    err = os.path.join(ROOT, "training", "prep", "dataset_errors")
    perm = SymmetricPermutation(cfg, error_dir=err)
    # THE SAME FINGERPRINT CONTEXT build_cache USES, imported rather than reimplemented. A
    # reimplementation that drifted would reject every label or accept every label; round 8 found
    # the latter, because `fingerprint` was required to be PRESENT and never compared.
    code_fp, loss_fp = BC.fingerprint_context(cfg)
    print(f"fingerprint context: code={code_fp} loss={loss_fp}")

    opt = torch.optim.AdamW([p for n, p in model.named_parameters() if n in set(trainable)],
                            lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    # THE RESUME, LOADED BY EVERY RANK. The bundle is written by rank 0 but all ranks must restore
    # it: they each hold their own copy of the head and their own optimiser, and a rank left at the
    # initial weights would contribute a gradient computed at a different point in parameter space
    # and quietly corrupt the averaged step.
    start_epoch, start_step = 0, 0
    _drift_history = []
    # THIS RUN'S OWN DEVIATION FROM ITS BUNDLE, or None when it is a clean continuation. It is set
    # in the resume block below and read twice afterwards -- by the args.json writer at the end of
    # main() and by eval_checkpoint -- because a drift that lives only in run.log lives nowhere: the
    # log is ~25k lines and the reader of a result opens args.json and metric_*.json, not the log.
    _resume_drift = None
    checkpoint_settings = {
        'dead_ops': sorted(zero_modules),
        'trunk_pair_drop': a.trunk_pair_drop,
        'world': world,
        'seed': a.seed,
        'accum': a.accum,
        'nsample': a.nsample,
        'epoch_cover_all': bool(a.epoch_cover_all),
        'pose_batch': int(a.pose_batch),
        'manifest_digest': _manifest_digest,
        'crop_size': a.crop_size,
        'manifest_skip': a.manifest_skip,
        'cache_suffix': a.cache_suffix,
        'alpha_confidence': a.alpha_confidence,
        'alpha_pae': a.alpha_pae,
        'clip_norm': a.clip_norm,
        'lr_final': a.lr_final,
        'lr': a.lr,
        'warmup_steps': a.warmup_steps,
        'lr_decay_start_epoch': a.lr_decay_start_epoch,
        'lr_decay_end_epoch': a.lr_decay_end_epoch,
        'lr_decay_shape': a.lr_decay_shape,
        'lr_steps': a.lr_steps,
        'pae_only': a.pae_only,
        'lean_single': a.lean_single,
        'centred_pae_lambda': a.centred_pae_lambda,
        'group_k': a.group_k,
        'crop_pool': a.crop_pool,
        'sample_ids': a.sample_ids,
        'epoch_order': a.epoch_order,
        'lean_readouts': a.lean_readouts,
    }
    if a.resume:
        _g = _b.get("guard", {})
        # INHERITED ON EVERY RESUME, NOT ONLY A DRIFTING ONE. A clean continuation of a run that
        # was itself a fork is still a fork's descendant, and a chain that dropped its history at
        # the first non-drifting link would read as pristine two bundles later.
        _drift_history = list(_g.get("drift_history") or [])
        # WHAT MUST MATCH, in two groups. The first changes which poses land in which batch, so the
        # saved moments describe a different problem. The second changes the objective or the
        # schedule, so continuing would silently blend two experiments. Checking only the first four
        # let a resume through after the exclusions, the loss weights and the lr had all changed
        # (review 2026-10-16).
        _side = os.path.join(os.path.dirname(os.path.abspath(a.resume)), "args.json")
        _fallback = {}
        if os.path.exists(_side):
            try:
                _fallback = json.load(open(_side))
            except Exception as e:
                print(f"  (could not read {_side}: {type(e).__name__}: {e})")

        # A FIELD THAT POSTDATES THE BUNDLE IS NOT AN UNKNOWN FIELD. crop_margin and crop_contact
        # joined the guard after run 9mfb4y was already in flight, so none of its bundles carry
        # them -- not resume_ep1/2/3, and not the ep4/ep5 ones being written tonight either, since
        # that process loaded its code before the fields existed. Reading them as "recorded
        # nowhere" made the _unknown hard-stop fire on every pre-crop bundle and refused the
        # resume outright, which --resume-allow-drift could not even override because the stop
        # runs first. I turned a safety check into a wall by adding two fields every existing
        # bundle lacks; review round 6 reproduced it.
        #
        # Absence is EVIDENCE here, not ignorance: a bundle written by code with no cropping was
        # written with cropping off. So these migrate to the pre-crop defaults and are compared
        # like any other field -- which means a resume that ENABLES cropping shows up as real
        # drift and needs --resume-allow-drift, because it genuinely changes the objective.
        recorded = {**_fallback, **_g}
        retired = [key for key, default in _INACTIVE_CHECKPOINT_SETTINGS.items()
                   if recorded.get(key, default) != default]
        if retired:
            raise SystemExit(f"Resume checkpoint requires retired settings: {', '.join(retired)}")
        _bad, _from_args, _unknown, _migrated = {}, [], [], []
        _PRE_CROP = {
            'trunk_pair_drop': 0.0,
            'epoch_cover_all': False,
            'pose_batch': 1,
            'lr_decay_start_epoch': 0.0,
            'lr_decay_end_epoch': 0.0,
            'lr_decay_shape': 'cosine',
            'lr_steps': '',
            'cache_suffix': '',
            'pae_only': False,
            'lean_single': False,
            'lr_final': 0.0,
            'group_k': 0,
            'centred_pae_lambda': 0.0,
            'epoch_order': 'shuffle',
            'sample_ids': '',
        }
        for k, v in checkpoint_settings.items():
            if k == "dead_ops":
                continue  # The saved set was checked before verifying any additional zero residuals.
            if k in _g:
                if _g[k] != v:
                    _bad[k] = (_g[k], v)
            elif k in _fallback:
                if _fallback[k] != v:
                    _bad[k] = (_fallback[k], v)
                else:
                    _from_args.append(k)
            elif k in _PRE_CROP:
                _migrated.append(k)
                if _PRE_CROP[k] != v:
                    _bad[k] = (f"{_PRE_CROP[k]} (pre-crop default)", v)
            else:
                _unknown.append(k)
        if _migrated:
            print(f"  resume guard: {len(_migrated)} field(s) postdate this bundle and are read as "
                  f"the pre-crop default: "
                  f"{', '.join(f'{k}={_PRE_CROP[k]}' for k in sorted(_migrated))}")
        if _from_args:
            print(f"  resume guard: {len(_from_args)} field(s) absent from the bundle and matched "
                  f"against {os.path.basename(_side)} instead: {', '.join(sorted(_from_args))}")
        # THE GUARD RECORDS; IT DOES NOT REFUSE. Everything from here to the optimiser load is a
        # WARNING, and the only hard stops left are the ones where the state cannot be
        # reconstructed at all: not a resume bundle (above), a missing trainable tensor, missing or
        # mismatched AdamW moments (below).
        #
        # WHY IT CHANGED. Resuming Arm B's epoch-10 bundle to add a cosine decay took FOUR failed
        # launches, none of which found a real problem: `world` recorded in neither the bundle nor
        # args.json was a hard STOP telling the user to relaunch from scratch; rel_g_sigmoid and
        # rel_std_floor compared "unset" against "unset" and refused over two flags a PAE-only arm
        # never reads; and naming `world` in --resume-override then became a "stale override"
        # error on the next attempt because the real bundle DID record it. The weights and the
        # moments were intact every time. A guard that costs four launches to accept a correct
        # resume is not protecting the result -- it is spending GPU hours to be obeyed.
        #
        # WHAT REPLACES THE REFUSAL. A changed lr, loss weight or rank setting makes this run a
        # FORK of the bundle, which is a fact the reader of the result needs and not a reason to
        # stop the run. So it is printed loudly, grouped by severity, AND stamped where results
        # are actually read: resume_drift.json, the run's args.json, and every metric_*.json the
        # run writes. run.log is ~25k lines; a warning that only lands there is a warning nobody
        # will see.
        _ovr = {f.strip() for f in a.resume_override.split(",") if f.strip()}
        if _unknown:
            # manifest_digest is the only field in neither place. It is a hash of the unit list,
            # which is determined by the selection file and the skip list -- and manifest_skip IS
            # in the bundle and is compared above. So the population is still checked, by its
            # inputs rather than by its hash. Said out loud rather than passed over, because an
            # unverified field is not a verified one.
            print(f"  resume guard: {len(_unknown)} field(s) in neither the bundle nor "
                  f"{os.path.basename(_side)}, so NOT compared: {', '.join(sorted(_unknown))}")
            # AN UNRECORDED FIELD IS NOT A MISMATCH AND NEVER WAS. The guard grew fields faster
            # than the bundles in flight could record them -- Arm B's epoch-10 bundle has no
            # `world` -- and the old hard STOP demanded either --resume-override world or a
            # from-scratch rerun of ten epochs the checkpoint already holds. It fired on the
            # ABSENCE of evidence, which is not evidence of a changed setting. It is now a line
            # in the warning and in the recorded drift, where a later reader can see exactly
            # which settings this resume could not verify.
            print(f"    they are UNVERIFIED, not refused: the bundle predates them, so this "
                  f"resume cannot show they are unchanged. Recorded under "
                  f"resume_drift.not_compared.")
            print(f"    manifest_digest is a hash of the unit list; manifest_skip "
                  f"({_g.get('manifest_skip')!r}) and the selection file determine that list and "
                  f"manifest_skip is compared, so the population is checked by its inputs.")
        _unknown_ovr = sorted(_ovr - set(checkpoint_settings) - set(_unknown))
        if _unknown_ovr:
            print(f"  WARNING: --resume-override names {len(_unknown_ovr)} field(s) the guard "
                  f"does not have: {_unknown_ovr} -- a typo, and it protects nothing. "
                  f"The guard's fields are: {', '.join(sorted(checkpoint_settings))}")
        # A STALE OVERRIDE IS A WARNING, NOT AN ERROR. It used to be a SystemExit, on the reasoning
        # that a name left on the command line disarms the guard for that field on the next resume.
        # It fired on Arm B's fourth launch for the opposite reason: `world` had to be named to get
        # past the unrecorded-field stop on one bundle, and the NEXT bundle recorded it, so the
        # same command line became an error. That is the guard's own inconsistency, not the user's
        # mistake -- and with nothing refused by name any more, a stale name disarms nothing.
        _stale = sorted(_ovr - set(_bad) - set(_unknown))
        if _stale:
            print(f"  note: --resume-override names {len(_stale)} field(s) that do not differ "
                  f"from the bundle: {_stale}. Harmless; they can be dropped.")
        _DRIFT_POPULATION = {"world", "accum", "seed", "nsample", "manifest_digest", "manifest_skip",
                             "crop_size", "cache_suffix", "epoch_cover_all", "pose_batch", "lean_single",
                             "group_k", "crop_pool", "sample_ids", "epoch_order", "lean_readouts"}
        _hot = {k: v for k, v in _bad.items() if k in _DRIFT_POPULATION}
        _warm = {k: v for k, v in _bad.items() if k not in _DRIFT_POPULATION}
        _unnamed = {k: v for k, v in _bad.items() if k not in _ovr}
        # THE OLD STRICTNESS, STILL AVAILABLE, NOW OPT-IN. --resume-strict restores the refusal of
        # an unnamed difference for anyone who wants a resume to be a continuation or nothing --
        # which is a legitimate thing to want for a chain of bundles meant to read as one run.
        # It is NOT the default, because the default cost four launches, and --resume-allow-drift
        # is NOT the default path either: drift is allowed on its own, loudly and on the record.
        if _unnamed and a.resume_strict and not a.resume_allow_drift:
            raise SystemExit(
                "STOP (--resume-strict): this resume bundle was written under different settings:\n"
                + "".join(f"  {k}: bundle {b!r} vs this run {m!r}\n"
                          for k, (b, m) in _unnamed.items())
                + "  Changes to world/seed/accum/nsample/manifest_digest/crop_size move which poses\n"
                  "  land in which batch, so the saved AdamW moments belong to a different problem.\n"
                  "  Changes to the alphas, drop_pde, clip_norm, lr or warmup change the objective or\n"
                  "  the schedule, so continuing would blend two experiments into one curve.\n"
                  "  Match the settings, relaunch from scratch, or accept these deliberately with\n"
                  f"    --resume-override {','.join(sorted(_unnamed))} --resume-note '<why>'\n"
                  "  or drop --resume-strict, which allows them with a warning on the record.")
        # THE BANNER IS FOR DRIFT THAT WAS MEASURED, NOT FOR DRIFT THAT COULD NOT BE. An unverified
        # field is reported in the three lines above and stops there: manifest_digest is unrecorded
        # on EVERY bundle written before it was saved, so banner-shouting "THIS RUN IS A FORK" at a
        # pristine continuation -- and stamping resume_drift into its args.json and every
        # metric_*.json -- would make the stamp mean nothing by the time a real fork carried it.
        # The unverified list still travels inside the record whenever there IS drift.
        if _bad:
            _note = a.resume_note.strip()
            print("\n" + "=" * 78)
            print("RESUME DRIFT ALLOWED -- THIS RUN IS A FORK OF THE BUNDLE, NOT A "
                  "CONTINUATION OF IT")
            print(f"  bundle   {os.path.abspath(a.resume)}")
            print(f"  written  epoch {int(_b['epoch'])}, step {int(_b['step'])}, commit "
                  f"{str(_g.get('commit', '?'))[:8]}, {_g.get('written', '?')}")
            if _hot:
                print(f"  *** {len(_hot)} BATCH-COMPOSITION / PARAMETER-SET field(s) changed. "
                      f"THE RESTORED ADAMW MOMENTS DESCRIBE A DIFFERENT PROBLEM:")
                for k, (b, m) in sorted(_hot.items()):
                    print(f"  ***   {k}: bundle {b!r} -> this run {m!r}")
                print(f"  *** exp_avg and exp_avg_sq were accumulated over a different "
                      f"sampling of the data. The run will train, and the first steps will "
                      f"be scaled by moments that do not belong to them.")
            if _warm:
                print(f"  {len(_warm)} schedule/objective field(s) changed -- an ordinary "
                      f"fork; the curve has a kink at this epoch:")
                for k, (b, m) in sorted(_warm.items()):
                    print(f"      {k}: bundle {b!r} -> this run {m!r}")
            if _unknown:
                print(f"  {len(_unknown)} field(s) UNVERIFIED (recorded in neither the bundle "
                      f"nor its args.json): {', '.join(sorted(_unknown))}")
            # AN UNEXPLAINED DEVIATION IS THE ONE A LATER READER CANNOT TELL FROM A MISTAKE.
            # It used to be a hard STOP when --resume-note was empty, which is a refusal over
            # a missing sentence while the weights and moments are perfectly fine. Now the
            # missing explanation is itself recorded, in the file the reader opens: "(none
            # given)" beside the fields is the same information, and it does not cost a
            # launch.
            print(f"  why: {_note if _note else '(none given -- pass --resume-note next time)'}")
            print("=" * 78 + "\n", flush=True)
        if _bad:
            # CARRIED FORWARD, NOT JUST PRINTED. A fork of a fork must still be readable as one,
            # so this run's deviation is appended to whatever history the bundle already carried
            # and the whole chain goes into every bundle this run writes.
            _resume_drift = {
                "from_bundle": os.path.abspath(a.resume),
                "bundle_commit": _g.get("commit", "?"),
                "bundle_written": _g.get("written", "?"),
                "bundle_epoch": int(_b["epoch"]), "bundle_step": int(_b["step"]),
                "accepted_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "via": ("--resume-allow-drift" if (a.resume_allow_drift and _unnamed)
                        else "--resume-override" if _ovr else "allowed with a warning"),
                "note": a.resume_note.strip(),
                "fields": {k: {"bundle": b, "this_run": m} for k, (b, m) in _bad.items()},
                # THE SEVERITY TRAVELS WITH THE FIELDS. A reader opening metric_valfull_ep14.json
                # a month from now must be able to tell "the lr changed here" from "the moments
                # belong to a different sampling" without reconstructing this file's reasoning.
                "batch_composition": sorted(_hot),
                "schedule_objective": sorted(_warm),
                "not_compared": sorted(_unknown),
                "named": sorted(_ovr & set(_bad)),
                "unnamed": sorted(_unnamed),
                # HOW DEEP THE CHAIN IS. A fork of a fork of a fork is a different claim than a
                # single deliberate schedule change, and the count says which this is.
                "prior_forks": len(_drift_history),
            }
            _drift_history.append(_resume_drift)
            if is_main:
                _dp = os.path.join(a.out, "resume_drift.json")
                try:
                    with open(_dp, "w") as _fh:
                        json.dump(_drift_history, _fh, indent=1, default=str)
                    print(f"  drift recorded -> {_dp}, the run's args.json (resume_drift) and "
                          f"every metric_*.json this run writes")
                except Exception as _e:
                    print(f"  (could not write {_dp}: {type(_e).__name__}: {_e})")
        if _b["epoch"] >= max(1, math.ceil(a.epochs)):
            raise SystemExit(f"STOP: the bundle has {_b['epoch']} epoch(s) done and --epochs is "
                             f"{a.epochs}; there is nothing left to run.")
        restored = resume_adamw_state(_b, saved_names, trainable, parameters)
        opt.load_state_dict(restored)
        start_epoch, start_step = int(_b["epoch"]), int(_b["step"])
        if is_main:
            _opt_note = ((f"AdamW state for {len(restored['state'])} tensor(s) restored"))
            print(f"RESUMED from {a.resume}: {start_epoch} epoch(s) done, step {start_step}, "
                  f"{_opt_note}; "
                  f"continuing at epoch {start_epoch + 1}/{max(1, math.ceil(a.epochs))}")
            print(f"  bundle commit {_g.get('commit', '?')[:8]}, written {_g.get('written', '?')}")

    # THE L2-SP ANCHOR IS THE SHIPPED HEAD, AND ONLY A FRESH RUN STILL HOLDS IT. Set up AFTER the
    # resume block on purpose: at this point a fresh run's weights are untouched (init == shipped)
    # and can be snapshotted, while a resumed run's weights are 60 epochs of training away from
    # shipped and must read the anchor back from disk instead.

    # PERSIST THE TRAJECTORY PER STEP, not at the end. A run that dies at step 900 of 1000 must still
    # be analysable, and a loss curve is the only way to see a learning rate that is wrong.
    # CROP BOOKKEEPING, counted rather than assumed. An arm whose crop silently failed to apply on
    # many structures is not the arm it claims to be, and the retained fraction is the only record
    # that says which happened.
    crop_stats = {"n": 0, "tok": 0, "kept": 0, "frames": 0, "undefined": 0}
    crop_rows = []
    crop_cols = ["pdb", "unit", "n_tok", "kept_tok", "frames_cleared", "status"]
    # PER RANK, because each rank crops its own third of the units and only rank 0 was flushing:
    # the other two accumulated rows forever and wrote none, so the csv described a third of the
    # run while reading like the whole of it. Review round 6 caught that.
    crop_p = ""
    if _USE_CROP:
        _base = a.crop_log or os.path.join(a.out, "crop_sizes.csv")
        _stem, _ext = os.path.splitext(_base)
        crop_p = f"{_stem}_rank{rank}{_ext or '.csv'}"

    traj_p = os.path.join(a.out, "trajectory.csv")
    # AND A PER-RANK COPY, for the same reason crop_sizes.csv got one above. trajectory.csv is
    # written by rank 0 alone (write_traj=is_main), so its per-pose columns describe the third of
    # the units rank 0 walked while reading like the whole run -- which is how five plotters came
    # to report a rank-local mean. The per-EPOCH curve is safe either way, because batch_<term> is
    # already reduced across ranks; what is NOT recoverable from rank 0 alone is any per-pose
    # question that filters by pdb (an unwinnable-structure filter, a per-structure histogram),
    # because the other ranks' poses were never written down anywhere.
    #
    # trajectory.csv is left exactly as it is so nothing that reads it today changes. This is an
    # ADDITIONAL file per rank, rank 0 included, so the full set is self-describing rather than
    # "the main one plus the others".
    traj_rank_p = os.path.join(a.out, f"trajectory_rank{rank}.csv")
    # THE BATCH COLUMNS ARE THE CURVE; the bare TERMS are the single pose that happened to be last.
    # batch_<term> is the mean over ALL accum_eff poses in the step, reduced across every rank, and
    # batch_n is how many actually contributed -- accum_eff on a normal step, fewer on the partial
    # step an epoch ends with. Added after review 2026-10-16: reporting read the stepping pose's own
    # loss as the batch loss, which is 1 pose of 255, and no amount of reader-side work can
    # reconstruct the other ranks' poses because they were never written.
    traj_cols = ["wall_s", "step", "unit_i", "pdb", "unit", "pose", "lr"] + list(TERMS) + \
                ["batch_" + k for k in TERMS] + ["batch_n", "partial_step", "step_ok"] + \
                ["grad_norm", "outside_head", "epoch", "step_taken", "nonfinite_grad"] + \
                (([]))
    _T = collections.defaultdict(float)
    _TN = collections.defaultdict(int)
    # {(bucket_key, n_tok): [seconds, calls]} -- forward and backward GPU time against the pose's
    # OWN token count, so the cost-vs-length exponent is measured rather than fitted. See the
    # comment on _gpu_span for why the trajectory.csv-derived version was not good enough.
    _T_TOK = {}
    # [units run UNCHECKPOINTED, units run CHECKPOINTED] under --ckpt-token-threshold. Reported
    # per epoch because a threshold that silently matches nothing -- or everything -- looks
    # exactly like a threshold that works until the timings fail to move.
    # THE PRECOMPUTED CROP MASKS. __n and __meta are BOOKKEEPING, not structures: the evaluator's
    # loader filters only __n and so counts __meta as a structure, which is why it prints one more
    # than it has. Filter both.
    _CROPTOK = {}
    _CROPPOOL = {}
    # {pdb: bincount of the UNCROPPED asym_id}, so n_pair_tokens for a pair (i, j) is
    # counts[i] + counts[j] exactly as (asym == i) | (asym == j) would have summed it.
    _UNCROP_CHAIN_N = {}
    # VALIDATED AGAINST THE POOL AT LOAD, not trusted. An index past a structure's crop count, or
    # an empty list, would otherwise surface as an IndexError hundreds of units in or silently
    # pin every epoch to one crop.
    _CROP_ALLOW = {}

    def _uncrop_npt(pdb_, pair_):
        """Uncropped scored chain-pair token count, or None when not cropping."""
        if not _CROPPOOL:
            return None
        c_ = _UNCROP_CHAIN_N.get(pdb_)
        if c_ is None:
            raise SystemExit(f"STOP: no uncropped chain counts cached for {pdb_}; the crop mask "
                             f"must be applied before the rel score is taken.")
        i_, j_ = int(pair_[0]), int(pair_[1])
        if i_ >= len(c_) or j_ >= len(c_):
            raise SystemExit(f"STOP: {pdb_} pair {pair_} is outside its uncropped asym range.")
        return int(c_[i_]) + int(c_[j_])
    if a.crop_pool:
        # ONE FILE PER STRUCTURE, each holding N masks of possibly DIFFERENT lengths -- a pool can
        # mix crop sizes, because 28 structures needed a larger rung to reach 40 passing crops.
        # So the masks are kept as a list of index arrays rather than one rectangular block.
        for _f in sorted(os.listdir(a.crop_pool)):
            if not _f.endswith(".npz"):
                continue
            _z = np.load(os.path.join(a.crop_pool, _f), allow_pickle=True)
            _ks = sorted((k for k in _z.files if k.startswith("c") and k[1:].isdigit()),
                         key=lambda k: int(k[1:]))
            _rows = [np.asarray(r, dtype=np.int64) for k in _ks for r in _z[k]]
            if _rows:
                _CROPPOOL[_f[:-4]] = (_rows, np.asarray(_z["sizes"]))
        if not _CROPPOOL:
            raise SystemExit(f"STOP: --crop-pool {a.crop_pool} produced no masks.")
        if is_main:
            _n = np.array([len(v[0]) for v in _CROPPOOL.values()])
            _mix = sum(1 for v in _CROPPOOL.values() if len(set(v[1].tolist())) > 1)
            print(f"CROP POOL: {len(_CROPPOOL)} structure(s) from {a.crop_pool} -- "
                  f"crops per structure min {_n.min()} median {int(np.median(_n))} "
                  f"max {_n.max()}; {_mix} structure(s) mix crop sizes; a structure uses "
                  f"mask `epoch % n` so it sees a different view each epoch", flush=True)

    # THE --crop-tokens LOADER WAS HERE, with _CROPTOK, _CROPPAIRS and their reporting.
    # Deleted 2026-11-13 with the flag: its masks came from a builder that no longer
    # exists, and --crop-pool is the one crop rule left.


    def _crop_masks(pdb_, zc_):
        """(keep_tok, keep_atom) from whichever crop rule is configured. One dispatch, two callers.

        A MISSING MASK IS FATAL, never a silent fall-through to the full structure: a run where
        some units were cropped and some were not would still write a complete trajectory and
        name itself after the crop.
        """
        _asym_full = np.asarray(zc_["ci_feat_asym_id"]).reshape(-1)
        ntok_ = int(_asym_full.shape[0])
        if _CROPPOOL:
            # THE UNCROPPED CHAIN-PAIR SIZE, recorded HERE because this is the last point at which
            # the full token set is in hand -- everything downstream sees the cropped features.
            # iptm_pooled needs it to pin d0 to the same value the rel target was built with.
            if pdb_ not in _UNCROP_CHAIN_N:
                _UNCROP_CHAIN_N[pdb_] = np.bincount(_asym_full.astype(np.int64))
            _ent = _CROPPOOL.get(pdb_)
            if _ent is None:
                raise SystemExit(f"STOP: --crop-pool has no entry for {pdb_}. The pool holds "
                                 f"{len(_CROPPOOL)} structure(s); this manifest needs {pdb_} too.")
            _rows, _ = _ent
            # epoch % n, NOT a draw. The n masks of a structure are independent enumerations of
            # its own eligible anchors, so a fixed rotation gives the same view distribution as a
            # random one and makes two runs on the same pool reproducible. The crop_index used
            # here MUST be the one the labels were keyed by -- see _rel_labels.
            # THE ROTATION RUNS OVER THE ALLOWED CROPS, which is the whole pool unless
            # --crop-allow names this structure. Still epoch % n rather than a draw, so two runs
            # on the same pool and allowlist see the same sequence.
            _alw = _CROP_ALLOW.get(pdb_) if _CROP_ALLOW else None
            if _alw and max(_alw) >= len(_rows):
                raise SystemExit(f"STOP: --crop-allow gives {pdb_} crop index {max(_alw)} but its "
                                 f"pool holds {len(_rows)}. The allowlist was built against a "
                                 f"different crop pool.")
            if _alw:
                _ci = int(_alw[int(_crop_epoch[0]) % len(_alw)])
            else:
                _ci = int(_crop_epoch[0]) % len(_rows)
            kt_ = np.zeros(ntok_, dtype=bool)
            _idx = _rows[_ci]
            if _idx.size and int(_idx.max()) >= ntok_:
                raise SystemExit(f"STOP: {pdb_} crop {_ci} indexes token {int(_idx.max())} but "
                                 f"its cached trunk has {ntok_}. The pool was built against a "
                                 f"different cache and slicing with it would scramble the "
                                 f"structure.")
            kt_[_idx] = True
        else:
            # UNREACHABLE: --crop-pool is the only crop rule, and _crop_masks is only called
            # when _USE_CROP, which is now bool(a.crop_pool). Kept as a refusal rather than
            # deleted so a future second rule cannot fall through to an undefined mask.
            raise SystemExit(f"STOP: _crop_masks reached with no --crop-pool entry for {pdb_}.")
        a2t_ = np.asarray(zc_["ci_feat_atom_to_token_idx"]).reshape(-1)
        if kt_.shape[0] != ntok_:
            raise SystemExit(f"STOP: {pdb_}'s mask has {kt_.shape[0]} token(s) but its cached "
                             f"trunk has {ntok_}. The mask was built against a different cache "
                             f"and slicing with it would scramble the structure.")
        inr_ = (a2t_ >= 0) & (a2t_ < ntok_)
        ka_ = np.zeros(a2t_.shape[0], dtype=bool)
        ka_[inr_] = kt_[a2t_[inr_]]
        return kt_, ka_

    # THE EPOCH THE TOKEN DRAW IS SEEDED FROM. Set once at each epoch boundary BEFORE the
    # prefetch workers start, then read-only for the epoch -- which is what makes it safe for
    # those threads to read without a lock. It has to be a closure cell rather than a parameter
    # because _cpu_crop runs in the worker, which crops units before the step is known.
    _crop_epoch = [0]
    _ckpt_hist = [0, 0]
    # THE EPOCH'S PEAK, KEPT BY HAND, because --mem-log resets the CUDA high-water mark before
    # every pose to make the per-pose number mean the pose. Without this the epoch line would
    # report the LAST pose's peak and call it the epoch's. Zeroed at each epoch boundary beside
    # reset_peak_memory_stats. Unused when --mem-log is off: the CUDA counter is then already the
    # epoch's, because nothing reset it mid-epoch.
    _mem_ep = [0]

    def _tick(key, t0):
        _T[key] += time.perf_counter() - t0
        _TN[key] += 1

    # GPU TIME NEEDS CUDA EVENTS, NOT WALL CLOCK. A kernel launch returns before the kernel runs,
    # so perf_counter around .backward() times the launch and reports a few milliseconds for work
    # that takes hundreds. `pose_total` happens to be honest because float(met["loss"]) inside it
    # forces a device sync, but the forward/backward split is not, and that split is what decides
    # whether disabling activation checkpointing could pay.
    #
    # DRAINED ONCE PER STEP, not per pose. elapsed_time() requires the events to have completed, so
    # querying per pose would impose ~84 syncs per step and distort exactly what it measures. The
    # pairs are held and read at the step boundary, where the gradient reduction synchronises
    # anyway.
    _ev_pending = []

    # PER-TOKEN-COUNT GPU TIME. The aggregate buckets answer "where did the epoch go" but not
    # "how does it scale", and the scaling is what decides whether cropping is worth the change.
    # It had to be inferred from trajectory.csv's wall_s differences instead, which absorb the
    # optimiser step, the all-reduce and the trunk load, and are logged at 0.1 s resolution -- so
    # a log-log fit on them read an exponent of 1.31 when fitting an additive constant alongside
    # the power gave 2.47. These are CUDA events around the forward and the backward only, keyed
    # by the pose's own token count, so the exponent comes out of measurement rather than a fit.
    #
    # COST: one dict update per pose per pass, against a ~0.45 s pose. The table is a few hundred
    # token values, printed once per epoch and reset with the other counters.
    def _gpu_span(key, n_tok=None):
        if not torch.cuda.is_available():
            return None, None
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        _ev_pending.append((key, e0, e1, n_tok))
        return e0, e1

    def _drain_gpu_spans():
        if not _ev_pending:
            return
        torch.cuda.synchronize()
        for key, e0, e1, n_tok in _ev_pending:
            _dt = e0.elapsed_time(e1) / 1000.0
            _T[key] += _dt
            _TN[key] += 1
            if n_tok is not None and n_tok > 0:
                _slot = _T_TOK.setdefault((key, int(n_tok)), [0.0, 0])
                _slot[0] += _dt
                _slot[1] += 1
        _ev_pending.clear()
    nonfinite = {"n": 0}
    code_drift = {"n": 0, "warned": False}

    # ONE FINGERPRINT CACHE, SHARED BY BOTH CALLERS. unit_fingerprint SHAs the trunk (~205 MB),
    # the job cif and the bioassembly pickle. resolve_trunk memoised it privately in a default
    # argument, but run_unit re-asserts it per unit and did NOT, so a full SHA of all three ran on
    # every unit of every epoch: at 1620 units per rank that is roughly half of this rank's trunk
    # I/O spent re-proving something proved in epoch 1.
    #
    # THE SAFETY PROPERTY IS UNCHANGED. The re-assertion exists so the check cannot be skipped if
    # resolve_trunk is ever bypassed -- and a bypass leaves this cache without the key, so it still
    # computes and still asserts. What is skipped is only the SECOND and later computations of a
    # value that is a pure function of files this process has already read.
    #
    # RAM: one short string per (pdb, trunk path), 4880 keys on the full set -- about 1 MB.
    _fp_cache = {}
    # AND THE CONTENT HALF ALONE, which is the half that costs anything and the only half that is
    # persisted. _fp_cache holds the COMPOSED string this process compares against labels;
    # _fp_content holds `cif|bio|idx|trunk` for the same key, so a new process (or a sibling rank)
    # can skip the four SHAs and recompose. Both are filled by _unit_fp and nothing else.
    _fp_content = {}
    # AND THE STAT SIGNATURE AS IT WAS WHEN THE CONTENT WAS HASHED, so what is persisted describes
    # the files that were actually read. See _unit_fp.
    _fp_sig_at_hash = {}
    # THE RESOLVED TRUNK PATH, per (pdb, label). resolve_trunk is a pure function of the label's
    # stored fingerprint and the candidate trunks' own, and the per-unit re-assertion in run_unit
    # still checks the chosen trunk every epoch -- so caching the CHOICE skips a label npz open
    # and a dict comparison, not a safety check.
    #
    # MEASURED: the one-unit-ahead prefetch calls resolve_trunk on the next unit, and epoch 1 of
    # x3k2m4 spent 8.1 min of 77.9 inside prefetch_issue doing exactly that -- my own overhead,
    # larger than the trunk read it was meant to hide. With the choice cached it is a dict lookup
    # plus one fadvise syscall.
    _trunk_choice = {}

    # ---- THE FINGERPRINT CACHE, PERSISTED BESIDE THE FOLD -------------------------------------
    #
    # WHY. The in-memory cache above saves ~8 min per epoch, but only after the FIRST epoch of each
    # PROCESS: it is not in the resume bundle, so every restart re-pays the hashing of 4,880
    # trunks, cifs and bioassembly pickles. Review caught this, and it matters more than it looks
    # -- this project restarted four times in one day, and a 500-epoch run will restart again.
    #
    # WHAT IT TRUSTS, AND WHAT THAT GIVES UP. unit_fingerprint is a pure function of SCHEMA,
    # code_fp, loss_fp, the job cif, the bioassembly pickle, the indices row and the trunk. A fresh
    # process currently re-reads all of those, which re-verifies them. Persisting replaces that
    # with a stat signature -- size and mtime_ns of every file the fingerprint covers. That is the
    # same bargain phase_k_eval's --join-cache already makes ("the cache key carries each trunk's
    # size and mtime, so a refold or rebuild invalidates it"), and it is a real reduction in
    # checking: a file rewritten with its size and mtime preserved would go unnoticed. Everything
    # that rewrites these files -- a refold, a rebuild, the 2026-10-14 geometry fix -- changes mtime.
    #
    # ONLY THE CONTENT HALF IS PERSISTED, AND THAT IS THE ~43 MIN FIX. Version 1 stored the WHOLE
    # fingerprint and refused a file whose stored code_fp or loss_fp differed from this process's,
    # dropping all ~11,040 entries at once -- so every edit to phase_j_build_cache or to the loss
    # config threw away the entire cache and the run re-SHA'd ~243 MB per unit from scratch, ~43 min
    # off the front of the launch. But `code` and `loss` are three short strings this process
    # already holds and they cannot change what sha256(trunk) is. So the file now stores only
    # BC.unit_content_fingerprint's output -- cif|bio|idx|trunk -- and the schema/code/loss prefix
    # is recomposed at every use by BC.unit_fingerprint(..., content=...). The composed string is
    # byte-identical to version 1's, gated by phases/test_unit_fingerprint_split.py against a
    # literal of the pre-split format, so the provenance comparison is unchanged: a stale code_fp
    # still mismatches the label's stored fingerprint and still raises, exactly as before. code_fp
    # and loss_fp are still written into the file, as a record of what wrote it, and are no longer
    # read for invalidation.
    #
    # THE STAT SIGNATURE IS STILL THE WHOLE INVALIDATION, and it covers every file the content half
    # hashes -- trunk, cif, bioassembly, indices. Nothing is adopted from disk without it matching.
    #
    # PER RANK, AND ALL RANKS' FILES ARE READ. Each rank sees a third of the units and the shuffle
    # moves that third every epoch, so one rank's file covers only part of the manifest. Writing
    # one file per rank and loading every one of them accumulates coverage across epochs and across
    # runs without any rank having to write what another measured.
    _FP_CACHE_VER = 2
    _fp_write_root = a.out if a.local_fingerprint_cache else roots[0]
    _fp_disk = os.path.join(_fp_write_root, f"unit_fingerprints.r{rank}.json")

    def _fp_sig(pdb, trunk_p):
        out = []
        for path in (trunk_p,
                     os.path.join(a.mmcif_dir, f"{pdb}.cif"),
                     os.path.join(a.bio_dir, f"{pdb}.pkl.gz"),
                     a.indices):
            try:
                st = os.stat(path)
                out.append(f"{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                out.append("absent")
        return "|".join(out)

    def _unit_fp(pdb, trunk_p, memo=None):
        """The COMPOSED provenance string for (pdb, trunk_p), memoised through its content half.

        THE ONE PLACE unit_fingerprint IS CALLED FROM. Both callers -- resolve_trunk's candidate
        loop and run_unit's per-unit re-assertion -- used to call BC.unit_fingerprint directly and
        each kept its own `if key not in cache` dance around it. Two call sites meant two chances
        for the memoisation and the timing to drift apart; this is one.

        WHAT IS MEMOISED AND WHAT IS NOT. The four SHAs (cif, bioassembly, indices rows, trunk) are
        memoised, in `_fp_content`, and that memo is what survives to disk. schema, code_fp and
        loss_fp are re-composed on every call from THIS process's values, so a cache written by a
        different checkout cannot smuggle its code_fp into a comparison -- the composed string is
        always this process's claim about this process's code. `_fp_cache` then holds the composed
        result so a repeat call is one dict lookup.

        `memo` OVERRIDES THE COMPOSED CACHE ONLY, deliberately: resolve_trunk takes a caller-
        supplied dict for the composed strings, and the content memo stays global because it is
        keyed on file identity and nothing else.
        """
        memo = _fp_cache if memo is None else memo
        key = (pdb, trunk_p)
        hit = memo.get(key)
        if hit is not None:
            return hit
        content = _fp_content.get(key)
        if content is None:
            _t0 = time.perf_counter()
            content = BC.unit_content_fingerprint(a, pdb, trunk_p)
            # A WORKER'S HASH GOES IN ITS OWN BUCKET, because `fingerprint_hash` is in _EXCL -- the
            # sum that is subtracted from the epoch's wall clock to get the residual. Several
            # warmer threads hashing concurrently with the main thread can put MORE than the
            # epoch's wall clock into that bucket and drive the printed residual negative. That is
            # precisely the double-count the `rank_pass_a` comment on _EXCL was written about; it
            # already applied to the cropped arm's _pf_worker and this makes it explicit for both.
            # fingerprint_hash_warm is reported and is in neither _EXCL nor _leaves.
            _tick("fingerprint_hash" if threading.current_thread() is threading.main_thread()
                  else "fingerprint_hash_warm", _t0)
            # THE SIGNATURE IS TAKEN NOW, NOT AT SAVE TIME. _fp_cache_save used to re-stat at the
            # boundary, so a file rewritten between the hash and the save was persisted with a
            # signature describing the NEW file and content describing the OLD -- the one direction
            # a provenance cache must never be wrong in. Taking it beside the hash makes the pair
            # consistent by construction. (Version 1 had the same pattern; this is a strengthening,
            # not a regression fix.)
            _fp_sig_at_hash[key] = _fp_sig(pdb, trunk_p)
            _fp_content[key] = content
        fp = BC.unit_fingerprint(a, pdb, trunk_p, code_fp, loss_fp, content=content)
        memo[key] = fp
        return fp

    def _fp_cache_load(label="startup"):
        """Adopt every rank's CONTENT fingerprints whose stat signature still holds.

        CALLED AT EVERY EPOCH BOUNDARY, NOT ONLY AT STARTUP, so the three ranks pool their work.
        Each rank hashes only the units it was dealt and the three jointly cover all 6,903 units in
        epoch 1 -- but a rank that never loaded its siblings' files re-hashed, from epoch 2 onward,
        every unit the shuffle moved onto it. Reloading after _fp_cache_save at the boundary makes
        epoch 2 free for all three instead of one.

        IT CANNOT UNDO A HASH THIS PROCESS COMPUTED. Entries already in `_fp_content` are skipped
        before the signature is even looked at, so an adopted entry only ever fills a hole.
        """
        kept = dropped = 0
        paths = {path for root in {roots[0], _fp_write_root}
                 for path in glob.glob(os.path.join(root, "unit_fingerprints.r*.json"))}
        for fp_path in sorted(paths):
            try:
                with open(fp_path) as fh:
                    blob = json.load(fh)
            except (OSError, ValueError):
                continue
            # A STALE SCHEMA INVALIDATES THE WHOLE FILE: version 1 stored composed fingerprints
            # under the key "fp" and there is no way to recover the content half from one, since
            # the prefix it was composed with is whatever that process held. code_fp and loss_fp
            # are NOT checked -- that was the bug, see the block comment above.
            if blob.get("ver") != _FP_CACHE_VER:
                dropped += len(blob.get("entries", {}))
                continue
            for key, ent in blob.get("entries", {}).items():
                pdb, _, tp = key.partition("\t")
                if not tp or (pdb, tp) in _fp_content:
                    continue
                if ent.get("content") and ent.get("sig") == _fp_sig(pdb, tp):
                    _fp_content[(pdb, tp)] = ent["content"]
                    # THE SIGNATURE JUST VERIFIED, carried forward so a later save re-writes what
                    # was actually checked rather than re-statting at the boundary.
                    _fp_sig_at_hash[(pdb, tp)] = ent["sig"]
                    kept += 1
                else:
                    dropped += 1
        # AT A BOUNDARY, ONLY ADOPTIONS ARE WORTH A LINE. `dropped` is sticky -- a save only ever
        # adds, so an entry whose inputs really did change is re-reported at every boundary for the
        # rest of the run -- and one such line per epoch per rank is noise, not information.
        if kept or (dropped and label == "startup"):
            print(f"fingerprint cache ({label}): {kept} content entry(ies) reused from "
                  f"{roots[0]}, {dropped} invalidated by a changed input or an older cache "
                  f"version", flush=True)
        return kept

    def _fp_cache_save():
        """Atomic, and only ever ADDS to what this rank already had on disk."""
        try:
            with open(_fp_disk) as fh:
                prev = json.load(fh)
            entries = prev.get("entries", {}) if prev.get("ver") == _FP_CACHE_VER else {}
        except (OSError, ValueError):
            entries = {}
        # list(), BECAUSE A WARMER THREAD CAN STILL BE WRITING IT. _tr_worker calls resolve_trunk,
        # which fills _fp_content, and a warmer that outlived _tr_end's join would make this
        # "RuntimeError: dictionary changed size during iteration" -- a crash at an epoch boundary,
        # after the epoch's work, which is the worst possible moment. A snapshot costs one list of
        # ~11,040 tuples. The signature comes from the hash, not from a fresh stat; see _unit_fp.
        for (pdb, tp), content in list(_fp_content.items()):
            entries[f"{pdb}\t{tp}"] = {"content": content,
                                       "sig": _fp_sig_at_hash.get((pdb, tp)) or _fp_sig(pdb, tp)}
        tmp = _fp_disk + ".tmp"
        try:
            with open(tmp, "w") as fh:
                json.dump({"ver": _FP_CACHE_VER, "code_fp": code_fp, "loss_fp": loss_fp,
                           "entries": entries}, fh)
            os.replace(tmp, _fp_disk)
        except OSError as e:
            # A CACHE IS NOT WORTH A RUN. Reported and dropped.
            print(f"  WARNING: could not write {_fp_disk} ({e}); the next process re-hashes",
                  flush=True)

    # ---- UNIT PREFETCH: the CPU half of the crop, run ahead on a worker thread ---------------
    #
    # WHY. Measured on epoch 5: crop_slice is 23.0 min of a 73.1 min epoch and the GPU is idle for
    # all of it -- each rank prepares a unit on ONE core (90% of one core on a 288-core box),
    # then runs that unit's 5 poses on the GPU, then prepares the next. GPU busy time is ~20 min
    # of 73. The two phases take turns when they could overlap.
    #
    # NOT PARALLELISM -- OVERLAP. Threading the slice itself does not help: measured 0.088 s at
    # OMP=1, 0.084 at 4, 0.144 at 16. It is memory-bound numpy indexing, not BLAS. What helps is
    # doing it while the GPU is busy with the previous unit.
    #
    # THE WORKER NEVER TOUCHES CUDA. It calls slice_cached_unit with dev=cpu and hands back host
    # tensors; the main thread moves them. Only one thread ever issues CUDA work, which is the
    # whole reason this is safe to do with a thread rather than a process.
    #
    # BOUNDED AT --prefetch-units, default 1. Each cached slice is ~30 MB at our crop sizes, so a
    # depth of 1 costs ~30 MB per rank and a depth of 4 ~120 MB -- nothing against 250 GB, but the
    # queue is bounded anyway so a fast worker cannot run away with memory while the GPU lags.
    _pf_q = None
    _pf_thread = None
    _pf_stop = threading.Event()

    def _cpu_crop(pdb, lab_p, trunk_p):
        """The expensive CPU half, with no device in sight. Returns None if no crop is definable.

        TIMED IN FOUR STAGES, because this was a black box and every number anyone quoted about it
        had to be DERIVED from the epoch total. That is not good enough to tell the two
        explanations of a shrinking prefetch wait apart: the trunk read genuinely getting faster
        (a real win) and the same work merely moving from the main thread into this one (no win).
        Stage `cpucrop_trunk` falling while `cpucrop_tokens` and `cpucrop_slice` hold constant is
        the signature of the first. It also settles a gap nobody could close: a warm-cache bench
        on 10 units put the whole crop at 0.291 s while the live worker appeared to use ~0.485 s.

        The counters are shared with the main thread, which runs this inline on a prefetch miss.
        `+=` on a defaultdict is not atomic, so a simultaneous miss can lose one sample out of
        thousands. That is acceptable for a diagnostic and is NOT acceptable for anything the run
        branches on; nothing branches on these.
        """
        _t = time.perf_counter()
        lab_l = np.load(lab_p, allow_pickle=True)
        _tick("cpucrop_label", _t)
        _t = time.perf_counter()
        zc = np.load(trunk_p)
        _tick("cpucrop_trunk", _t)
        _t = time.perf_counter()
        kt, ka = _crop_masks(pdb, zc)
        _tick("cpucrop_tokens", _t)
        if kt is None:
            return ("nocrop", None, None)
        _t = time.perf_counter()
        # MAP z_trunk WHEN ASKED. The uncropped path has had this since --trunk-memmap landed
        # (phase_k_train.py:5408); the cropped path never took it and read the whole member.
        _zt_src = None
        if a.trunk_memmap:
            try:
                _zt_src = RC.npy_memmap(trunk_p, "z_trunk")
            except Exception:                                       # noqa: BLE001
                _zt_src = None
            # COUNTED, NOT INFERRED. npy_memmap REJECTS a member it cannot map -- deflated, bad
            # header, non-C-order, wrong span -- by RETURNING None rather than raising, so the
            # except clause above never fires for the ordinary failure and a run could report
            # --trunk-memmap while mapping nothing at all. Two counters, so the epoch line says
            # what fraction was actually mapped. Raised in external review of 03970def.
            _TN["trunk_mapped" if _zt_src is not None else "trunk_memmap_fallback"] += 1
        sl = BC.slice_cached_unit(zc, lab_l, kt, ka, torch.device("cpu"), torch, zt_src=_zt_src,
                                  pdb=pdb, seed=int(os.path.basename(lab_p)[:-4].split("_")[-1]),
                                  extras=_xp_specs, roots=_roots)
        _tick("cpucrop_slice", _t)
        return ("ok", kt, sl)

    def _pf_worker(units):
        # ROUND-ROBIN SLICES, so worker w takes units[w::W] and the queue is fed in roughly the
        # order the main loop consumes. Roughly, not exactly: with W workers the arrival order
        # can run ahead by up to W units, which is what _pf_pending absorbs.
        for _k, t in enumerate(units):
            if _pf_stop.is_set():
                break
            pdb_, lab_p_, cands_ = t
            try:
                trunk_p_ = resolve_trunk(pdb_, lab_p_, cands_)
                # THE READAHEAD BELONGS TO THE THREAD THAT DOES THE READING. _prefetch() is also
                # issued by the MAIN loop for unit i+1, but with --prefetch-units 2 this worker is
                # already 2-3 units past the main loop, so that hint lands on a trunk this thread
                # has ALREADY read -- it is issued behind the only consumer it exists to help, and
                # its own timer confirms it is free and useless there (prefetch_issue 0.0m/1460).
                # Measured on j583i8: the worker sits at 49% of one core with the device at
                # 553 MB/s and ~250 MB of z_trunk per unit, i.e. ~0.505 s/unit blocked in read()
                # against 0.715 s/unit of main-thread work -- so the WORKER sets the epoch length
                # and 6.7 of 24.1 min is the main thread waiting on it.
                if _k + 1 < len(units):
                    _n = units[_k + 1]
                    try:
                        _prefetch(resolve_trunk(_n[0], _n[1], _n[2]))
                    except BaseException:         # noqa: BLE001 -- a bad NEXT unit must not kill
                        pass                      # THIS one; it reports itself when reached.
                res = _cpu_crop(pdb_, lab_p_, trunk_p_)
            except BaseException as e:            # noqa: BLE001 -- see below
                # THE WORKER NEVER KILLS THE RUN. Anything it fails on is handed back as a miss
                # and the main thread redoes that unit inline, where the real error surfaces with
                # its own diagnostics. A prefetcher that can crash training is worse than none.
                res = ("error", type(e).__name__, str(e)[:120])
            while not _pf_stop.is_set():
                try:
                    _pf_q.put((lab_p_, res), timeout=1.0)
                    break
                except queue.Full:
                    continue

    _pf_pending = {}
    # UNITS THAT WERE DELIVERED AND THEN EVICTED. A worker emits each unit exactly ONCE, so an
    # evicted result can never return to the queue -- and _pf_take's loop only exits on a match or
    # on the budget expiring, so without this it waits the FULL 120 s for something that no longer
    # exists, then recrops inline. The eviction pops in insertion order, i.e. the lowest-numbered
    # stashed unit, which is precisely the one the main loop asks for next: so one eviction becomes
    # a cascade of 120 s waits. Reproduced on CPU in run_logging/prefetch_deadlock_repro.py --
    # W=1 gives 400 hits and 0 stalls, W=4 gives 40 consecutive full-budget stalls and does not
    # recover. That is ggfhj5's epoch 12: every rank at 0% GPU in futex_wait, nine minutes with no
    # trajectory write, and --dist-timeout-min 240 keeping anything from erroring out. Recording
    # the eviction turns each of those waits into an immediate inline recrop.
    _pf_dropped = set()
    # HIT/MISS IS REPORTED, because "crop_slice did not move" is how the first version's total
    # failure went unnoticed -- the inline fallback ticks the same counter as the fast path.
    _pf_stat = {"hit": 0, "miss": 0, "wait_s": 0.0, "dropped": 0, "exhausted": 0}

    def _pf_take(lab_p, budget_s=120.0):
        """The prefetched result for this unit, WAITING for the worker if it is not ready yet.

        IT MUST BLOCK, AND get_nowait() IS WHY THE FIRST VERSION DID NOTHING. Measured on the
        smoke test: crop_slice 0.70 s/unit with the prefetch on against 0.71 s/unit with it off.
        A non-blocking take gives up the instant the queue is empty, which at a cold start is a
        PERMANENT MISS CASCADE:

          unit 0  queue empty (worker just started) -> None -> main thread crops unit 0 inline,
                  0.70 s, while the worker crops the same unit 0
          unit 1  queue holds unit 0's result; k != lab_p so it is stashed and the loop goes round;
                  queue now empty -> None -> main thread crops unit 1 inline
          ...     the worker stays exactly one unit behind forever, every take misses, and a core
                  is burned recomputing what the main thread just computed

        The main thread never waited even once, so the worker never got the head start it needed
        to pull ahead. Blocking costs nothing against the alternative -- the worker is already
        partway through this very unit, and doing it inline means doing the whole thing -- and
        after one wait the main thread is on the GPU for ~0.84 s/unit while the worker fills the
        queue to --prefetch-units and every later take is a hit.

        THE BUDGET IS A DEADLOCK GUARD, NOT A TUNABLE. The worker emits exactly one result per
        unit, in the main loop's own order, and hands back ("error", ...) rather than dying, so
        the awaited result always comes. 120 s against a 0.7 s crop means the worker is gone;
        then this returns None and the unit is cropped inline exactly as before.

        IN ORDER, WITH A SMALL HOLDING BUFFER. Results that arrive early are held by lab_p rather
        than discarded.
        """
        if lab_p in _pf_pending:
            _pf_stat["hit"] += 1
            return _pf_pending.pop(lab_p)
        if _pf_q is None:
            return None
        # ALREADY DELIVERED AND EVICTED: it will never arrive again, so do not wait for it.
        if lab_p in _pf_dropped:
            _pf_dropped.discard(lab_p)
            _pf_stat["dropped"] += 1
            _pf_stat["miss"] += 1
            return None
        _t_w = time.perf_counter()
        deadline = _t_w + budget_s
        while True:
            # EVERY WORKER HAS FINISHED ITS STRIDE AND THE QUEUE IS EMPTY, so nothing more can
            # ever arrive. Observed in the reproduction: with W=4 the workers exit while the main
            # loop is still asking for units, after which EVERY remaining take cost the whole
            # budget. Waiting here is waiting on no one.
            if (_pf_thread is not None
                    and not any(_t.is_alive() for _t in _pf_thread)
                    and _pf_q.empty()):
                _pf_stat["exhausted"] += 1
                _pf_stat["miss"] += 1
                _pf_stat["wait_s"] += time.perf_counter() - _t_w
                return None
            try:
                k, v = _pf_q.get(timeout=max(0.05, deadline - time.perf_counter()))
            except (queue.Empty, AttributeError):
                _pf_stat["miss"] += 1
                _pf_stat["wait_s"] += time.perf_counter() - _t_w
                return None
            if k == lab_p:
                _pf_stat["hit"] += 1
                _pf_stat["wait_s"] += time.perf_counter() - _t_w
                return v
            _pf_pending[k] = v
            # SIZED FOR THE WORKERS, not a flat 8. W workers racing can deliver up to ~W units
            # ahead of the one wanted, and evicting a result that has not been consumed yet
            # turns into a miss and an inline recrop -- the very work the prefetch exists to
            # avoid. Each held slice is ~30 MB, so this is tens of MB per rank.
            if len(_pf_pending) > max(16, 8 * max(1, a.prefetch_workers)):
                # EVICT THE NEWEST, NOT THE OLDEST.
                #
                # `next(iter(...))` is insertion order, so this dropped the LOWEST-numbered unit
                # -- which, because the main loop consumes in that same order, is precisely the
                # one it is about to ask for. Every eviction therefore bought a guaranteed miss
                # and an inline recrop of the full trunk on the main thread.
                #
                # It got worse when the crop got faster: making _cpu_crop ~4.6x cheaper let the
                # workers run hundreds of units ahead instead of the "~W" this comment used to
                # claim, so on rdi25k epoch 5 the hit rate fell 68-80% -> 34-58% and evictions
                # doubled to 980-1,524 per rank. The feature partly cannibalised itself.
                #
                # The newest entry is the one the main loop will want LAST, so dropping it costs
                # the least and the entry it wants next survives. Found in adversarial review.
                _dk = next(reversed(_pf_pending))
                _pf_pending.pop(_dk)
                _pf_dropped.add(_dk)

    # DID THE CROP PREFETCH ACTUALLY START THIS EPOCH? Read by the epoch report, which cannot use
    # _pf_thread (it is cleared by _pf_end, which runs first) and must not use a.prefetch_units
    # (set on uncropped arms, where _pf_start now declines).
    _pf_started = [False]

    def _pf_start(units):
        nonlocal _pf_q, _pf_thread
        _pf_started[0] = False
        if not a.prefetch_units:
            return
        # NOT ON AN UNCROPPED ARM, where every result is thrown away. _pf_take is reached only
        # inside `if _USE_CROP` (then `a.crop_margin > 0 or a.crop_tokens`, now bool(a.crop_pool)),
        # so with the crop off these workers ran a full np.load plus a crop-mask build plus
        # slice_cached_unit per unit and nobody ever
        # consumed one -- then blocked forever on a full put() once --prefetch-units x
        # --prefetch-workers results had piled up, holding those slices in RSS for the whole epoch.
        # The default arm passes --prefetch-units 2 --prefetch-workers 4, so that is 8 wasted
        # crops and 8 retained slices on every uncropped run to date. The uncropped path has its
        # own warmer (_tr_step_start) and does not use this queue.
        if not (_USE_CROP):
            return
        _pf_stop.clear(); _pf_pending.clear(); _pf_dropped.clear()
        _pf_stat.update(hit=0, miss=0, wait_s=0.0, dropped=0, exhausted=0)
        _w = max(1, a.prefetch_workers)
        # DEEP ENOUGH FOR EVERY WORKER TO BE IN FLIGHT. At maxsize 1 with W workers, W-1 of them
        # block on put() and the extra threads buy nothing.
        _pf_q = queue.Queue(maxsize=max(1, a.prefetch_units) * _w)
        _pf_thread = [threading.Thread(target=_pf_worker, args=(units[i::_w],), daemon=True)
                      for i in range(_w)]
        for _t in _pf_thread:
            _t.start()
        _pf_started[0] = True

    def _pf_end():
        nonlocal _pf_q, _pf_thread
        if _pf_thread is None:
            return
        _pf_stop.set()
        for _t in _pf_thread:
            # DRAIN BETWEEN JOINS, not once before them. A worker blocked on a full put() never
            # sees the stop flag, so draining once and then joining W threads deadlocks on the
            # second one as soon as the first refills the queue.
            while True:
                try:
                    _pf_q.get_nowait()
                except queue.Empty:
                    break
            _t.join(timeout=30)
        _pf_thread = None; _pf_q = None; _pf_pending.clear(); _pf_dropped.clear()

    def _to_dev(x):
        """Move a slice_cached_unit payload onto the device, structure preserved."""
        if torch.is_tensor(x):
            return x.to(dev, non_blocking=True)
        if isinstance(x, dict):
            return {k: _to_dev(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(_to_dev(v) for v in x)
        return x

    def _prefetch(path):
        """Ask the kernel to read a trunk ahead, so its I/O overlaps the current unit's compute.

        posix_fadvise(WILLNEED) rather than a thread and a queue: it is one syscall, it cannot
        race anything, and it adds no Python-side buffer. The bytes land in PAGE CACHE, which is
        reclaimable -- so this does not raise this process's RSS against --max-rss-gb and does not
        lower MemAvailable in the way that matters to other users of the box. Under memory pressure
        the kernel simply drops the readahead and the subsequent read is a normal cold read.

        BOUNDED AT ONE UNIT AHEAD, deliberately. A deeper queue would have several ~205 MB trunks
        in flight per rank for a loader that consumes them strictly in order, which buys nothing
        and evicts cache that the three ranks are competing for.
        """
        if not hasattr(os, "posix_fadvise") or not path:
            return
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_WILLNEED)
        except OSError:
            pass
        finally:
            os.close(fd)

    def resolve_trunk(pdb, lab_p, cands, want_fp_cache=None):
        _ck = (pdb, lab_p)
        if _ck in _trunk_choice:
            return _trunk_choice[_ck]
        want_fp_cache = _fp_cache if want_fp_cache is None else want_fp_cache
        """Pick the trunk whose PROVENANCE matches this label, not the first filename that exists.

        THE FIRST MATCHING FILENAME IS NOT THE RIGHT TRUNK. The multi-root lookup took it, so a
        label built from one root's trunk could be paired with another root's trunk of the same name
        -- and since the label is a PER-POSE permutation of its own trunk's poses, that pairs a pose
        with another run's permuted label and trains on it. Review round 8 reproduced exactly that
        with a fold_regen label and a fold trunk.

        The stored fingerprint names its trunk by content hash, so the trunk is chosen BY it. Two
        candidates matching is ambiguous and refused rather than resolved arbitrarily.
        """
        # STALENESS IS NOT CHECKED HERE ANY MORE. It is checked ONCE, per label, in
        # phase_k_alignment_preflight, which compares cif|bio|trunk and names every label that has
        # to be rebuilt. Repeating it on every load bought nothing and cost a sha256 of a ~205 MB
        # trunk per unit; worse, it tied label validity to a hash of the BUILDER'S SOURCE, so an
        # edit to a comment in phase_j_build_cache.py invalidated every label on disk. The rule for
        # code changes is now a habit rather than a guard: change how labels are computed, rebuild
        # the labels.
        #
        # WHAT THIS FUNCTION STILL DOES is pick WHICH trunk goes with this label when more than one
        # candidate exists -- a fold and a fold_regen copy, say. That is selection, not validation,
        # and getting it wrong pairs a label with another run's permuted trunk (review round 8
        # reproduced exactly that). With a single candidate there is nothing to choose, so the
        # common path now returns immediately and hashes nothing.
        if len(cands) == 1:
            _trunk_choice[_ck] = cands[0]
            return cands[0]
        stored = str(np.asarray(np.load(lab_p, allow_pickle=True)["fingerprint"]))
        ok = []
        for tp in cands:
            if _unit_fp(pdb, tp, memo=want_fp_cache) == stored:
                ok.append(tp)
        if len(ok) == 1:
            _trunk_choice[_ck] = ok[0]
            return ok[0]
        if not ok:
            # WHICH FIELD DIFFERS IS THE ACTIONABLE PART. "stale" with no detail cannot be acted on,
            # and the fields are not equally serious: cif, bio, idx and trunk say the label was
            # built from DIFFERENT DATA, while code says only that the builder's source has changed.
            def fields(fp):
                out = {}
                for part in fp.split("|"):
                    if "=" in part:
                        k, v = part.split("=", 1); out[k] = v
                return out
            want_f = fields(_unit_fp(pdb, cands[0], memo=want_fp_cache))
            got_f = fields(stored)
            diff = sorted(k for k in set(want_f) | set(got_f) if want_f.get(k) != got_f.get(k))
            if diff == ["code"] and a.allow_code_drift:
                if not code_drift["warned"]:
                    print(f"  ACCEPTING CODE DRIFT (--allow-code-drift): labels were built by "
                          f"code={got_f.get('code')}, this run is code={want_f.get('code')}. Every "
                          f"data field matches -- cif, bio, idx, trunk, loss, schema -- so the "
                          f"labels are correct but not reproducible from this checkout.")
                    code_drift["warned"] = True
                code_drift["n"] += 1
                return cands[0]
            _STALE_OK = {"code", "bio", "cif", "idx"}
            raise SystemExit(
                f"STOP: {lab_p} does not match its inputs. No trunk among {cands} reproduces its "
                f"fingerprint.\n  field(s) differing: {diff}\n"
                + "".join(f"    {k}: label {got_f.get(k)} vs now {want_f.get(k)}\n" for k in diff)
                + (f"  Only `code` differs, so the DATA provenance is intact; pass "
                   f"--allow-code-drift to accept that explicitly.\n" if diff == ["code"] else "")
                + f"  Otherwise rebuild with phase_j_build_cache.py --only {pdb}.")
        raise SystemExit(f"STOP: {len(ok)} trunks match {lab_p}'s fingerprint: {ok}. Ambiguous "
                         f"provenance is refused rather than resolved arbitrarily.")

    def run_unit(pdb, lab_p, trunk_p):
        # WHERE THE RESIDUAL IS, SPLIT ONCE. Epoch 17 left 14.9 min of 143.9 unaccounted -- the
        # second-largest single item in the table and the only one nobody can act on, because
        # "residual" does not say whether it is inside a unit or between units. unit_setup closes
        # the first half of that question: it covers everything from entering a unit to the moment
        # its first pose starts, which is the trunk read, the fingerprint, the dataset item and
        # the loss-feature prep that the existing per-step buckets step over. Whatever is left
        # after this is OUTSIDE the units, and that is a different fix.
        #
        # NOT A _gpu_span. This region launches no kernels of its own; a CUDA event here would
        # time the queue drain of the previous unit's poses and attribute it to setup.
        """Train on one blueprint's poses and yield group metrics."""
        _t_unit_setup = time.perf_counter()
        arm_seed = os.path.basename(lab_p)[:-4]
        _t_lab = time.perf_counter()
        lab = np.load(lab_p, allow_pickle=True)
        _tick("label_open", _t_lab)
        # THE CACHE'S PROVENANCE IS REQUIRED, NOT OPTIONAL. build_cache stores a `fingerprint` of
        # the job cif, bioassembly, index rows, trunk and code the label was built from, plus a
        # `schema`. Training read neither, so a label written by older code or from inputs that have
        # since changed would be trained on with nothing noticing. The lf_* loss features are the
        # same story: `if kk in lab` silently fell back to the LIVE features, which are not the ones
        # the label was built against -- exactly the substitution the replay gate exists to detect.
        for req in ("fingerprint", "schema", "label_coordinate", "label_coordinate_mask",
                    "sample_index"):
            if req not in lab:
                raise SystemExit(f"STOP: {lab_p} has no `{req}`. It was written by an older "
                                 f"build_cache; rebuild it before training.")
        if int(np.asarray(lab["schema"])) != int(BC.SCHEMA):
            raise SystemExit(f"STOP: {lab_p} is schema {int(np.asarray(lab['schema']))}, this code "
                             f"expects {int(BC.SCHEMA)}. Rebuild the cache.")
        # THE FINGERPRINT IS COMPARED, NOT MERELY PRESENT. resolve_trunk already proved one trunk
        # reproduces it; this re-asserts against the trunk actually being used, so the two cannot
        # come apart if resolve_trunk is ever bypassed.
        # THE FINGERPRINT COMPARISON IS GONE, on the owner's instruction. A label now pairs
        # with its pose file BY FILENAME and nothing else. Staleness is handled by rebuilding, not
        # by refusing at load: the orphan sweep made the pairing 1:1 (7,309 train / 2,490 val,
        # verified), and the atom-order preflight remains the one check, run once per structure.
        #
        # WHAT THIS GAVE UP, STATED ONCE: a label whose pose coordinates changed under the same
        # filename will no longer be caught. The agreed replacement is that regenerated poses,
        # bioassemblies and labels go into a NEW versioned directory rather than overwriting in
        # place, so a run points at one version and cannot mix two.
        _missing_lf = [k for k in BC.LOSS_FEATS if f"lf_{k}" not in lab]
        if _missing_lf:
            raise SystemExit(f"STOP: {lab_p} stores no lf_ array for {_missing_lf}. Falling back to "
                             f"the live features would score the label against features it was not "
                             f"built with. Rebuild the cache.")
        # BOTH LOADERS, as the replay does. load_trunk gives the NUMPY features that
        # check_alignment compares against the dataset's -- it calls np.asarray, so handing it the
        # device tensors raises "can't convert cuda:0 device type tensor to numpy". load_unit gives
        # the device tensors the head consumes, and reverses the bf16-as-uint16 storage.
        # check_alignment ran once per structure in the preflight --minimal-items requires.
        # THE CROP, WHEN ASKED FOR. The head's tensors and the loss's features come out of
        # slice_cached_unit together, from one pair of masks, so there is no path on which one side
        # is cropped and the other is not -- the misalignment the re-indexing gate exists to catch.
        # _crop_masks REFUSES rather than returning no mask: under --crop-pool, the one crop rule,
        # a structure with no pool entry stops the run instead of silently training on the whole
        # structure. (The retired contact-plus-margin rule returned (None, None) when a crop was
        # not definable and this path trained uncropped, counted; that rule is gone.)
        crop_slice = None
        if _USE_CROP:
            _pre = _pf_take(lab_p) if a.prefetch_units else None
            if _pre is not None and _pre[0] == "ok":
                _t1 = time.perf_counter()
                crop_slice = _to_dev(_pre[2])
                _tick("crop_slice", _t1)
                _T["cropped_tokens"] += float(_pre[1].sum())
                _TN["cropped_tokens"] += 1
                _TN["prefetch_hit"] += 1
                crop_stats["n"] += 1
                crop_stats["tok"] += int(_pre[1].shape[0])
                crop_stats["kept"] += int(_pre[1].sum())
                crop_stats["frames"] += int(crop_slice[8])
                crop_rows.append({"pdb": pdb, "unit": arm_seed, "n_tok": int(_pre[1].shape[0]),
                                  "kept_tok": int(_pre[1].sum()),
                                  "frames_cleared": int(crop_slice[8]), "status": "cropped"})
                _kt = None          # the inline branches below must not run
                _skip_inline_crop = True
            else:
                _skip_inline_crop = False
                if _pre is not None and _pre[0] == "error":
                    # REPORTED, NOT SWALLOWED. The inline path will hit the same unit and raise
                    # properly if it is a real problem; this says the worker saw it first.
                    print(f"  prefetch miss on {pdb}/{arm_seed}: {_pre[1]} {_pre[2]}", flush=True)
                _TN["prefetch_miss"] += 1
            if not _skip_inline_crop:
                # SEPARATELY, because they argue for different fixes: a trunk read that dominates
                # argues for caching the cropped tensors on disk, while crop PREPARATION dominating
                # argues for caching the crop indices and nothing else.
                _t0 = time.perf_counter()
                _zc = np.load(trunk_p)
                _kt, _ka = _crop_masks(pdb, _zc)
                _tick("trunk_read_plus_crop_tokens", _t0)
                if _kt is None:
                    crop_stats["undefined"] += 1
                    crop_rows.append({"pdb": pdb, "unit": arm_seed, "n_tok": "", "kept_tok": "",
                                      "frames_cleared": "", "status": "no-crop-definable"})
                else:
                    _t1 = time.perf_counter()
                    # THE INLINE RECROP NEEDS THE MAPPING TOO, and this is the path that matters
                    # MOST because it is on the MAIN THREAD and therefore on the critical path.
                    # When --trunk-memmap landed on the cropped path it was wired only into
                    # _cpu_crop, which runs on the prefetch workers; every prefetch MISS fell
                    # through to here and still materialised the whole ~100 MB z_trunk. Measured
                    # on rdi25k epoch 5: 980 / 1,115 / 1,524 units per rank took this path, 42-66%
                    # of 2,308, which is most of why the feature returned 10% rather than the 2.4x
                    # its single-card smoke suggested. Raised in adversarial review of 03970def.
                    _zts = None
                    if a.trunk_memmap:
                        try:
                            _zts = RC.npy_memmap(trunk_p, "z_trunk")
                        except Exception:                           # noqa: BLE001
                            _zts = None
                        _TN["trunk_mapped" if _zts is not None
                            else "trunk_memmap_fallback"] += 1
                    crop_slice = BC.slice_cached_unit(
                        _zc, lab, _kt, _ka, dev, torch, zt_src=_zts, pdb=pdb,
                        seed=int(str(arm_seed).split("_")[-1]), extras=_xp_specs, roots=_roots)
                    _tick("crop_slice", _t1)
                    # THE CROPPED TOKEN COUNT, which is the workload. Equal structure counts per
                    # rank do not mean equal compute, and this is what shows it: the pair track is
                    # quadratic in tokens, so a rank handed the large end of 481-2,289 does
                    # several times the work for the same unit count.
                    #
                    # INSIDE THE else, NOT BESIDE IT. A patch left this block one level out, where
                    # a unit with no definable crop reaches _kt.sum() on None.
                    _T["cropped_tokens"] += float(_kt.sum())
                    _TN["cropped_tokens"] += 1
                    crop_stats["n"] += 1
                    crop_stats["tok"] += int(_kt.shape[0])
                    crop_stats["kept"] += int(_kt.sum())
                    crop_stats["frames"] += int(crop_slice[8])
                    crop_rows.append({"pdb": pdb, "unit": arm_seed, "n_tok": int(_kt.shape[0]),
                                      "kept_tok": int(_kt.sum()),
                                      "frames_cleared": int(crop_slice[8]), "status": "cropped"})
        if crop_slice is not None:
            (feat_head, s_inputs, s_trunk, zt, poses, _nc,
             crop_feat_loss, crop_labels, _nb) = crop_slice
        else:
            crop_feat_loss = crop_labels = None
            feat_head, s_inputs, s_trunk, zt, poses, _nc = RC.load_unit(
                trunk_p, dev, tick=_tick, memmap=a.trunk_memmap)

        _t_fc = time.perf_counter()

        def to_dev(d):
            return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in d.items()}
        if crop_feat_loss is not None:
            # THE CROPPED LOSS FEATURES, from the same masks as the head's tensors. These are the
            # per-atom and per-token arrays the loss indexes with -- plddt_m_rep_atom_mask,
            # pae_rep_atom_mask, frame_atom_index, has_frame and the rest -- so a full-size copy
            # here against a cropped prediction is the silent misalignment, not a shape error.
            feat_cache = crop_feat_loss
        else:
            # ONE SHARED BUILDER, so this and the equivalence gate cannot drift apart -- two
            # readers of one record diverging is how the reporting bug shipped twice.
            feat_cache, _ = BC.minimal_loss_inputs(lab, 0, dev, torch)

        # K SIBLINGS, DRAWN WITHOUT REPLACEMENT, BEFORE ANYTHING READS n_pose. Everything below
        # -- the pose loop, the nsample gate, the batched forward -- then sees a unit of exactly K
        # poses and needs no notion of grouping at all.
        #
        # hashlib, NOT hash(), AND THE SAME KEY SHAPE _crop_masks USES. Python salts str hashing per
        # process, so hash() would give each RANK a different draw for the same unit. Keyed by
        # (--seed, epoch, pdb, unit) it is instead a pure function of the run: identical across the
        # three arms, which is what makes them comparable, resampled every epoch, and reproducible
        # offline from the seed alone -- so there is nothing to log and nothing that can drift from
        # what was logged.
        #
        # THE LABELS COME WITH THE POSES. crop_labels holds this unit's label coordinates and masks
        # with one row per pose, sliced from the same crop, so gathering the same rows keeps pose i
        # and label i the same pose. The preflight refuses --group-k without --crop-pool because the
        # uncropped path indexes `lab` by row instead and the gather would not reach it.
        _gk = int(getattr(a, "group_k", 0) or 0)
        if _gk:
            _nfull = poses.shape[0] if hasattr(poses, "shape") else len(poses)
            if _gk > _nfull:
                raise SystemExit(
                    f"STOP: --group-k {_gk} exceeds the {_nfull} pose(s) cached for {pdb}/{arm_seed}. "
                    f"Drawing with replacement would put a sibling against itself, which pulls the "
                    f"centred residual toward zero for reasons that have nothing to do with the head.")
            if crop_labels is None:
                raise SystemExit(
                    f"STOP: --group-k {_gk} reached {pdb}/{arm_seed} with no cropped labels. The "
                    f"gather would move the poses and leave the labels behind.")
            _sdb = f"{int(a.seed)}|{int(_crop_epoch[0])}|{pdb}|{arm_seed}|group".encode()
            _grng = np.random.default_rng(
                int.from_bytes(hashlib.sha256(_sdb).digest()[:8], "big"))
            _gsel = [int(v) for v in np.sort(_grng.choice(_nfull, size=_gk, replace=False))]
            poses = poses[_gsel]
            _gcc, _gcm = crop_labels
            crop_labels = (_gcc[_gsel], _gcm[_gsel])
        n_pose = poses.shape[0] if hasattr(poses, "shape") else len(poses)
        keep_trunk_pair = pair_drop.keep(model.confidence_head.training)
        # FROM THE HEAD'S FEATURES, which carry asym_id on both paths. feat_cache does not, on the
        # minimal path: the loss never reads it, so it is not in the nine.
        n_tok = int(feat_head["asym_id"].shape[-1]) if "asym_id" in feat_head else -1
        # SIZE-CONDITIONAL CHECKPOINTING, decided here because this is the first point in the unit
        # where the token count is known and no pose has run yet. Assigned on EVERY unit rather
        # than only when it changes, so the stack can never carry a previous unit's setting into
        # this one -- a silent carry-over would be an OOM on the next large unit.
        if a.ckpt_token_threshold > 0:
            _bpc = (None if 0 <= n_tok <= a.ckpt_token_threshold
                    else (a.blocks_per_ckpt or None))
            model.confidence_head.pairformer_stack.blocks_per_ckpt = _bpc
            _ckpt_hist[0 if _bpc is None else 1] += 1
        if world > 1 and n_pose != a.nsample:
            raise SystemExit(f"STOP: {pdb}/{arm_seed} holds {n_pose} pose(s), not --nsample "
                             f"{a.nsample}. Across ranks that shifts the optimiser step onto a "
                             f"different pose and the next all-reduce deadlocks.")
        # ONE POSE, IN A FUNCTION THAT RETURNS NUMBERS.
        #
        # This was inline in the generator, which held each pose's logits, prediction dict and labels
        # in its frame ACROSS the yield -- so the caller ran backward and then began the next forward
        # while the previous pose's pair tensors were still referenced. Two fp32 pair-logit tensors at
        # 3,400 tokens x 64 bins are about 5.5 GiB, so the peaks overlapped for no reason. Review round
        # 4 reproduced the object-lifetime behaviour and was explicit that this is OVERLAPPING PEAKS,
        # not unbounded accumulation -- correcting my own claim of a leak, which rested on dividing
        # 90.4 GB by 720 poses and finding a number that happened to match a tensor size.
        #
        # A called function's frame is destroyed on return, so every large tensor here is freed before
        # the next pose allocates. backward() happens inside and only Python floats come out; the
        # optimiser step stays with the caller, which owns the accumulation count.
        #
        # EVERYTHING FROM to_dev's DEFINITION TO HERE is per-unit loss-feature preparation, which
        # sat entirely in the unaccounted residual. Review was right that BC.minimal_loss_inputs
        # was the wrong suspect for it: with every one of the 4,860 units cropping successfully,
        # crop_feat_loss is always set and both the per-unit and per-pose minimal_loss_inputs
        # branches are dead code for this workload.
        _tick("loss_feature_prep", _t_fc)

        _tick("unit_setup", _t_unit_setup)

        def _one_pose(i, nb=1):
            # nb POSES IN ONE FORWARD. The slice is the only difference: x already carried a
            # sample dimension of 1, so widening it is what the head wanted all along.
            x = poses[i:i + nb].to(dev).float() if torch.is_tensor(poses) \
                else torch.as_tensor(poses[i:i + nb], dtype=torch.float32, device=dev)
            _fe0, _fe1 = _gpu_span("gpu_forward", n_tok)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, pae, _, _ = model.run_confidence_head(
                    input_feature_dict=feat_head, s_inputs=s_inputs, s_trunk=s_trunk,
                    z_trunk=zt, pair_mask=None, x_pred_coords=x,
                    triangle_multiplicative=configs.triangle_multiplicative,
                    triangle_attention=configs.triangle_attention, inplace_safe=False,
                    use_embedding=keep_trunk_pair, chunk_size=None)
            if _fe1 is not None:
                _fe1.record()
            if pae.device != dev and (pae.device.type != "cuda" or
                    pae.device.index != torch.cuda.current_device()):
                raise RuntimeError(f"{pdb}/{arm_seed}: PAE logits landed on {pae.device}")
            logits = pae.float()
            if crop_feat_loss is not None:
                coordinates, masks = crop_labels
                labels = [
                    {"coordinate": torch.as_tensor(coordinates[j], dtype=torch.float32, device=dev),
                     "coordinate_mask": torch.as_tensor(masks[j], dtype=torch.float32, device=dev)}
                    for j in range(i, i + nb)
                ]
            else:
                if nb != 1:
                    raise SystemExit("A batched group requires per-pose cropped labels")
                _, label = BC.minimal_loss_inputs(lab, i, dev, torch)
                labels = [label]

            # Protenix treats a leading target axis as a batch axis. Call PAELoss once per
            # sibling so each prediction is compared only with its own aligned label.
            resolution = feat_cache["resolution"].item()
            if not configs.loss.resolution.min <= resolution <= configs.loss.resolution.max:
                raise SystemExit(f"{pdb}/{arm_seed}: resolution {resolution} is outside the PAE range")
            try:
                with torch.set_grad_enabled(standard_active):
                    losses = [
                        pae_loss(logits=logits[j:j + 1], pred_coordinate=x[j:j + 1].detach(),
                                 true_coordinate=label["coordinate"],
                                 coordinate_mask=label["coordinate_mask"],
                                 frame_atom_index=feat_cache["frame_atom_index"],
                                 rep_atom_mask=feat_cache["pae_rep_atom_mask"],
                                 has_frame=feat_cache["has_frame"])
                        for j, label in enumerate(labels)
                    ]
                    standard_loss = sum(losses) / nb
                    cum = sum(standard_weight * loss for loss in losses) / nb
                if _lam_c0 != 0.0:
                    _sq_l = _pae_keep["sq_list"]
                    _pm_l = _pae_keep["pm_list"]
                    if len(_sq_l) != nb or len(_pm_l) != nb:
                        raise RuntimeError(f"{pdb}/{arm_seed}: expected {nb} aligned PAE targets")

                    def _stack_c(_lst):
                        if not _lst:
                            return None
                        _p = [(_t if _t.dim() == 3 else _t.unsqueeze(0)) for _t in _lst]
                        return _p[0] if len(_p) == 1 else torch.cat(_p, dim=0)

                    _sqc = _stack_c(_sq_l)
                    _pmc = _stack_c(_pm_l)
                    if _sqc is None or _pmc is None:
                        raise SystemExit(
                            f"STOP: --centred-pae-lambda {_lam_c0} but the PAE label capture is "
                            f"empty at {pdb}/{arm_seed}. The term is defined on the error "
                            f"calculate_label produces, and nothing captured it: the capture hook "
                            f"installed for this arm did not run, so calculate_label was never "
                            f"reached for this group or the hook was replaced after install.")
                    if _centres_c["t"] is None:
                        _centres_c["t"] = _CPAE.pae_bin_centres(device=logits.device)
                    _cl, _cd = _CPAE.centred_from_capture(
                        logits, _sqc, _pmc, feat_cache["has_frame"], _centres_c["t"])
                    centred = _lam_c0 * _cl
                    cum = cum + centred if standard_active else centred
                    _cstat["n"] += 1
                    _cstat["loss"] += float(_cl.detach())
                    if _cstat["w"] is None:
                        # a.out IS the run directory, same as pae_rows_rank{rank}.csv above.
                        _cs_p = os.path.join(a.out, f"centred_rank{rank}.csv")
                        _cstat["fh"] = open(_cs_p, "a", newline="")
                        _cstat["w"] = csv.writer(_cstat["fh"])
                        if _cstat["fh"].tell() == 0:
                            _cstat["w"].writerow(["epoch", "group", "pdb", "unit", "centred_loss",
                                                  "valid_frac", "pred_sd", "true_sd", "corr"])
                    _cstat["w"].writerow([
                        # _crop_epoch, NOT `ep`: this runs inside _one_pose, and `ep` belongs to
                        # train_loop, a SIBLING function -- not an ancestor -- so `ep` is not in
                        # scope here and would have raised NameError on the very first group.
                        # _crop_epoch is the existing cross-scope carrier (set in train_loop, read
                        # by the group seed a few lines above) and holds the 0-based epoch, so +1
                        # matches the trajectory's own `epoch` column.
                        int(_crop_epoch[0]) + 1, _cstat["n"], pdb, arm_seed,
                        repr(float(_cl.detach())), repr(float(_cd["valid_frac"])),
                        repr(float(_cd["pred_sd_across_poses"])),
                        repr(float(_cd["true_sd_across_poses"])),
                        repr(float(_cd.get("centred_corr", float("nan"))))])
                    _cstat["fh"].flush()
                    _cstat["vfrac"] += float(_cd["valid_frac"])
                    _cstat["sdp"] += float(_cd["pred_sd_across_poses"])
                    _cstat["sdt"] += float(_cd["true_sd_across_poses"])
                    if _cd["centred_corr"] == _cd["centred_corr"]:
                        _cstat["corr"] += float(_cd["centred_corr"])
                        _cstat["ncorr"] += 1
                    if int(getattr(a, "centred_log", 0) or 0) and \
                            _cstat["n"] % int(a.centred_log) == 0:
                        print(f"CENTRED {pdb}/{arm_seed} group {_cstat['n']}: "
                              f"loss {float(_cl.detach()):.4f}  valid {_cd['valid_frac']:.3f} "
                              f"({int(_cd['n_valid'])} entries)  sd_pred {_cd['pred_sd_across_poses']:.3f}  "
                              f"sd_true {_cd['true_sd_across_poses']:.3f}  ratio {_cd['sd_ratio']:.3f}  "
                              f"corr {_cd['centred_corr']:.3f}", flush=True)
                    # CLEARED AFTER USE, so a later group cannot be scored against this one's
                    # target if the capture ever fails to fill -- the refusal above is only a
                    # refusal if a stale tensor cannot stand in for a missing one.
                    _pae_keep["sq_list"] = []
                    _pae_keep["pm_list"] = []
            except RuntimeError as exc:
                raise RuntimeError(f"PAE computation failed for {pdb}/{arm_seed} at pose {i}") from exc
            out = {"pae_loss": float(standard_loss.detach()), "loss": float(cum.detach()),
                   "pose": i, "n_pose_in_group": nb}
            if not all(math.isfinite(out[k]) for k in TERMS):
                raise FloatingPointError(f"{pdb}/{arm_seed} pose {i}: nonfinite PAE loss {out}")
            # The accumulation denominator counts poses, so turn the group mean into a sum.
            cum = cum * nb
            # SCALED BY THE EFFECTIVE BATCH, so summing the ranks reconstructs the full-batch mean.
            _, _be1 = _gpu_span("gpu_backward", n_tok)
            (cum / _step_poses_g[0]).backward()
            if _be1 is not None:
                _be1.record()
            # Explicit, though the return would free them anyway: this is the function's whole purpose,
            # and naming them stops a later edit from quietly hoisting one into the enclosing scope.
            return out

        _pb = max(1, int(getattr(a, "pose_batch", 1) or 1))
        # NOT ON A LARGE CROP. Activation memory goes as nb x tokens^2 (measured
        # peak_GB = 2.02 + 2.896e-05 * tokens^2 per sample), so 5 poses at 768 tokens is ~87 GB of
        # a 98 GB card -- no margin for fragmentation. At 256 it is ~11 GB. The batching is also
        # worth least exactly there: the fixed per-pose cost is 72% of a 256-token pose and 17% of
        # a 768-token one. 818 of this pool's 846 structures crop to 256, so the threshold costs
        # almost nothing. At the user's direction.
        if _pb > 1 and n_tok > int(getattr(a, "pose_batch_max_tokens", 384) or 384):
            _pb = 1
        for i in range(0, n_pose, _pb):
            _nb = min(_pb, n_pose - i)
            _t_pose = time.perf_counter()
            if a.mem_log and torch.cuda.is_available():
                _mem_ep[0] = max(_mem_ep[0], torch.cuda.max_memory_allocated(dev))
                torch.cuda.reset_peak_memory_stats(dev)
            m = _one_pose(i, _nb)
            _tick("pose_total", _t_pose)
            if a.mem_log:
                if torch.cuda.is_available():
                    _mem_ep[0] = max(_mem_ep[0], torch.cuda.max_memory_allocated(dev))
                print(f"MEM {pdb}/{arm_seed} pose {i}{'' if _nb == 1 else f'-{i + _nb - 1}'} "
                      f"tokens {n_tok}: "
                      f"allocated {torch.cuda.memory_allocated(dev) / 2**30:.2f} GB  "
                      f"peak {torch.cuda.max_memory_allocated(dev) / 2**30:.2f}  "
                      f"reserved {torch.cuda.memory_reserved(dev) / 2**30:.2f}", flush=True)
            yield m


    def outside_head_grads():
        return sum(1 for n, p in model.named_parameters()
                   if n not in set(trainable) and p.grad is not None
                   and bool(p.grad.abs().sum() > 0))

    # ONE LIST, NAMES AND TENSORS TOGETHER, at main level so both _apply_step and the gradient
    # probe read the same objects in the same order. They were built independently before, and
    # `params` lived inside _apply_step where _one_pose could not see it -- the probe would have
    # raised NameError the first time it ran. Zipping two separately-built lists also risks
    # pairing a name with the wrong tensor. Found in review of a3086ef.
    trainable_params = [(n, pp) for n, pp in model.named_parameters() if n in set(trainable)]


    def _apply_step(step):
        """Clip, assert, step. Returns (grad_norm, n_outside_head, ok).

        A FINITE LOSS DOES NOT MEAN FINITE GRADIENTS -- the loss is checked per pose already, and
        that is not the same assertion. error_if_nonfinite makes clip_grad_norm_ raise rather than
        hand inf or nan to AdamW, which would silently poison every head parameter through the
        exponential averages and never recover. The gradients are dropped and the run continues,
        counted, rather than the step being taken.
        """
        params = [pp for _n, pp in trainable_params]
        if world > 1:
            # BEFORE THE CLIP, NOT AFTER. Clipping each rank's partial gradient to norm 1 and then
            # averaging is not the same function as clipping the summed gradient, so the multi-GPU
            # run would not reproduce the single-GPU one. A rank with no gradient for a parameter
            # still has to contribute a tensor, or the collective's shapes do not line up.
            for pp in params:
                if pp.grad is None:
                    pp.grad = torch.zeros_like(pp)
            # ONE COLLECTIVE, NOT 248. The head's gradients are flattened into a single buffer, so
            # the per-call latency is paid once per step rather than once per tensor. gloo is a CPU
            # backend, so that buffer is staged through host memory and copied back.
            # ONE SYNC PER STEP, BEFORE THE TIMER STARTS. Without it the collective's timer
            # absorbs every queued kernel this rank has not finished, and the "collective" number
            # becomes mostly local compute. One sync per 290-step epoch is not the per-operation
            # synchronisation that would distort the measurement.
            _drain_gpu_spans()
            _t0 = time.perf_counter()
            flat = torch.cat([pp.grad.reshape(-1) for pp in params])
            if a.dist_backend == "gloo":
                host = flat.cpu()
                dist.all_reduce(host, op=dist.ReduceOp.SUM)
                flat = host.to(flat.device)
            else:
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            off = 0
            for pp in params:
                k = pp.grad.numel()
                pp.grad.copy_(flat[off:off + k].view_as(pp.grad))
                off += k
            # COLLECTIVE PLUS STRAGGLER WAIT, and the two cannot be separated from inside one rank:
            # a rank that arrives early blocks here until the slowest arrives. The per-rank
            # pose_total totals printed below are what separates them -- their spread IS the
            # straggler share.
            _tick("grad_collective_plus_wait", _t0)
        try:
            gn = float(torch.nn.utils.clip_grad_norm_(params, a.clip_norm,
                                                      error_if_nonfinite=True))
        except RuntimeError as e:
            nonfinite["n"] += 1
            print(f"  NON-FINITE GRADIENT at step {step} ({e}); gradients dropped, no step taken "
                  f"({nonfinite['n']} so far)")
            opt.zero_grad(set_to_none=True)
            if nonfinite["n"] > a.max_nonfinite:
                raise SystemExit(f"STOP: {nonfinite['n']} non-finite gradient(s), over "
                                 f"--max-nonfinite {a.max_nonfinite}. The learning rate or the data "
                                 f"is wrong; continuing would train on noise.")
            return float("nan"), -1, False
        outside = -1
        if step % a.grad_check_every == 0:
            outside = outside_head_grads()
            if outside:
                raise SystemExit(
                    f"STOP: {outside} parameter(s) OUTSIDE the confidence head carry a non-zero "
                    f"gradient at step {step}. FT3 freezes the trunk; this is not FT3 any more.")
        opt.step()
        opt.zero_grad(set_to_none=True)
        return gn, outside, True

    # DERIVED FROM --seeds, NOT FROM --eval-budget. The validation fold holds 100 seeds per
    # interface; the training fold holds exactly the ones this run trained on, and asking the
    # evaluator for more than exist makes it refuse rather than quietly report a thinner number.


    def build_epoch(ep):
        """This epoch's unit sequence FOR THIS RANK: K structures per step, one seed of each.

        Every rank walks the SAME structures in the SAME order and differs only in WHICH seed of
        each it takes. Every seed of a structure crops to an identical token count -- the interface
        crop is defined on the ground-truth interface rather than the predicted pose, and 0 of 488
        structures disagree across their ten seeds -- so the ranks do equal work per step and the
        collective has nothing to wait for.

        THIS REPLACES --shuffle structure PLUS shard_by_structure, which handed each rank ten
        CONSECUTIVE seeds of ONE structure. Simulated on this run's own kept_tok values that order
        leaves a 111% median per-step spread (p90 186%) and spends 38% of the critical path in
        straggler wait -- epoch 6 of 2w5to5 burned 22.6 min of 65.4 in loss_stats_collective. This
        order measures 0.0% and 0.0%, and a step spans K structures rather than `world`, so the
        gradient is built from MORE structures than before, not fewer.

        `world` does not divide ten seeds, so floor(10/world) whole groups are used and the
        remainder -- one seed per structure at world 3 -- sits out. The rng is reseeded per epoch,
        so a different seed sits out each time rather than a fixed tenth of the data never being
        trained on.
        """
        by = {}
        for _p, _lp, _c in flat:
            by.setdefault(_p, []).append((_lp, _c))
        rng_e = random.Random(a.seed + ep)
        # ASCENDING BY TOKENS when asked. The pdb tie-break keeps it deterministic across ranks
        # and epochs. A structure the manifest gave no numeric `tokens` for sorts first and is
        # named below rather than silently placed.
        _manifest_order = (a.epoch_order in ("manifest", "tokens"))
        if a.epoch_order == "tokens":
            order = sorted(by, key=lambda _q: (_sel_tokens.get(_q, 0), _q))
        elif _manifest_order:
            order = list(by)
        else:
            order = sorted(by)
            rng_e.shuffle(order)
        # A GROUP IS `world` SEEDS OF ONE STRUCTURE -- the unit of equal work.
        groups = []
        for _p in order:
            u = by[_p][:]
            if not _manifest_order:
                rng_e.shuffle(u)
            for g in range(len(u) // world):
                groups.append([(_p, _lp, _c) for _lp, _c in u[g * world:(g + 1) * world]])
        if not _manifest_order:
            rng_e.shuffle(groups)
        mine = []
        for i in range(0, len(groups), structs_per_step):
            for gi, grp in enumerate(groups[i:i + structs_per_step]):
                # ROTATED BY POSITION so a rank is not always handed the same seed slot.
                mine.append(grp[(rank + gi) % world])
        return mine

    # ONE-SHOT, so the coverage check runs on the first epoch this PROCESS sees rather than only
    # on global epoch 0, which a resume never reaches.
    _cov_checked = [False]

    def build_epoch_cover_all(ep):
        """Shuffle units across ranks with equal per-rank counts and full structure coverage."""
        import epoch_plan as _EP
        _mine = _EP.cover_all(flat, world, rank, a.seed, ep, a.epoch_order, _sel_tokens,
                              balance=False, per_step=structs_per_step)
        # THE FIRST EPOCH THIS PROCESS SEES, NOT GLOBAL EPOCH 0. Gating on `ep == 0` made the
        # guard inert on every RESUMED run -- which is most of them -- so the defect it exists to
        # catch (412 structures silently absent) would have gone unreported on exactly the runs
        # least likely to be watched closely. Confirmed on rdi25k, which resumed at ep=4 and
        # printed no coverage line at all. Raised in adversarial review.
        if is_main and not _cov_checked[0]:
            _cov_checked[0] = True
            # SAY THE COVERAGE OUT LOUD, because the failure this builder exists to fix was
            # silent: 412 structures absent from every epoch with nothing in the log.
            # THE DEAL ACTUALLY WALKED, not the round-robin one. Without balance/per_step this
            # validated a different assignment from the one the ranks use.
            _cov = _EP.coverage(flat, world, a.seed, ep, a.epoch_order, _sel_tokens,
                                balance=False, per_step=structs_per_step)
            _all = {_t[0] for _t in flat}
            print(f"  epoch plan (cover-all): {len(flat)} unit(s) over {len(_all)} structure(s); "
                  f"every rank walks {len(_mine)}; structures covered {len(_cov)} of {len(_all)}"
                  + ("" if len(_cov) == len(_all)
                     else f"  *** {len(_all) - len(_cov)} MISSING ***"), flush=True)
            if len(_cov) != len(_all):
                raise SystemExit(
                    f"STOP: --epoch-cover-all left {len(_all) - len(_cov)} structure(s) out of "
                    f"epoch {ep}. That is the defect this builder exists to prevent.")
        return _mine


    def train_loop(steps_cap, lr, tag, write_traj, from_epoch=0, from_step=0):
        for g in opt.param_groups:
            g["lr"] = lr
        rows, t0, step, n_in_accum = [], time.time(), from_step, 0
        ep_loss = {"sum": 0.0, "n": 0}
        opt.zero_grad(set_to_none=True)
        # LOCAL SUMS OVER THE WINDOW, reduced once per step. Summed rather than averaged so the
        # reduction is exact regardless of how unevenly the ranks are filled.
        batch_sum = {k: 0.0 for k in TERMS}

        def _batch_means():
            """Mean of each loss term over EVERY pose in this step, across all ranks, and the count.

            ONE COLLECTIVE for the terms and the count together: len(TERMS)+1 floats, against the
            79 MB gradient buffer already reduced every step, so the cost is not measurable. The
            count is reduced rather than assumed to be n_local * world -- the shards are equal
            length so it should be, but a number the curve depends on should not be taken on trust.

            Resets the accumulator, so it must be called exactly once per step.
            """
            nonlocal n_in_accum
            vals = [batch_sum[k] for k in TERMS] + [float(n_in_accum)]
            if world > 1:
                t = torch.tensor(vals, dtype=torch.float64)
                if a.dist_backend == "gloo":
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)
                else:
                    t = t.to(dev)
                    dist.all_reduce(t, op=dist.ReduceOp.SUM)
                    t = t.cpu()
                vals = [float(x) for x in t]
            n_tot = int(round(vals[-1]))
            # THE EPOCH'S LOSS, ACCUMULATED HERE because `vals` is already reduced over every rank
            # and is therefore bit-identical on all of them. Summing it anywhere rank-local would
            # give each rank its own epoch mean, and an early-stop decision that differs between
            # ranks leaves some in the next epoch and the rest at a barrier.
            ep_loss["sum"] += vals[TERMS.index("loss")]
            ep_loss["n"] += n_tot
            for k in batch_sum:
                batch_sum[k] = 0.0
            n_in_accum = 0
            means = {"batch_" + k: (vals[i] / n_tot if n_tot else None)
                     for i, k in enumerate(TERMS)}
            means["batch_n"] = n_tot
            return means, n_tot

        def _apply_partial(ctx=None):
            ctx = ctx or {}
            """Step on FEWER than accum_local poses, scaled by the poses that actually contributed.

            Every pose divided its loss by accum_eff, so a partial accumulation holds sum/accum_eff:
            a gradient scaled DOWN by n_contributing/accum_eff, not a mean over the poses present.
            The old code stepped on that directly, making the last step of an epoch a fraction of
            the size of every other step -- 1/256th of one, if a single pose was left. Multiplying by
            accum_eff/n_contributing restores the mean.

            The count is reduced across ranks rather than assumed to be n_local * world: the shards
            are equal length so it should be, but a step whose size depends on that assumption
            should not take it on trust.

            It also respects _apply_step's success flag. The old code incremented `step` whether or
            not a step was taken, so a non-finite gradient here advanced the step counter anyway.
            """
            nonlocal step
            # The count comes back from the same collective that reduces the loss sums, so the
            # partial step is logged with the same numbers it was taken on.
            means, n_tot = _batch_means()
            if n_tot <= 0:
                return
            scale = _step_poses_g[0] / n_tot
            tset = set(trainable)
            for _n, pp in model.named_parameters():
                if _n in tset and pp.grad is not None:
                    pp.grad.mul_(scale)
            print(f"  flushing a partial accumulation of {n_tot}/{_step_poses_g[0]} pose(s), gradient "
                  f"scaled by {scale:.4f} so the step is the same size as every other")
            _gn, _outside, ok = _apply_step(step)
            # LOGGED, because this step used to leave no row at all: the reader then spliced the
            # epoch's trailing poses into the next epoch's first window and dropped the run's final
            # remainder. partial_step marks it; batch_n says how many poses it covered.
            rows.append({"wall_s": round(time.time() - t0, 1), "step": step,
                         "unit_i": ctx.get("unit_i", -1), "pdb": ctx.get("pdb", ""),
                         "unit": ctx.get("unit", ""), "pose": ctx.get("pose", -1),
                         "lr": ctx.get("lr", float("nan")), "grad_norm": _gn,
                         "outside_head": _outside, "epoch": ctx.get("epoch", 0),
                         "step_taken": 1 if ok else 0, "nonfinite_grad": 0 if ok else 1,
                         "partial_step": 1, "step_ok": 1 if ok else 0, **means})
            if ok:
                step += 1
        def _save_resume(epochs_done, step_now):
            """Everything needed to continue: the head, AdamW's moments, the step, and a guard.

            UNDER --loss-only THIS WRITES NOTHING. AdamW never stepped, so the moments are the
            resumed bundle's or empty, and a bundle carrying them under a new epoch number would
            be a forgery of training that did not happen.

            THE OPTIMISER STATE IS THE POINT. AdamW carries a per-parameter exp_avg and exp_avg_sq,
            which is what makes its steps adaptive; restoring weights alone restarts those from zero
            and the first steps after a resume are effectively un-adapted. It roughly triples the
            file -- 76 MiB of weights, ~158 MiB of moments -- which is nothing against the 1.4 TB of
            trunks this run reads.

            The guard records what determines batch composition, so a resume into different settings
            is refused rather than silently training with moments that belong elsewhere.
            """
            p = os.path.join(a.out, f"resume_ep{epochs_done}.pt")
            tmp = p + ".tmp"
            torch.save({"head": {n: pp.detach().cpu() for n, pp in model.named_parameters()
                                 if n in set(trainable)},
                        "opt": opt.state_dict(),
                        "optimizer_parameters": trainable,
                        "frozen_dead_head": {name: parameters[name].detach().cpu()
                                             for name in frozen_names},
                        "epoch": epochs_done, "step": step_now,
                        "guard": {**checkpoint_settings,
                                 "epochs": a.epochs, "drift_history": _drift_history,
                                 "commit": _git_commit(),
                                 "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}},
                       tmp)
            # ATOMIC: a bundle half-written by a crash at the epoch boundary would be the one thing
            # a reader reaches for, so it is renamed into place only once it is complete.
            os.replace(tmp, p)
            print(f"  saved {p} ({os.path.getsize(p)/2**20:.0f} MiB: head + AdamW moments + step)",
                  flush=True)

        # AN EPOCH LOOP, BECAUSE --epochs USED TO DO NOTHING. It scaled steps_cap while the loop
        # traversed `flat` exactly once, so a request for more steps than the data provides simply
        # stopped early -- review round 7 asked for 5 optimiser steps and got 2. The data is now
        # re-traversed, reshuffled each epoch so the order is not identical, until the step cap or
        # the epoch count is reached.
        n_epochs = max(1, math.ceil(a.epochs))
        done = False
        for ep in range(from_epoch, n_epochs):
            if done:
                break
            if a.epoch_cover_all:
                ep_units = build_epoch_cover_all(ep)
            else:
                ep_units = build_epoch(ep)
            if world > 1:
                # THE RANKS MUST AGREE ON THE UNIT COUNT. If they do not, they take a different
                # number of optimiser steps and the first mismatched all-reduce hangs forever
                # rather than failing, so it is checked here where it can still be reported.
                _t = torch.tensor([len(ep_units)], device=dev)
                _mx, _mn = _t.clone(), _t.clone()
                dist.all_reduce(_mx, op=dist.ReduceOp.MAX)
                dist.all_reduce(_mn, op=dist.ReduceOp.MIN)
                if int(_mx) != int(_mn):
                    raise SystemExit(f"STOP: rank unit counts disagree ({int(_mn)}..{int(_mx)}). "
                                     f"The ranks would take different numbers of steps and deadlock "
                                     f"on the first all-reduce.")
            # a fractional last epoch takes that fraction of the units
            if ep == n_epochs - 1 and a.epochs < n_epochs:
                frac = a.epochs - (n_epochs - 1)
                ep_units = ep_units[:max(1, int(len(ep_units) * frac))]
            print(f"  epoch {ep + 1}/{n_epochs}: {len(ep_units)} unit(s)")
            # BEFORE _pf_start, NOT AFTER. The token draw is seeded from this cell and the
            # prefetch workers crop units in their own threads from the moment they start, so
            # setting it afterwards left those units drawn against the PREVIOUS epoch's value
            # while the inline path used the current one -- different token sets for poses of the
            # same structure, which is exactly the invariant the draw exists to hold. Caught by
            # test_token_dropout.py, which pins this ordering.
            _crop_epoch[0] = ep
            if ep > 0 and pair_drop.units:
                print(pair_drop.report(f"through epoch {ep}"), flush=True)
            # STARTED PER EPOCH, over THIS epoch's shuffled order, so the worker walks the units
            # in the order the main loop will consume them.
            _pf_start(ep_units)
            # PER EPOCH, like _pf_stat and for the same reason: the printed line reports an epoch,
            # and a run-cumulative counter printed as one would be a different number every time.
            _T0, _TN0 = dict(_T), dict(_TN)
            _T_TOK0 = {k: list(v) for k, v in _T_TOK.items()}
            # PEAK MEMORY PER EPOCH, reset here so each epoch reports its own rather than the
            # high-water mark of the whole run. This is the number that decides whether activation
            # checkpointing can stay off: --mem-log answers it too but emits one line per pose,
            # 8,100 per rank per epoch.
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _mem_ep[0] = 0
            ep_start_step = step
            ep_t0 = time.time()
            ep_loss["sum"], ep_loss["n"] = 0.0, 0
            for ui, (pdb, lab_p, cands) in enumerate(ep_units):
                trunk_p = resolve_trunk(pdb, lab_p, cands)
                # THE NEXT UNIT'S TRUNK, WARMED WHILE THIS ONE COMPUTES. Resolving it is cheap
                # after epoch 1 because the fingerprint is cached; on the first epoch it pays the
                # hash it would have paid a moment later anyway.
                if ui + 1 < len(ep_units):
                    _n_pdb, _n_lab, _n_cands = ep_units[ui + 1]
                    _t_pf = time.perf_counter()
                    # EXCLUSIVE OF THE HASH NESTED INSIDE IT. resolve_trunk computes
                    # unit_fingerprint, which accumulates into fingerprint_hash -- and because the
                    # prefetch reaches unit i+1 before the main loop does, it pays EVERY first-touch
                    # hash. Epoch 1 of x3k2m4 therefore reported fingerprint_hash 8.1m and
                    # prefetch_issue 8.1m as if they were separate costs when they are the same
                    # 8.1 minutes; across ranks the pairs were 8.1/8.1, 7.6/7.6, 8.5/8.6. The
                    # budget subtracted it twice and understated the residual by ~8 min.
                    _h0 = _T["fingerprint_hash"]
                    try:
                        _prefetch(resolve_trunk(_n_pdb, _n_lab, _n_cands))
                    except SystemExit:
                        # A BAD NEXT UNIT MUST NOT KILL THE CURRENT ONE HERE. resolve_trunk raises
                        # SystemExit on an unresolvable fingerprint, which is the right behaviour
                        # when that unit is reached for real -- one iteration later, with its own
                        # diagnostics. Swallowing it here only declines to prefetch.
                        pass
                    _tick("prefetch_issue", _t_pf)
                    _T["prefetch_issue"] -= _T["fingerprint_hash"] - _h0
                for _m in run_unit(pdb, lab_p, trunk_p):
                    i, met = _m["pose"], _m      # floats only; the tensors are already freed
                    # THE SCHEDULE LIVES IN phases/lr_schedule.py so it can be asserted before
                    # a sixty-epoch run rather than inferred after one. Driven by `step`, which
                    # resume restores, so a resumed run picks the schedule up where it left off.
                    # _lr_horizon[0] is steps-per-epoch x epochs, derived from the EPOCH BUILDER's
                    # grouping -- see the comment at its assignment for the 205-vs-184 bug.
                    cur_lr = _LRS.lr_at_step(
                        step, lr, a.lr_final, a.warmup_steps,
                        _lr_horizon[0] / max(1.0, float(a.epochs)), a.epochs,
                        a.lr_decay_start_epoch, a.lr_decay_end_epoch, a.lr_decay_shape,
                        _LR_STEPS)
                    for g in opt.param_groups:
                        g["lr"] = cur_lr
                    # POSES, NOT YIELDS. One yield is one pose at --pose-batch 1 and nb poses
                    # above it, and the step boundary below compares this against accum_local,
                    # which is a POSE count. Counting yields would make the effective batch nb
                    # times the requested --accum, drop the steps per epoch by nb, and stretch the
                    # lr horizon by nb -- all silently, since every log line would still say
                    # "poses". Raised in adversarial review.
                    _nb_row = int(_m.get("n_pose_in_group", 1) or 1)
                    n_in_accum += _nb_row
                    # EVERY POSE CONTRIBUTES TO THE WINDOW SUM, which is what the batch columns
                    # average. The per-pose TERMS stay in the row too, for provenance. A batched
                    # row carries the group's MEAN, so it is weighted by the poses behind it.
                    for _k in TERMS:
                        batch_sum[_k] += float(met[_k]) * _nb_row
                    gn, outside, took, bad_grad = float("nan"), -1, 0, 0
                    means = {"batch_" + _k: None for _k in TERMS}
                    means["batch_n"] = 0
                    if n_in_accum >= _step_poses[0]:
                        # REDUCED BEFORE THE STEP IS TAKEN, so the numbers logged are the numbers
                        # the step was taken on even if the step is then refused. _batch_means
                        # resets the accumulator and n_in_accum, so neither is reset again below.
                        # TIMED SEPARATELY, because it is the step's FIRST collective and it was
                        # invisible. _batch_means all_reduces the loss statistics before
                        # _apply_step touches gradients, so an early-arriving rank blocks HERE, not
                        # at the gradient reduction -- and none of that wait appeared in
                        # grad_collective_plus_wait. That is why 0.6 min of 77.9 could not be read
                        # as "synchronisation is cheap": the expensive-looking collective was timed
                        # and the one that absorbs the straggler was not.
                        _t_bm = time.perf_counter()
                        means, _n_tot = _batch_means()
                        _tick("loss_stats_collective_plus_wait", _t_bm)
                        _t_as = time.perf_counter()
                        gn, outside, ok = _apply_step(step)
                        _tick("apply_step_total", _t_as)
                        took = 1
                        if not ok:
                            bad_grad = 1
                            rows.append({"wall_s": round(time.time() - t0, 1), "step": step,
                                         "unit_i": ui, "pdb": pdb,
                                         "unit": os.path.basename(lab_p)[:-4], "pose": i,
                                         "lr": cur_lr, "grad_norm": gn, "outside_head": outside,
                                         "epoch": ep + 1, "step_taken": 0, "nonfinite_grad": 1,
                                         "partial_step": 0, "step_ok": 0,
                                         **{k: met[k] for k in TERMS},
                                                      **means})
                            continue
                        step += 1
                        # THE GRADIENT SPLIT FOR THIS STEP, written before the next one arms.
                        if a.save_every and step % a.save_every == 0 and write_traj:
                            cp = os.path.join(a.out, f"head_step{step}.pt")
                            torch.save(_head_ckpt_tensors(), cp)
                            print(f"  saved {cp}")
                    rows.append({"wall_s": round(time.time() - t0, 1), "step": step, "unit_i": ui,
                                 "pdb": pdb, "unit": os.path.basename(lab_p)[:-4], "pose": i,
                                 "lr": cur_lr, "grad_norm": gn, "outside_head": outside,
                                 "epoch": ep + 1, "step_taken": took,
                                 "nonfinite_grad": bad_grad,
                                 "partial_step": 0, "step_ok": 1 if took else 0,
                                 **{k: met[k] for k in TERMS},
                                      **means})
                    # EVERY RANK FLUSHES ITS OWN FILE; only rank 0 writes trajectory.csv.
                    # The condition used to be `write_traj and ...`, which is is_main, so ranks 1+
                    # never flushed AND never cleared `rows`: they accumulated the whole epoch in
                    # memory and wrote nothing. That is the same defect the crop log was fixed for
                    # in review round 6, and it is why every per-pose figure described a third of
                    # the run.
                    if len(rows) % 20 == 0:
                        _flush(traj_rank_p, traj_cols, list(rows))
                        if write_traj:
                            _flush(traj_p, traj_cols, rows)
                        rows = []
                    # THE CROP LOG FLUSHES ON EVERY RANK, and with the trajectory rather than only
                    # at the epoch boundary: a run that dies mid-epoch -- as this one did, on a
                    # hangup -- would otherwise leave no record of what it had cropped. Outside the
                    # write_traj branch because crop_p is per-rank and every rank owns its file.
                    if crop_p and len(crop_rows) >= 20:
                        _flush(crop_p, crop_cols, crop_rows); crop_rows.clear()
                    if steps_cap and step >= steps_cap:
                        done = True
                        break
                if done:
                    break
            # HOW LONG THE EPOCH TOOK, logged rather than left to be derived. Timing has been
            # estimated wrong four times on this pilot, every time from a median or a short probe
            # treated as a mean; an epoch that reports its own duration cannot be misquoted.
            _ep_min = (time.time() - ep_t0) / 60.0
            _ep_poses = step - ep_start_step
            print(f"  epoch {ep + 1} took {_ep_min:.1f} min for {len(ep_units)} unit(s), "
                  f"{_ep_poses} optimiser step(s)"
                  + (f", {_ep_min * 60 / max(1, len(ep_units) * a.nsample):.2f} s/pose"
                     if ep_units else ""))
            # THE EPOCH-WIDE MEAN CENTRED LOSS, OVER EVERY GROUP. The CENTRED lines in run.log are
            # strided by --centred-log (50), which recorded 52 of 2,626 groups per rank -- about 2%
            # -- while standard PAE got all 5,252 rows. There is no reason to subsample a scalar
            # already being computed and trained on, and the stride was most of the apparent noise
            # in the centred curve, since the term's size tracks structure scale rather than
            # training progress. n/loss are cumulative, so this differences the epoch boundary.
            if _cstat["n"] > _cstat["ep_n0"]:
                _c_dn = _cstat["n"] - _cstat["ep_n0"]
                _c_dl = _cstat["loss"] - _cstat["ep_loss0"]
                print(f"  epoch {ep + 1} centred PAE: mean {_c_dl / _c_dn:.6f} over {_c_dn} "
                      f"group(s) on this rank (every group, not the --centred-log stride)")
            _cstat["ep_n0"], _cstat["ep_loss0"] = _cstat["n"], _cstat["loss"]

            # THE PARTIAL ACCUMULATION IS FLUSHED HERE, BEFORE THE EARLY-STOP CHECK AND BEFORE
            # THE EVALUATION, SO THE HEAD THAT IS SCORED IS THE HEAD THAT IS SAVED AND THE EPOCH
            # LOSS COVERS EVERY POSE. The flush used to sit BELOW the stop check, so `ep_loss`
            # was read with the epoch's last partial step still unaccumulated: the rule averaged
            # 1,428 of 1,500 poses and never saw the remaining 72. That step is a handful of
            # structures and its loss ranged 1.21-2.78 across krah8z's 29 epochs, against ~1.99
            # for the epoch, so the two differed by up to 0.04 and disagreed in SIGN: epoch 29
            # read 1.9935 (up, and the eighth strike that ended the run) where the full epoch was
            # 1.9558, its lowest. The stop rule and the plotted curve were not the same number.
            #
            # Before that it sat after the EPOCH LOOP, which is after the last evaluation: at
            # production settings the run evaluated step 292, then took step 293, then wrote
            # head_final.pt -- so the shipped head was one optimiser step away from the only head
            # whose validation metric we had, and the number reported for the run did not belong to
            # the checkpoint the run produced.
            if n_in_accum:
                _apply_partial({"epoch": ep + 1, "lr": cur_lr, "pdb": pdb, "unit_i": ui,
                                "unit": os.path.basename(lab_p)[:-4], "pose": i})


            # THE RESUME BUNDLE, WRITTEN BEFORE THE EVALUATION. The evaluator is a subprocess that
            # does not touch these weights, so either side would be correct -- but writing first
            # means a crash IN the evaluator still leaves this epoch resumable, and the evaluator
            # has crashed before (OST chain mapping, a card with no free memory).
            # WHERE THIS EPOCH'S WALL CLOCK WENT, per rank, as deltas over the epoch rather than
            # run totals -- the first-touch costs (the per-unit fingerprint hash, the item cache)
            # land entirely in epoch 1 and would otherwise contaminate every later epoch's figure.
            _pf_end()
            # AND THE TRUNK WARMER, so its arrays are not still held while the evaluator
            # subprocesses have to fit beside this rank -- the same reason empty_cache() runs
            # below for the device side.
            _drain_gpu_spans()
            _ep_s = time.time() - ep_t0
            _T["prefetch_wait"] += _pf_stat["wait_s"]
            _TN["prefetch_wait"] += _pf_stat["hit"] + _pf_stat["miss"]
            # sorted(list(_T)), BECAUSE A WARMER CAN ADD A KEY MID-ITERATION. _tr_worker's
            # resolve_trunk ticks fingerprint_hash_warm, and a defaultdict grows on the FIRST tick
            # of a key -- which is enough for "dictionary changed size during iteration" at an
            # epoch boundary. The snapshot is 20-odd strings.
            _parts = [(k, _T[k] - _T0.get(k, 0.0), _TN[k] - _TN0.get(k, 0))
                      for k in sorted(list(_T))]
            # cropped_tokens is a WORKLOAD counter, not a duration: reported as a mean so the
            # per-rank imbalance is readable directly. The pair track is quadratic in tokens, so
            # equal unit counts across ranks still means unequal compute.
            _shown = "  ".join(
                (f"{k} mean {v/c:.0f}" if k == "cropped_tokens" else f"{k} {v/60:.1f}m/{c}")
                for k, v, c in _parts if c)
            _EXCL = ("pose_total", "crop_slice", "fingerprint_hash", "prefetch_issue",
                     "trunk_npz_open", "trunk_npz_read", "trunk_h2d",
                     "trunk_read_plus_crop_tokens", "label_open", "loss_feature_prep",
                     "loss_stats_collective_plus_wait", "apply_step_total",
                     "prefetch_wait", "grad_collective_plus_wait",
                     "rank_gather", "pose_a_total")
            _acc = sum(v for k, v, c in _parts if k in _EXCL and c)
            print(f"  [rank {rank}] epoch {ep + 1} took {_ep_s/60:.1f} min -- {_shown}", flush=True)
            # COST VERSUS LENGTH, measured. Buckets are fixed so the lines are comparable epoch to
            # epoch and arm to arm; a token value with fewer than 8 poses behind it in this epoch
            # is still counted, since the bucket is the unit of report, not the token value.
            _BK = (0, 350, 450, 550, 650, 800, 1000, 1300, 10 ** 9)
            _tb = {}
            for (_k, _nt), _v in _T_TOK.items():
                _p = _T_TOK0.get((_k, _nt), [0.0, 0])
                _ds, _dc = _v[0] - _p[0], _v[1] - _p[1]
                if _dc <= 0:
                    continue
                _b = max(_i for _i in range(len(_BK) - 1) if _nt >= _BK[_i])
                _slot = _tb.setdefault(_b, {"s": 0.0, "n": 0, "tok": 0.0})
                _slot["s"] += _ds
                _slot["n"] += _dc
                _slot["tok"] += _nt * _dc
            if _tb:
                _line = "  ".join(
                    f"[{_BK[_b]}-{'inf' if _BK[_b+1] >= 10**9 else _BK[_b+1]}] "
                    f"{1000*_d['s']/_d['n']:.0f}ms/{_d['n']}@{_d['tok']/_d['n']:.0f}tok"
                    for _b, _d in sorted(_tb.items()))
                print(f"  [rank {rank}] epoch {ep + 1} gpu time by token count "
                      f"(forward+backward, mean per call): {_line}", flush=True)
            # DID THE PREFETCH ACTUALLY FIRE? crop_slice alone cannot answer it: a miss falls back
            # to the inline crop and ticks the same counter, which is exactly how the first
            # version's 100% miss rate looked identical to no prefetch at all.
            # ON _pf_thread, NOT ON a.prefetch_units. _pf_start now declines to start on an
            # uncropped arm, where nothing ever consumed its results -- but the default arm still
            # passes --prefetch-units 2, so keying the print on the flag made every epoch of every
            # uncropped run report "prefetch (4 worker(s)): 0/0 hit (0.0%)", which reads as a
            # regression to 0% rather than as "there is no prefetch on this path".
            if _pf_started[0]:
                _pf_n = _pf_stat["hit"] + _pf_stat["miss"]
                print(f"  [rank {rank}] epoch {ep + 1} prefetch "
                      f"({max(1, a.prefetch_workers)} worker(s)): {_pf_stat['hit']}/{_pf_n} hit "
                      f"({100.0 * _pf_stat['hit'] / max(1, _pf_n):.1f}%), "
                      f"{_pf_stat['wait_s']/60:.1f} min waiting on the worker"
                      # REPORTED, because these two are the multi-worker failure made visible. A
                      # non-zero `dropped` means results were delivered and evicted -- harmless
                      # now (an immediate inline recrop) but it is the condition that used to
                      # cost 120 s each and cascade. `exhausted` means the workers finished while
                      # the main loop was still asking. Both were invisible before and both are
                      # the thing to watch when --prefetch-workers goes above 1.
                      + (f", {_pf_stat['dropped']} evicted-then-wanted, "
                         f"{_pf_stat['exhausted']} asked after the workers finished"
                         if (_pf_stat['dropped'] or _pf_stat['exhausted']) else ""), flush=True)
            def _med(v):
                w = sorted(v)
                return w[len(w) // 2] if w else float("nan")
            # WHETHER THE RANKING COLUMNS HAVE ANYTHING IN THEM, carried out of the gate as a
            # flag rather than re-tested below: the gate reads _xs_stat["groups"], and the block
            # it guards RESETS that counter to 0, so re-testing it after the hoist would have
            # written a row of nan ranking columns on every ranking epoch.
            print(f"  [rank {rank}] epoch {ep + 1} accounted {_acc/60:.1f}m of {_ep_s/60:.1f}m, "
                  f"residual {(_ep_s - _acc)/60:.1f}m "
                  f"(exclusive buckets only; gpu_* overlap pose_total, "
                  f"unit_setup overlaps the per-unit leaves)", flush=True)
            # THE RESIDUAL, SPLIT. unit_setup is a SUPERSET of label_open, fingerprint_hash,
            # trunk_read_plus_crop_tokens, crop_slice and loss_feature_prep, so it is deliberately
            # NOT in _EXCL -- including it would double-count the same minutes, which is the trap
            # the comment beside rank_pass_a describes. What it buys is the part of the residual
            # it EXPLAINS: setup time not already claimed by those leaves is inside-unit work, and
            # whatever is left after that is between-unit work, which is a different fix.
            _us = dict((k, v) for k, v, c in _parts if c)
            if _us.get("unit_setup"):
                # THE THREE trunk_* BUCKETS ARE LEAVES TOO, and leaving them out of this sum after
                # instrumenting load_unit would report the very time they now name as still
                # unaccounted -- the measurement would look like it had changed nothing.
                _leaves = sum(_us.get(k, 0.0) for k in
                              ("label_open", "fingerprint_hash", "trunk_read_plus_crop_tokens",
                               "crop_slice", "cpucrop_label", "cpucrop_slice", "cpucrop_tokens",
                               "cpucrop_trunk", "loss_feature_prep", "prefetch_issue",
                               "prefetch_wait", "trunk_npz_open", "trunk_npz_read", "trunk_h2d"))
                print(f"  [rank {rank}] epoch {ep + 1} unit_setup {_us['unit_setup']/60:.1f}m, "
                      f"of which {_leaves/60:.1f}m is already in named leaves -> "
                      f"{(_us['unit_setup'] - _leaves)/60:.1f}m of the residual is INSIDE units, "
                      f"the rest is between them", flush=True)
            if torch.cuda.is_available():
                _gb = 1 << 30
                # UNDER --mem-log THE CUDA COUNTER IS NOT THE EPOCH'S, see _mem_ep.
                _ep_peak = max(_mem_ep[0], torch.cuda.max_memory_allocated()) if a.mem_log \
                    else torch.cuda.max_memory_allocated()
                print(f"  [rank {rank}] epoch {ep + 1} memory: peak allocated "
                      f"{_ep_peak/_gb:.2f} GB, peak reserved "
                      f"{torch.cuda.max_memory_reserved()/_gb:.2f} GB, "
                      f"blocks_per_ckpt={model.confidence_head.pairformer_stack.blocks_per_ckpt}"
                      + (f", ckpt_threshold={a.ckpt_token_threshold} tok -> "
                         f"{_ckpt_hist[0]} unit(s) UNCHECKPOINTED, {_ckpt_hist[1]} checkpointed"
                         if a.ckpt_token_threshold > 0 else ""),
                      flush=True)
            _ckpt_hist[0] = _ckpt_hist[1] = 0
            # EVERY RANK SAVES ITS OWN, at the boundary rather than at exit: x3k2m4 died after
            # epoch 1 and would have discarded all 4,880 hashes it had just computed.
            _fp_cache_save()
            # AND READ BACK WHAT THE OTHER RANKS JUST WROTE. The three ranks jointly cover all
            # 6,903 units in epoch 1, but the shuffle moves a third of them onto a different rank
            # every epoch -- so without this a rank re-hashes, from epoch 2 onward, every unit it
            # has not personally seen, while the hash it needs is already on disk beside its own.
            # Entries this process computed are never replaced; see _fp_cache_load.
            #
            # NOT SYNCHRONISED, AND IT DOES NOT NEED TO BE. Every rank writes its own file
            # atomically via os.replace, so a sibling either sees the previous version or the new
            # one and never a torn one; a miss here costs one re-hash and the next boundary picks
            # it up. os.replace is also why this is safe to do while the siblings are writing.
            _fp_cache_load(label=f"epoch {ep + 1} boundary")
            # HAND THE ALLOCATOR'S CACHE BACK BEFORE THE VAL HOOKS RUN. The ranks are parked at a
            # barrier for the held-out pass and the DockQ eval, not computing -- but PyTorch holds
            # freed activation blocks as *reserved*, so a parked rank still looks ~20-30 GB wide to
            # the subprocesses that have to fit beside it. Measured at the p100 crop: allocated
            # 2.28 GB against reserved 30.66, so ~28 GB per card is cached-but-free.
            #
            # THIS MATTERS MORE WITHOUT ACTIVATION CHECKPOINTING, where the stored activations push
            # the peak up and therefore the reserved pool with it. Costs a few hundred ms of
            # re-allocation on the next epoch's first poses, at an epoch boundary, once per epoch.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if zero_modules:
                check_training(zero_modules, zero_calls)
            if is_main and write_traj:
                _save_resume(ep + 1, step)
                # THE EPOCH'S HEAD, WRITTEN HERE AND NOT BY THE EVALUATOR.
                #
                # IT USED TO BE WRITTEN ONLY WHEN AN EVAL RAN. The one `torch.save` of
                # head_ep<N>_step<S>.pt sits INSIDE the evaluation function, before it spawns
                # phase_k_eval -- so under NOEVAL=1 the function is never called and NO
                # epoch-boundary head was ever written. The live arm mqird6 has only
                # head_step250/500/750/1000.pt from the periodic --save-every path, and at 230
                # steps per epoch those land at arbitrary points MID-epoch: there is no head
                # checkpoint corresponding to any completed epoch of that run.
                #
                # THE HEAD IS THE ARTIFACT AND THE EVAL IS ONE CONSUMER OF IT. Coupling them meant
                # turning off the consumer silently cost the artifact. Nothing was lost on the
                # current run -- resume_ep<N>.pt is written unconditionally just above and contains
                # the head -- but it has to be extracted, which is exactly the friction this
                # removes.
                #
                # SAME NAME, so every downstream scorer, plot and eval_dirs reader keeps working,
                # and the evaluator's own save becomes a no-op rewrite of an identical file rather
                # than the only copy. ~79 MB per epoch against a 3,072 GiB quota.
                _ep_cp = os.path.join(a.out, f"head_ep{ep + 1}_step{step}.pt")
                try:
                    torch.save(_head_ckpt_tensors(), _ep_cp)
                    print(f"  saved {_ep_cp} "
                          f"({os.path.getsize(_ep_cp)/2**20:.0f} MiB: the epoch's head)",
                          flush=True)
                except OSError as _e:
                    # A CHECKPOINT IS WORTH REPORTING AND NOT WORTH THE RUN, the same bargain
                    # _fp_cache_save makes. The resume bundle above already carries the head.
                    print(f"  WARNING: could not write {_ep_cp} ({_e}); the epoch's head is still "
                          f"inside resume_ep{ep + 1}.pt", flush=True)
        if n_in_accum:
            print(f"  WARNING: {n_in_accum} pose(s) still accumulated after the epoch loop; the "
                  f"evaluated head is NOT the saved head for this run")
            _apply_partial({"epoch": ep + 1, "lr": cur_lr, "pdb": pdb, "unit_i": ui,
                            "unit": os.path.basename(lab_p)[:-4], "pose": i})
        if write_traj:
            _flush(traj_p, traj_cols, rows)
        # EVERY RANK, including rank 0. _flush clears nothing, so the same rows go to both files;
        # the final clear below is what retires them.
        if rows:
            _flush(traj_rank_p, traj_cols, list(rows))
        if crop_p and crop_rows:        # every rank, its own file
            _flush(crop_p, crop_cols, crop_rows)
            crop_rows.clear()
        return rows

    def _flush(path, cols, rows):
        if not rows:
            return
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
            if new:
                wr.writeheader()
            wr.writerows(rows)


    # THE ESTIMATE USES --nsample, not a hardcoded 5. It was 5 because every unit has 5 poses in
    # this pilot, which is a fact about the data and not about the code.
    total_poses = int(len(flat) * a.nsample * a.epochs)
    # PER RANK. Each rank sees total_poses/world poses and steps every accum_local of them, so the
    # step count is total_poses/(world*accum_local) = total_poses/accum_eff either way, and a
    # multi-GPU run does the same number of optimiser steps as a single-GPU one -- in a third of the
    # wall clock, rather than a third of the training.
    # THE CAP IS FOR DEBUGGING ONLY, AND IS OFF FOR REAL TRAINING. total_poses // accum_eff counts
    # full accumulations, but the loop ALSO flushes a partial one at every epoch boundary, so the
    # step counter advances faster than the cap anticipates and the last epoch could be cut short.
    # Review 2026-10-16 reproduced three epochs of ten poses running only 24 of 30. The epoch loop
    # already knows when it is finished; `--limit-units` and the lr probe remain for capped runs.
    # 9mfb4y escaped by one step (cap 481, 480 taken) only because total_poses counts all 491
    # structures while the loop runs the 489 that survive shard truncation -- two errors cancelling.
    # THE HORIZON MUST COME FROM THE EPOCH BUILDER, NOT FROM len(flat) // world. build_epoch
    # takes floor(n_seeds / world) WHOLE seed-groups of each structure, so at ten seeds and world 3
    # one seed per structure sits out and the rank walks 3 groups, not 10/3. len(flat) // world
    # counts that sitting-out seed, and the error lands on the LEARNING RATE: at 368 structures it
    # claimed 205 steps per epoch against an actual 184, which stretches the decay window by 11%.
    # The configured "1e-2 flat to epoch 20, 1e-4 by epoch 50" came out as flat to 22.3 and 1e-4 at
    # 55.7, leaving lr ~7.95e-4 at epoch 50 -- eight times the intended value -- so the schedule
    # the arm is testing was not the schedule it ran. Caught in review of 38a83283.
    _units_by_pdb = {}
    for _p, _lp, _c in flat:
        _units_by_pdb[_p] = _units_by_pdb.get(_p, 0) + 1
    _units_per_rank = _LRS.units_per_rank(_units_by_pdb, world,
                                          False, len(flat),
                                          cover_all=bool(a.epoch_cover_all))
    _spe_ep = _LRS.steps_per_epoch(_units_by_pdb, world, a.nsample, accum_local,
                                   cover_all=bool(a.epoch_cover_all),
                                   cross_seed=False, n_units=len(flat),
                                   preserve_order=(a.epoch_order in ("manifest", "tokens")))
    # THE SPLIT, REPORTED HONESTLY. _full is whole accumulations and the partial exists only when
    # the poses do not divide accum_local -- at 368 structures they do (1,104 x 5 / 30 = 184), so
    # there is no partial step and the old unconditional "+ 1 partial" overstated the horizon.
    _poses_pr = _units_per_rank * a.nsample
    _full = _poses_pr // max(1, accum_local)
    _part = 1 if _poses_pr % max(1, accum_local) else 0
    _expect = _spe_ep * max(1, math.ceil(a.epochs))
    _naive = ((len(flat) // max(1, world)) * a.nsample // accum_local + 1)
    if _naive != _spe_ep:
        print(f"  steps/epoch {_spe_ep} from the epoch builder, NOT {_naive} from "
              f"len(flat)//world: {len(flat)} unit(s) over {len(_units_by_pdb)} structure(s), of "
              f"which this rank walks {_units_per_rank} "
              f"(floor(seeds/{world}) whole group(s) per structure; the remainder sits out and is "
              f"reseeded each epoch). The lr schedule uses the former.")
    steps_cap = 0
    _lr_horizon[0] = _expect
    # WHAT THE HORIZON WAS BUILT FROM, so build_epoch_cross_seed can refuse if it packs a
    # different number of steps than the schedule was calibrated for.
    # --lr-steps IS CHECKED FIRST, because it takes precedence over --lr-final and the decay
    # window (see its help). This line derived the description from lr_final alone, so a run with
    # a staircase printed "flat after warmup (no decay)" while the staircase was in fact applied
    # -- parse_lr_steps' own docstring warns that "the run trains at the wrong lr for twenty
    # epochs and nothing in the log says so", and the startup line was saying exactly nothing.
    if a.lr_steps:
        _sched = "STAIRCASE: " + f"{a.lr:g}" + "".join(
            f" -> {_v:g} from epoch {_e:g}" for _e, _v in _LRS0.parse_lr_steps(a.lr_steps))
    elif a.lr_final <= 0.0:
        _sched = "flat after warmup (no decay)"
    else:
        _sched = f"COSINE {a.lr:g} -> {a.lr_final:g} over steps {a.warmup_steps}..{_expect}"
    print(f"\ntraining: lr {a.lr:g}, warmup {a.warmup_steps}, accum {a.accum}, "
          f"~{_expect} optimiser step(s) for {a.epochs} epoch(s) "
          f"({_full} full + {_part} partial per epoch); no step cap, the epoch loop decides")
    print(f"  lr schedule: {_sched}")
    print(f"trajectory -> {traj_p}")
    _args_rec = dict(vars(a), dead_ops=sorted(zero_modules))
    # REALISED, NOT REQUESTED. `seeds` above is the fallback range; this is the per-structure
    # depth histogram the manifest actually declared ({depth: n_structures}), so args.json and
    # run.log cannot disagree about what the run trained on.
    _args_rec["realised_seed_depths"] = _REALISED_SEED_DEPTHS
    # THE ACCEPTED DRIFT GOES WHERE THE RESULT IS READ. args.json is the file every reader opens to
    # find out what a run was -- plot_arm_bars.py, the arm tables, a human three weeks later -- and
    # a resume that changed the lr, the loss or the sampling is part of what the run WAS. Printed
    # to run.log it is one block in ~25k lines, scrolled past before the first epoch ends; here it
    # sits beside the flags themselves, and because args.json records the CURRENT values, the
    # bundle's values would otherwise be unrecoverable from this file at all.
    if _resume_drift is not None:
        _args_rec["resume_drift"] = _resume_drift
    json.dump(_args_rec, open(os.path.join(a.out, "args.json"), "w"), indent=1, default=str)
    train_loop(steps_cap, a.lr, "train", write_traj=is_main,
               from_epoch=start_epoch, from_step=start_step)
    # THE CROP SUMMARY BELONGS AFTER TRAINING. It was written above the train_loop call, so it read
    # every counter at zero and printed nothing at all -- an arm would have reported no retained
    # fraction and no fallback count, which is exactly the bookkeeping it exists to provide.
    # Review round 6 caught it.
    if _USE_CROP:
        if crop_p and crop_rows:
            _flush(crop_p, crop_cols, crop_rows)
            crop_rows.clear()
        # ACROSS EVERY RANK, not just this one. Each rank crops its own third of the units, so a
        # single rank's counters describe a third of the run. One collective, at the very end.
        _keys = ("n", "tok", "kept", "frames", "undefined")
        _cs = dict(crop_stats)
        if world > 1:
            _t = torch.tensor([float(crop_stats[k]) for k in _keys], dtype=torch.float64)
            dist.all_reduce(_t, op=dist.ReduceOp.SUM)
            _cs = {k: int(v) for k, v in zip(_keys, _t.tolist())}
        if is_main:
            if _cs["n"]:
                print(f"\ncrop: pool {a.crop_pool} over "
                      f"{_cs['n']} unit(s) across {world} rank(s): kept {_cs['kept']}/{_cs['tok']} "
                      f"token(s) ({_cs['kept'] / _cs['tok'] * 100:.1f}%), "
                      f"{_cs['frames']} frame(s) cleared for want of their atoms")
            if _cs["undefined"]:
                print(f"  {_cs['undefined']} unit(s) had NO DEFINABLE CROP -- fewer than two "
                      f"chains with usable coordinates, or no cross-chain contact -- and trained "
                      f"on the whole structure, logged with status=no-crop-definable.")
            if crop_p:
                print(f"crop sizes -> {crop_p} (one file per rank; this is rank {rank}'s)")


    if code_drift["n"]:
        print(f"\nCODE DRIFT ACCEPTED on {code_drift['n']} unit(s) via --allow-code-drift. The "
              f"labels' data provenance matched in every field; only the builder's source hash "
              f"differed. This run is NOT reproducible from a clean checkout of that code.")
    # RANK 0 WRITES THE CHECKPOINT. Every rank holds the same parameters after the all-reduce, so
    # the content would be identical, but two processes writing one path concurrently can interleave
    # and leave a truncated file -- the smoke test showed both ranks reporting the same save.
    cp = os.path.join(a.out, "head_final.pt")
    if is_main:
        torch.save(_head_ckpt_tensors(), cp)
        print(f"\nsaved {cp}")
    # NO HARDCODED TARGET. This printed "the target is mean DockQ 0.5775 and frac-acceptable
    # 0.7283 at 100 seeds" after every run, which are the FULL validation pool's numbers --
    # wrong for any run scored on a subset, and val10's are 0.2626 / 0.5000. The same string
    # was hardcoded in phase_k_eval and is now derived there from the pool actually scored, so
    # the baseline belongs in that output, not in a constant here.
    print("Use workflows/diagnose.py to score this checkpoint on uncropped poses.")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
