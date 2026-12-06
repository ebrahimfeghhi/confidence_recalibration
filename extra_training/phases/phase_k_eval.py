"""PHASE K -- score a confidence head on THE validation metric, the one the project is judged on.

WHAT IS COMPUTED. For each validation interface, select the pose with the highest PER-INTERFACE
pair_iptm over a seed budget, then report

    mean_dockq  -- mean over interfaces of the SELECTED pose's DockQ
    frac_acc    -- fraction of interfaces whose selected pose clears DockQ 0.23 (CAPRI acceptable)

Baseline to beat, measured 2026-10-15 over 92 interfaces at 100 seeds with the SHIPPED head:
mean_dockq 0.5775, frac_acc 0.7283, against an oracle of 0.7171 / 0.8696. The 0.1396 gap is what a
better ranker wins at zero extra compute.

NO VALIDATION LABELS ARE NEEDED. The metric is built from ipTM and DockQ, not from the FT3 loss, so
nothing here reads a label npz. That is why validation label-building is off the critical path.

THREE JOINS, AND EVERY ONE OF THEM CAN BE WRONG SILENTLY:

  1. interface name -> chain pair. results.csv names interfaces by REFERENCE chain (29tj_AG), while
     chain_pair_iptm is indexed by the model's asym ids. chain_roles carries both, so the join is
     ref chain -> model chain -> asym index, model chains being lettered A, B, C... in asym order.
  2. pose -> sample. The cached poses are NOT in sample order -- measured here on 29tj/400000, whose
     pose 0 reproduces the stored ipTM of SAMPLE 4. Selecting a pose and then reading another
     sample's DockQ would silently score the wrong thing, so the join is by COORDINATE IDENTITY
     against the `_sample_<k>.cif` files, via build_cache's own sample_indices.
  3. (interface, seed, sample) -> DockQ, from results.csv.

SO THE SELF-CHECK IS NOT OPTIONAL. With the SHIPPED head and no checkpoint, the recomputed pair_iptm
must reproduce the `iptm` already in results.csv, row by row, to within --iptm-tol. If it does not,
one of the three joins is wrong and no number from this script means anything. --no-self-check
exists only for a checkpoint whose head has moved, where disagreement is the point.
"""
import argparse
import collections
import csv
import functools
import glob
import hashlib
import json
import math
import os
import statistics
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
import pose_axes as _PAX   # the three axes of pose injection, and the legacy-flag desugaring
print = functools.partial(print, flush=True)
ACCEPTABLE = 0.23

# ---- THE FLAG-VS-CHECKPOINT CONSISTENCY GUARD
#
# WHAT IT PREVENTS, PAID FOR ONCE IN GPU TIME. 2026-11-18: the shipped head was scored on val
# through a copy of shell_scripts/score_checkpoint.sh, whose COMMON hardcodes
# --pose-perblock --pose-perblock-copy --frame-direction. The pass printed "using the SHIPPED head
# (no --ckpt)" and then installed three pose-injection pathways on top of it -- --pose-perblock-copy
# copies block 0's pretrained injection into blocks 1-3, which IS a different model -- so what came
# out was shipped-PLUS-injections labelled "shipped". Twelve minutes on three cards, and the only
# thing that caught it was the self-check at the MERGE, after every forward pass had been paid for.
#
# SO IT IS CHECKED FROM argv, BEFORE ANYTHING LOADS. A shipped pass is defined by having no
# checkpoint, and the shipped head is stock Protenix: it carries no pose_perblock_proj, no
# frame_dir_proj, no pose_readout_* and no pose_inblock_*. Every flag that installs one of those
# pathways is therefore inconsistent with an empty --ckpt by construction -- knowable from the
# command line, with nothing to wait for the model or the data for.
#
# THE LIST IS DERIVED FROM THE PARSER, NOT TYPED. Every dest declared under pose_/frame_ counts as
# architecture-installing unless it is named in NOT_ARCHITECTURE below, and "installed" means
# "differs from this parser's own default". A pathway flag added next month is covered the day it
# is added, with no second list to keep in step -- and a second list drifting from the first is
# exactly what produced the bug above.
NOT_ARCHITECTURE = {
    # A SCORING MODE, NOT A PATHWAY: one pose per forward pass, same modules, same weights, and
    # its whole purpose is that the score must not move. Installing nothing, it is legal on a
    # shipped pass.
    "pose_split_check",
}


def ckpt_label(a):
    """What this pass scored, for the metric json: a checkpoint path, "shipped", or an ablation."""
    if a.ckpt:
        return a.ckpt
    inst = getattr(a, "arch_installed", [])
    if inst and getattr(a, "shipped_with_pathways", False):
        return "shipped+pathways(" + " ".join(inst) + ")"
    return "shipped"


def arch_flags_installed(a, ap):
    """The architecture-installing flags this argv turns on, spelled as they were on the command line.

    Ordered and deduplicated so the refusal below names them the way they would be typed back in.
    """
    out = []
    for dest in sorted(vars(a)):
        if not dest.startswith(("pose_", "frame_")) or dest in NOT_ARCHITECTURE:
            continue
        v = getattr(a, dest)
        if v == ap.get_default(dest):
            continue
        flag = "--" + dest.replace("_", "-")
        out.append(flag if v is True else f"{flag} {v}")
    return out


def refuse_shipped_with_pathways(installed, a, where):
    """Hard-stop a SHIPPED pass that would install an architecture change. Returns on a clean pass.

    `where` names the moment -- "startup" on a scoring pass, "merge" when the shards' own record is
    what gives it away -- because the two cost very different amounts and a reader of the refusal
    should know which one they are looking at.
    """
    if a.ckpt or not installed or getattr(a, "shipped_with_pathways", False):
        return
    raise SystemExit(
        f"STOP ({where}): this is a SHIPPED pass -- no --ckpt -- and it installs "
        f"{len(installed)} architecture flag(s):\n"
        f"    {' '.join(installed)}\n"
        f"  The shipped head is stock Protenix and carries none of those tensors, so the metric "
        f"would be shipped-PLUS-those-pathways reported under the name \"shipped\". That "
        f"substitution was measured on 2026-11-18 at twelve minutes of three cards: "
        f"--pose-perblock-copy copies block 0's pretrained injection into blocks 1-3, which is a "
        f"different model, and its ipTM no longer reproduces results.csv.\n"
        f"  To score the SHIPPED head: shell_scripts/score_shipped_head.sh, which installs "
        f"nothing. To score a trained head: pass --ckpt (and let "
        f"run_logging/pathway_flags.py derive its flags from its own args.json).\n"
        f"  To measure a pathway on UNTRAINED weights on purpose, pass --shipped-with-pathways "
        f"--no-self-check; that pass is labelled \"shipped+pathways\" in its json and is NOT the "
        f"shipped baseline.")


def interface_chain_pairs(pool_csv, roles_csv):
    """{pdb: [(iface_id, asym_i, asym_j)]} -- join 1, resolved once up front.

    Model chains are lettered A, B, C... in asym_id order by write_job_cif, so the letter's position
    in the alphabet IS its asym index.
    """
    roles = collections.defaultdict(dict)       # pdb -> ref_chain -> model_chain
    with open(roles_csv) as fh:
        for r in csv.DictReader(fh):
            roles[r["pdb"]][r["ref_chain"]] = r["model_chain"]
    out = collections.defaultdict(list)
    unresolved = []
    with open(pool_csv) as fh:
        for r in csv.DictReader(fh):
            pdb, c1, c2 = r["pdb"], r["chain1"], r["chain2"]
            m1, m2 = roles[pdb].get(c1), roles[pdb].get(c2)
            if m1 is None or m2 is None:
                unresolved.append(f"{pdb}:{c1}/{c2}")
                continue
            out[pdb].append((f"{pdb}_{c1}{c2}", ord(m1) - ord("A"), ord(m2) - ord("A")))
    return out, unresolved


def pool_ref_pairs(pool_csv):
    """{pdb: [(iface_id, ref_chain_1, ref_chain_2)]} -- the pool, in REFERENCE chain letters.

    The interface id is built from the reference letters because that is what results.csv's `iface`
    column holds; the MODEL chains those letters correspond to is a separate question, answered per
    pose by ost_chain_pairs.
    """
    out = collections.defaultdict(list)
    with open(pool_csv) as fh:
        for r in csv.DictReader(fh):
            pdb, c1, c2 = r["pdb"], r["chain1"], r["chain2"]
            out[pdb].append((f"{pdb}_{c1}{c2}", c1, c2))
    return out


def _cpi_index(asym_vec):
    """{original asym id: row in chain_pair_iptm}, replicating Protenix's compaction.

    sample_confidence.py remaps asym ids to 0..N-1 whenever `len(unique) != max+1`, which is
    exactly when a crop has removed a whole chain. Building the mapping from sorted unique ids
    unconditionally gives the identity in the ordinary contiguous case, so this is safe to apply
    always rather than only when a chain is missing -- and applying it always is what keeps the
    cropped and uncropped paths reading the same code.
    """
    import numpy as _np
    v = asym_vec.detach().cpu().numpy() if hasattr(asym_vec, "detach") else _np.asarray(asym_vec)
    return {int(o): i for i, o in enumerate(_np.unique(v.reshape(-1)))}


def parse_sample_ids(spec):
    """'0-4,100-109' -> [0,1,2,3,4,100,...,109].

    THE SAME SPELLING run_logging/deeprank_features.py::parse_samples and the --samples flags of
    afilter_features.py / deeprank_features.py already use, so one range syntax describes a
    candidate set across the project. Not imported from there because that module sits in the
    analysis layer and this one is imported BY it; the alternative to six lines here is a circular
    dependency between the two layers.
    """
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise SystemExit(f"STOP: --sample-ids {spec!r} names no sample.")
    if len(set(out)) != len(out):
        raise SystemExit(f"STOP: --sample-ids {spec!r} names a sample twice.")
    return sorted(out)


def pose_search_roots(fold, trunk_path):
    """The fold roots this unit's pose directory and regenerated pose batches may live under.

    `fold` first, and then the root the TRUNK really lives in when the cache entry is a symlink
    into another tree. 9vca is a VALIDATION structure whose trunks15/ and labels15/ entries were
    symlinked under training/fold so that one --fold root reads the whole 15-candidate set, while
    its poses/, poses_extra/ and poses_extra2/ stayed under validation/fold. Deriving the second
    root from the trunk rather than taking it as a flag is what keeps the two halves of a unit from
    being pointed at different trees: whatever tree answered for the trunk answers for its poses.

    Returns one root when the trunk is a real file under --fold, which is every other unit, so
    nothing about the ordinary case changes.
    """
    out = [fold]
    rp = os.path.realpath(trunk_path)          # <root>/<trunks*>/<pdb>/free_<seed>.npz
    alt = os.path.dirname(os.path.dirname(os.path.dirname(rp)))
    if (os.path.realpath(alt) != os.path.realpath(fold)
            and os.path.isdir(os.path.join(alt, "poses"))):
        out.append(alt)
    return out


def ost_chain_pairs(unit_dir, pdb, k, refs):
    """Join 1 FOR ONE POSE: [(iface_id, asym_i, asym_j)] from OST's own chain mapping.

    WHY THIS IS PER POSE AND NOT A STATIC TABLE. chain_roles.csv assigns each model chain one
    reference chain for the whole structure. That is unanswerable when two reference chains are
    chemically identical: 9eg6 and 7zra -- the only two validation structures with more than one
    antigen chain -- each carry two antigen copies with IDENTICAL sequences, so which model chain is
    "the first antigen" is not determined by sequence. OST decides it per pose, by whichever
    assignment scores best, and writes the decision to ost_json/<k>.json as `chain_mapping`.

    Measured on 2026-10-16: chain_roles is consistently swapped against OST for 9eg6 (samples 0, 1
    and 2 alike) and swapped for only SOME poses of 7zra (sample 0 yes, samples 1 and 2 no). The
    static table therefore cannot be repaired by correcting it -- for 7zra there is no single correct
    answer. Using the static table made the evaluator read one interface's ipTM against the other
    interface's DockQ on 1,014 of 46,000 rows, which is what GATE 1 refused.

    DIRECTION: OST's chain_mapping is REFERENCE -> MODEL. Established on 7r58, whose three chains are
    chemically distinct so its mapping is unambiguous: OST's {'A':'C','B':'A','C':'B'} inverts to
    exactly chain_roles' model->ref {'A':'B','B':'C','C':'A'}.

    Model chains are lettered A, B, C... in asym_id order by write_job_cif, so a letter's position in
    the alphabet IS its asym index.
    """
    # THE RESCUE FILE IS TRIED SECOND, AND IS HELD TO THE SAME CHECKS.
    #
    # WHY IT EXISTS. 4zto's folds of 2026-11-05 ran against the pre-2eb1f2fd scorer, whose `-c`
    # retry built its chain map from gemmi's AUTH names and sent OST "M:M I:I Q:Q" for a reference
    # whose processed chains are D/E/F. OST refused the whole call, so 50 of 4zto's 75 pose jsons
    # are {"status": "FAILURE", ...} records with no mapping in them. The scorer was fixed the same
    # day -- the last five seeds, folded 2026-11-06, resolved normally -- so the mapping is not
    # lost, only unrecorded: re-running the FIXED scorer on the same pose cif and the same reference
    # recovers it. run_logging/rescue_ost_mapping.py does that and writes the result to
    # ost_json/<k>.json.rescue, leaving the failure record on disk untouched as provenance.
    #
    # WHY THIS IS NOT THE chain_roles FALLBACK IN DISGUISE. chain_roles is a STATIC table, one
    # assignment per structure, and it cannot be right for chemically identical chains. A rescue
    # json is OST's own per-pose decision, produced by the same binary and the same flags that wrote
    # every other mapping in this fold -- the authoritative route, just run late. Measured on
    # 4zto's 25 poses that DID resolve: re-running reproduces the stored chain_mapping on 25 of 25
    # and byte-identical `dockq` lists on 25 of 25.
    #
    # The order matters: a real mapping always wins. The rescue file is consulted only when the
    # original carries none, so re-running cannot overwrite a recorded decision.
    tried = []
    for cand in (f"{k}.json", f"{k}.json.rescue"):
        f = os.path.join(unit_dir, "ost_json", cand)
        if not os.path.exists(f):
            tried.append(f"no {cand}")
            continue
        try:
            with open(f) as fh:
                j = json.load(fh)
        except (OSError, ValueError) as _e:
            # A TRUNCATED JSON IS A REFUSAL, NOT A TRACEBACK. This used to raise out of the
            # function, which on the sharded path surfaces as a ValueError buried in shard<i>.log
            # with no pose named, and on the training path kills the run outright.
            tried.append(f"{cand} unreadable ({type(_e).__name__})")
            continue
        if not isinstance(j, dict):
            tried.append(f"{cand} is not a json object")
            continue
        # THE INDEX IS ASSERTED, NOT ASSUMED. ost_json/<k>.json is paired with _sample_<k>.cif by
        # filename only; reading the wrong pose's mapping would reintroduce exactly the defect this
        # function exists to fix, and silently.
        mdl = str(j.get("model", ""))
        if not mdl.endswith(f"_sample_{k}.cif"):
            tried.append(f"{cand} describes {os.path.basename(mdl)}, not sample {k}")
            continue
        cm = j.get("chain_mapping")
        if not isinstance(cm, dict):
            tried.append(f"{cand} has no chain_mapping")
            continue
        break
    else:
        return None, "; ".join(tried)

    # A REFERENCE CHAIN OST DID NOT MAP IS RESOLVED BY ELIMINATION, OR NOT AT ALL.
    #
    # OST omits a chain it could not place -- 7shy's reference chain A is absent from chain_mapping
    # on every pose, which is the same OST behaviour that dropped 7shy_AH from the scores
    # (ost/mol/alg/scoring.py:1121). Falling back to chain_roles there is precisely the table this
    # function exists to distrust, and 7shy is NOT a safe case for it: OST's own chem_mapping puts
    # its model chains A and B in ONE group, so they are interchangeable and a static assignment of
    # them is a guess.
    #
    # It is still determined, though, without consulting that table. 7shy has three reference chains
    # and three model chains, and chain_mapping accounts for two of each, so exactly one of each is
    # left and the assignment is FORCED. That is the only inference allowed here: one unassigned
    # reference chain and one unassigned model chain. Two of either is genuinely ambiguous and is
    # refused, because a wrong chain pair reads one interface's ipTM against another's DockQ, and
    # with --ckpt the shipped-head self-check does not run, so nothing downstream would catch it.
    ref_all = [c for c in (j.get("reference_chains") or []) if c]
    mdl_all = [c for c in (j.get("model_chains") or []) if c]
    need = {c for _i, c1, c2 in refs for c in (c1, c2)}
    if not need <= set(cm):
        free_r = [c for c in ref_all if c not in cm]
        free_m = [c for c in mdl_all if c not in set(cm.values())]
        if len(free_r) == 1 and len(free_m) == 1:
            cm = {**cm, free_r[0]: free_m[0]}
        else:
            return None, (f"reference chain(s) {sorted(need - set(cm))} unmapped by OST and not "
                          f"forced: {len(free_r)} reference and {len(free_m)} model chain(s) free "
                          f"({free_r} / {free_m})")

    pairs = []
    for iface, c1, c2 in refs:
        m1, m2 = cm.get(c1), cm.get(c2)
        if not m1 or not m2 or len(m1) != 1 or len(m2) != 1:
            return None, f"{iface}: no single model chain for {c1}/{c2}"
        pairs.append((iface, ord(m1) - ord("A"), ord(m2) - ord("A")))
    return pairs, ""


_SEED_MANIFEST = {}          # path -> {pdb: (seed, ...)}
_SEED_MANIFEST_META = {}     # path -> {algo, digest, k}


def intended_seeds(a, pdb):
    """The seed ids a "budget N" label CLAIMS for this structure, as a tuple.

    Default is the contiguous window [seed_base, seed_base + budget), which is what an untrimmed
    fold wrote. A TRIMMED fold is the case that broke this guard: the valfull pool's 53 structures
    keep 30 seeds each, chosen out of the 100-wide sweep 400000-400099 by anchored-coverage-v2, so
    the kept ids are SPARSE -- 29tj keeps 400000, 400002, 400004, 400005, 400011, ... up to 400092.
    Against such a fold the contiguous window names seeds that were never meant to exist, and the
    guard below called them missing trunks: 321 of that pool's 1590 units, every one a seed the trim
    deliberately dropped rather than a gap in the data. 50 of the 53 keep a non-contiguous set, so
    the sparse case is the rule and the contiguous one the exception. (The fold holds 83 structures
    in all; the other 30 are a separate wave with its own manifest, so no single file covers it.)

    --seed-manifest makes the kept set authoritative WITHOUT weakening the assertion. The manifest
    must name this structure, must list exactly `budget` seeds for it, must agree with its own
    declared `k`, and every seed must fall inside its own declared seed_range. Each failure is a
    hard stop, because a partial or stale manifest would redefine what the metric covers while its
    label stayed the same -- the very substitution the original guard exists to prevent.

    NOTHING BUDGET-DEPENDENT IS CACHED. The file's shape and its own range are validated once per
    path; every claim that mentions --budget is re-checked on each call, so two budgets in one
    process cannot inherit each other's verdict.
    """
    if not getattr(a, "seed_manifest", ""):
        return tuple(range(a.seed_base, a.seed_base + a.budget))
    path = a.seed_manifest
    if path not in _SEED_MANIFEST:
        try:
            with open(path) as fh:
                man = json.load(fh)
        except (ValueError, OSError) as _e:
            raise SystemExit(f"STOP: --seed-manifest {path} is unreadable ({type(_e).__name__}: "
                             f"{_e}). Without it the intended seed set is undefined.")
        # EVERY SHAPE ERROR GETS ITS OWN STOP. Unguarded .get()/int()/[] on a hand-written file
        # raised AttributeError or IndexError instead, which on the sharded path surfaces as a
        # traceback buried in shard<i>.log rather than a sentence saying what is wrong.
        if not isinstance(man, dict):
            raise SystemExit(f"STOP: --seed-manifest {path} holds a {type(man).__name__} at the "
                             f"top level, not an object with a 'structures' key.")
        _st = man.get("structures")
        if not isinstance(_st, dict):
            raise SystemExit(f"STOP: --seed-manifest {path} has 'structures' as a "
                             f"{type(_st).__name__}, not an object keyed by structure id.")
        # THE DECLARED RANGE OR NO RANGE AT ALL. Inventing [seed_base, seed_base + budget - 1] as a
        # fallback rejected correctly-trimmed manifests for exactly the seeds the trim KEPT, and
        # blamed the manifest for a range it never declared.
        _rng, lo, hi = man.get("seed_range"), None, None
        if _rng is not None:
            try:
                lo, hi = int(_rng[0]), int(_rng[1])
            except (TypeError, ValueError, IndexError, KeyError):
                raise SystemExit(f"STOP: --seed-manifest {path} declares seed_range {_rng!r}, "
                                 f"which is not a [lo, hi] pair of integers.")
            if lo > hi:
                raise SystemExit(f"STOP: --seed-manifest {path} declares seed_range [{lo}, {hi}], "
                                 f"which is empty.")
        got = {}
        for _p, _d in _st.items():
            if not isinstance(_d, dict) or not isinstance(_d.get("seeds"), (list, tuple)):
                raise SystemExit(f"STOP: --seed-manifest {path} entry for {_p} is a "
                                 f"{type(_d).__name__} with no 'seeds' list. The shape is "
                                 f"{{structures: {{<pdb>: {{seeds: [...]}}}}}}.")
            try:
                sds = tuple(int(s) for s in _d["seeds"])
            except (TypeError, ValueError):
                raise SystemExit(f"STOP: --seed-manifest {path} lists a non-integer seed for {_p}: "
                                 f"{list(_d['seeds'])[:4]!r}.")
            if not sds:
                raise SystemExit(f"STOP: --seed-manifest {path} lists no seeds for {_p}.")
            if len(set(sds)) != len(sds):
                raise SystemExit(f"STOP: --seed-manifest {path} lists a duplicate seed for {_p}. "
                                 f"A duplicated seed would be weighted twice in the selection.")
            if lo is not None:
                _bad = [s for s in sds if not lo <= s <= hi]
                if _bad:
                    raise SystemExit(f"STOP: --seed-manifest {path} lists seed(s) {_bad[:4]} for "
                                     f"{_p} outside its own seed_range [{lo}, {hi}].")
            got[_p] = sds
        if not got:
            raise SystemExit(f"STOP: --seed-manifest {path} names no structures, so it defines no "
                             f"seed set.")
        _SEED_MANIFEST[path] = got
        _SEED_MANIFEST_META[path] = {"algo": str(man.get("algo") or ""),
                                     "digest": str(man.get("digest") or ""),
                                     "k": man.get("k"),
                                     "mixed": bool(man.get("mixed")),
                                     "max_depth": max(len(v) for v in got.values()),
                                     "min_depth": min(len(v) for v in got.values()),
                                     "seed_range": [lo, hi] if lo is not None else None}
        print(f"intended seed set: {path} (algo {man.get('algo')}, digest {man.get('digest')}, "
              f"k={man.get('k')}, range {lo}-{hi}) over {len(got)} structure(s) -- the TRIMMED "
              f"set, not the contiguous window")
        if man.get("mixed"):
            _dh = collections.Counter(len(v) for v in got.values())
            print(f"  MIXED DEPTH, declared by the manifest: "
                  + ", ".join(f"{c} structure(s) at {d} seed(s)"
                              for d, c in sorted(_dh.items(), reverse=True))
                  + " -- the budget label is the DEEPEST structure, not a depth every structure "
                    "carries; each one's own depth is enforced below, per structure.")
    got, meta = _SEED_MANIFEST[path], _SEED_MANIFEST_META[path]
    # ---- MIXED-BUDGET MODE. ADDITIVE, OPT-IN ON BOTH SIDES, AND IT WEAKENS NOTHING.
    #
    # WHAT IT IS FOR. The training fold's seed depth is NOT uniform: of the 1,688 interfaces in
    # training/combined/pool.csv, 947 (459 structures) have 15 trunks on disk and 741 (394
    # structures) have exactly one, so the whole training set cannot be scored under a single
    # budget label at all. Scoring it at --budget 15 stopped on 5,516 of 12,795 intended units
    # with "A metric labelled 'budget 15' must cover 15 seeds for every structure" -- correctly,
    # because at budget 15 that label WAS a lie. The stopgap was to score the 947 that happen to
    # be 15-deep and call it the training set.
    #
    # WHAT IT CHANGES. Exactly one claim: that every structure carries the SAME depth. The
    # per-structure intended seed set is still the manifest's, and the coverage contract below
    # still enforces the full cross product (every interface x every seed the manifest keeps for
    # ITS structure x every sample) with no duplicates, no extras and no missing keys. Nothing is
    # dropped, nothing is inferred from the data, and --budget still has to equal the deepest
    # structure's depth, so the label cannot overclaim either.
    #
    # WHY IT IS DOUBLE-LOCKED. The flag alone, or the manifest alone, would both be ways to lose
    # the uniform assertion by accident -- the trainer passes --seed-manifest automatically for
    # any pool directory holding a seed_manifest.json (phase_k_train.py:8404), so a mixed manifest
    # left beside a training pool would otherwise silently redefine what every in-training
    # held-out number covers. A mixed manifest without the flag is a hard stop naming the flag,
    # and the flag without a mixed manifest is a hard stop too.
    _mixed = bool(getattr(a, "mixed_budget", False))
    if meta["mixed"] and not _mixed:
        raise SystemExit(f"STOP: --seed-manifest {path} declares mixed:true -- its structures keep "
                         f"between {meta['min_depth']} and {meta['max_depth']} seeds each -- but "
                         f"--mixed-budget was not passed. A pass that did not ask for mixed depth "
                         f"must not get one: every number it prints would be labelled 'budget "
                         f"{a.budget}' while part of the pool chose among fewer candidates. Pass "
                         f"--mixed-budget to score it as the mixed-budget measurement it is, or "
                         f"point --seed-manifest at a uniform-depth manifest.")
    if _mixed and not meta["mixed"]:
        raise SystemExit(f"STOP: --mixed-budget was passed but --seed-manifest {path} does not "
                         f"declare mixed:true (every structure keeps {meta['max_depth']} seed(s)). "
                         f"The flag would then disable the uniform-depth assertion on a pass that "
                         f"satisfies it -- which is the one thing the flag must never do. Drop "
                         f"--mixed-budget.")
    if _mixed:
        # THE DEPTH CLAIM IS RE-CHECKED PER CALL, like every other budget-dependent claim here,
        # because _SEED_MANIFEST_META is cached per PATH and two budgets can share one process.
        if meta["k"] is not None:
            raise SystemExit(f"STOP: --seed-manifest {path} declares both mixed:true and "
                             f"k={meta['k']!r}. k means 'this many seeds for every structure', "
                             f"which is the claim mixed:true withdraws; one of the two is from a "
                             f"different pass.")
        if meta["max_depth"] != a.budget:
            raise SystemExit(f"STOP: --seed-manifest {path}'s deepest structure keeps "
                             f"{meta['max_depth']} seed(s) but --budget is {a.budget}. Under "
                             f"--mixed-budget the budget labels the DEEPEST structure, so this "
                             f"label would {'over' if a.budget > meta['max_depth'] else 'under'}"
                             f"claim the candidate set. Pass --budget {meta['max_depth']}.")
        if pdb not in got:
            raise SystemExit(f"STOP: --seed-manifest {path} does not name structure {pdb}, so its "
                             f"intended depth is undefined. Under --mixed-budget the manifest is "
                             f"the ONLY statement of per-structure depth, so a structure it omits "
                             f"cannot be scored at all.")
        return got[pdb]
    # AND ITS OWN k MUST AGREE WITH THE LABEL. Checking only len(seeds) == budget let a manifest
    # declaring k=99 pass at --budget 1 while every structure carried one seed: self-inconsistent,
    # and the inconsistency is the signal that the file is not the one this budget means.
    if meta["k"] is not None:
        try:
            _k = int(meta["k"])
        except (TypeError, ValueError):
            _k = None
        if _k is not None and _k != a.budget:
            raise SystemExit(f"STOP: --seed-manifest {path} declares k={_k} seeds per structure "
                             f"but --budget is {a.budget}. One of the two is from a different "
                             f"pass; the label would not describe the file.")
    if pdb not in got:
        raise SystemExit(f"STOP: --seed-manifest {path} does not name structure {pdb}, so the "
                         f"seeds its 'budget {a.budget}' label claims are undefined. A manifest "
                         f"covering only part of the pool would silently shrink the metric.")
    if len(got[pdb]) != a.budget:
        raise SystemExit(f"STOP: --seed-manifest {path} keeps {len(got[pdb])} seed(s) for {pdb} "
                         f"but --budget is {a.budget}. The label would claim a depth the manifest "
                         f"does not carry.")
    return got[pdb]


def merge_rows(a):
    """The aggregate half of the evaluator, over the UNION of several shards' rows. No GPU, no model.

    A shard cannot judge coverage -- it holds a slice by construction -- so the self-check, the
    coverage contract and the metric all wait until the shards' rows are back together. Reading them
    here rather than recomputing anything means the merged result is exactly what an unsharded run
    would have produced, which is asserted by phase_k_eval_sharded.py comparing the two.
    """
    paths = [x.strip() for x in a.rows_in.split(",") if x.strip()]
    missing = [x for x in paths if not os.path.exists(x)]
    if missing:
        raise SystemExit(f"STOP: {len(missing)} shard row file(s) absent: {missing}. A shard that "
                         f"died would otherwise silently shrink the metric's coverage.")
    rows, selfchk, metas = [], [], []
    for x in paths:
        mp = x + ".meta.json"
        if not os.path.exists(mp):
            raise SystemExit(f"STOP: {x} has no {os.path.basename(mp)}, so its shard cannot be "
                             f"confirmed to have finished rather than been truncated.")
        metas.append(json.load(open(mp)))
        with open(x) as fh:
            for r in csv.DictReader(fh):
                v = float(r["iptm"])
                dq = float(r["dockq"]) if r["dockq"] != "" else None
                vm = (float(r["iptm_mean"])
                      if r.get("iptm_mean") not in (None, "") else None)
                rows.append((r["iface"], int(r["seed"]), int(r["sample"]), v, dq, vm))
                if r["stored_iptm"] != "":
                    sv = float(r["stored_iptm"])
                    selfchk.append((abs(v - sv), r["iface"], int(r["seed"]), int(r["sample"]),
                                    v, sv))
    # EVERY SHARD OF THE SAME RUN, AND ALL OF THEM. A merge over 2 of 3 shards, or over shards from
    # two different budgets or checkpoints, would produce a number whose label is a lie.
    ns = {m["nshards"] for m in metas}
    if len(ns) != 1:
        raise SystemExit(f"STOP: the shards disagree on --nshards: {sorted(ns)}")
    n = ns.pop()
    have = sorted(m["shard"] for m in metas)
    if have != list(range(n)):
        raise SystemExit(f"STOP: shards {have} of {n} present; the metric would cover a subset.")
    bad = [(m["shard"], m["n_unmapped"]) for m in metas if m.get("n_unmapped")]
    if bad and not a.drop_incomplete_ifaces:
        raise SystemExit(f"STOP: shard(s) {bad} wrote rows but left pose(s) unmapped, so the merge "
                         f"would cover fewer poses than its budget claims. Resolve the chain "
                         f"mapping, exclude those structures from the pool, or pass "
                         f"--drop-incomplete-ifaces to report over the interfaces that ARE "
                         f"complete and have the dropped ones named in the metric.")
    for field in ("budget", "ckpt"):
        vals = {m[field] for m in metas}
        if len(vals) != 1:
            raise SystemExit(f"STOP: the shards disagree on {field}: {sorted(vals)}")
    if metas[0]["budget"] != a.budget:
        raise SystemExit(f"STOP: the shards were run at budget {metas[0]['budget']} but this merge "
                         f"says --budget {a.budget}; the label would not match the data.")
    a.ckpt = metas[0]["ckpt"]
    # AND THE SHIPPED CHECK AGAIN, NOW THAT WE KNOW WHAT THE SHARDS ACTUALLY WERE. This is the
    # only place that knows: the merge is handed --extra but no --ckpt, so until the line above it
    # cannot tell a shipped pass from a trained one. The flags come from the shards' OWN meta
    # where they recorded them, and fall back to this invocation's argv for rows written before
    # that field existed -- which is what the 2026-11-18 shipped-plus-injections rows are.
    #
    # IT IS NOT A DUPLICATE OF THE STARTUP CHECK. The startup check protects a pass about to be
    # run; this one protects a MERGE of rows that may have been scored hours ago, possibly by a
    # version of the launcher that had no startup check at all, and it is the guard that caught
    # the mistake in the first place.
    _shard_inst = sorted({f for m in metas for f in (m.get("pathway_flags") or [])})
    refuse_shipped_with_pathways(_shard_inst or getattr(a, "arch_installed", []), a, "merge")
    a.arch_installed = _shard_inst or getattr(a, "arch_installed", [])
    n_ost = sum(m["n_ost"] for m in metas)
    n_differ = sum(m["n_differ"] for m in metas)
    differ = collections.Counter()
    for m in metas:
        differ.update(m.get("differ_pdbs") or {})
    print(f"merged {len(paths)} shard(s): {sum(m['units'] for m in metas)} unit(s), "
          f"{len(rows)} row(s)")
    print(f"join 1: OST's per-pose chain mapping used on {n_ost} pose(s), unresolvable on 0")
    if n_differ:
        print(f"  it DISAGREED with chain_roles on {n_differ} pose(s), across {len(differ)} "
              f"structure(s): " + ", ".join(f"{k}:{v}" for k, v in differ.most_common(8)))
    want_ifaces = {i for v in pool_ref_pairs(a.pool).values() for i, _c1, _c2 in v}
    if a.drop_incomplete_ifaces:
        # COUNTED AGAINST THE INTENDED DEPTH, not against the modal one. The intended key set is
        # interfaces x seeds(budget from --seed-base) x range(--nsample), so budget*nsample is
        # what a complete interface has; inferring the expected depth from the data would let a
        # uniformly short run look complete.
        # PER STRUCTURE UNDER --mixed-budget, because there the intended depth is per structure
        # and `a.budget * a.nsample` is only the DEEPEST one's. Left uniform, this would have
        # declared every 1-seed interface of the training pool incomplete and dropped 741 of
        # 1,688 of them by name -- the complete ones -- while reporting over the 947 that happen
        # to be 15-deep, which is the stopgap this flag pair exists to replace.
        _exp_of = (lambda i: len(intended_seeds(a, i.rsplit("_", 1)[0])) * a.nsample)
        _cnt = collections.Counter(r[0] for r in rows)
        _drop = sorted(i for i in want_ifaces if _cnt.get(i, 0) != _exp_of(i))
        if _drop:
            _ds = set(_drop)
            rows = [r for r in rows if r[0] not in _ds]
            selfchk = [t for t in selfchk if t[1] not in _ds]
            want_ifaces = want_ifaces - _ds
            a.dropped_ifaces = _drop
            print(f"  DROPPED {len(_drop)} INCOMPLETE interface(s) (--drop-incomplete-ifaces), "
                  f"each short of its own structure's depth x {a.nsample} sample(s): "
                  + ", ".join(f"{i}:{_cnt.get(i, 0)} of {_exp_of(i)}" for i in _drop[:8])
                  + (" ..." if len(_drop) > 8 else ""))
            print(f"  the metric below covers {len(want_ifaces)} interface(s), NOT the pool's "
                  f"{len(want_ifaces) + len(_drop)}. A baseline for it must be computed over the "
                  f"same {len(want_ifaces)}.")
    aggregate(a, rows, selfchk, want_ifaces)


def aggregate(a, rows, selfchk, want_ifaces):
    """The self-check, the coverage contract and the metric. Shared by the sharded and plain paths.

    ROW FORMAT IS (iface, seed, sample, iptm, dockq, iptm_mean-or-None), SIX FIELDS, ON BOTH
    PATHS. It was briefly five on the merge path and six on the single-process one, with aggregate
    unpacking five -- so the plain path raised ValueError and the merge path raised NameError on a
    mean_v that was local to merge_rows. Both were introduced by the --pool-mean change and caught
    in review. One format, normalised here at the top, is the only thing that keeps the two paths
    from drifting again: a helper that reads rows[i][5] would hide the mismatch instead.
    """
    rows = [(r[0], r[1], r[2], r[3], r[4], (r[5] if len(r) > 5 else None)) for r in rows]
    # ---- THE SELF-CHECK
    #
    # IT CANNOT APPLY UNDER A CROP, and this is not a loophole -- it is the premise failing. The
    # check compares the recomputed shipped ipTM against results.csv's stored value, and
    # results.csv was produced by the ordinary FULL-STRUCTURE pipeline. Scoring the shipped head
    # on cropped inputs deliberately computes a different quantity: measured on the 738 training
    # interfaces at 50.9% of tokens kept, 35,843 of 36,900 rows move by more than 0.002 and the
    # largest moves by 0.80. A check that fires on the experiment working is not protecting
    # anything.
    #
    # SO IT IS REPORTED RATHER THAN ENFORCED, and ONLY under --crop-margin. Uncropped it stays a
    # hard stop, which is the case it was written for. It is NOT given its own flag: a flag to
    # silence it would eventually be passed on an uncropped run, which is exactly the failure it
    # exists to catch. The condition is the crop itself.
    #
    # WHAT STILL GUARDS THE JOINS under a crop: the coverage check below, which enforces every
    # intended (iface, seed, sample) key with no duplicates and no non-finite values, and the
    # pose->sample join, which is done by coordinate identity against the UNCROPPED coordinates
    # and so is unaffected by cropping. What is genuinely weaker is join 1's independent
    # confirmation, and that is stated here rather than left for a reader to notice.
    # EITHER CROP MODE, NOT JUST --crop-margin. Raised in review of 33f24f87. The shipped pass
    # under --crop-tokens scores the shipped head on CROPPED inputs while results.csv holds the
    # UNCROPPED value, so every row is expected to differ -- exactly as under --crop-margin. With
    # the condition keyed to crop_margin alone the shipped baseline pass would have hit the hard
    # STOP below and the experiment would have had no baseline at all.
    # THE FLAGS THIS DOWNGRADE WAS WRITTEN FOR ARE GONE. --crop-margin, --crop-tokens and
    # --crop-predicted-margin were all deleted 2026-11-13, so _crop_mode is pinned to "" and the
    # self-check is always hard-enforced, which is what it was written for.
    #
    # CAUTION, NOT A CLAIM THAT NOTHING CROPS HERE: --crop-pool (the pair-anchor rule) IS applied
    # by this file, so a shipped-head pass (no --ckpt) given a --crop-pool would recompute ipTM on
    # CROPPED inputs against UNCROPPED results.csv and hit the hard STOP below -- the very case
    # the downgrade existed for. Nothing in the project does that today; it is called out rather
    # than silently re-wired, because keying the downgrade on a.crop_pool changes what a pass
    # enforces and that is not a comment's decision to make.
    _crop_mode = ""
    _crop_selfcheck_informational = bool(_crop_mode)
    if not a.ckpt and not a.no_self_check:
        if not selfchk:
            raise SystemExit("STOP: no recomputed ipTM could be compared against results.csv, so "
                             "the three joins are unverified and no metric below means anything.")
        mx = max(d for d, *_ in selfchk)
        bad = [t for t in selfchk if t[0] > a.iptm_tol]
        over = len(bad)
        print(f"\nSELF-CHECK vs results.csv: {len(selfchk)} row(s), max |diff| {mx:.6f}, "
              f"{over} over --iptm-tol {a.iptm_tol}")
        if over:
            # WHICH ROWS, GROUPED THE WAY THE THREE JOINS WOULD FAIL. An interface wrong in join 1
            # is wrong at EVERY seed, so it shows as a near-complete count; a join-2 problem hits
            # particular seeds of particular structures; a join-3 problem is scattered.
            per_if = collections.Counter(t[1] for t in bad)
            tot_if = collections.Counter(t[1] for t in selfchk)
            print(f"  offending interfaces: {len(per_if)} of {len(tot_if)} compared")
            for ifc, c in per_if.most_common(15):
                print(f"    {ifc}: {c} of {tot_if[ifc]} row(s), "
                      f"worst {max(t[0] for t in bad if t[1] == ifc):.6f}")
            worst = sorted(bad, key=lambda t: -t[0])[:5]
            print("  worst rows (iface, seed, sample: recomputed vs stored):")
            for d, ifc, sd2, k2, v2, sv in worst:
                print(f"    {ifc} {sd2} s{k2}: {v2:.4f} vs {sv:.4f}  (|diff| {d:.4f})")
            # WRITTEN HERE, BEFORE THE REFUSAL BELOW. The flag was declared and this message
            # named the file, but nothing ever wrote it -- so the one artefact that makes a
            # self-check failure diagnosable did not exist, and the message said it did. EVERY
            # compared row is written, not only the offending ones, because the rows that AGREE
            # are what localise the failure: 250 agreeing rows beside 20 that do not is join-
            # shaped, and that is invisible from the offenders alone.
            if a.selfcheck_out:
                os.makedirs(os.path.dirname(os.path.abspath(a.selfcheck_out)), exist_ok=True)
                with open(a.selfcheck_out, "w", newline="") as _fh:
                    _w = csv.writer(_fh)
                    _w.writerow(["iface", "seed", "sample", "recomputed", "stored",
                                 "abs_diff", "over_tol"])
                    for _d, _ifc, _sd, _k, _v, _sv in sorted(selfchk, key=lambda t: -t[0]):
                        _w.writerow([_ifc, _sd, _k, f"{_v:.6f}", f"{_sv:.6f}", f"{_d:.6f}",
                                     int(_d > a.iptm_tol)])
                print(f"  every compared row ({len(selfchk)}) -> {a.selfcheck_out}")
            else:
                print("  pass --selfcheck-out to get every compared row as a csv")
            if _crop_selfcheck_informational:
                print(f"  NOT A FAILURE UNDER {_crop_mode}: results.csv holds "
                      f"the UNCROPPED shipped ipTM, and this pass scores the shipped head on "
                      f"CROPPED inputs on purpose, so these rows are EXPECTED to differ. The "
                      f"difference is the measurement. Join 1 therefore has no independent "
                      f"confirmation in this pass; coverage below still enforces every intended "
                      f"key, and the pose->sample join runs on uncropped coordinates.")
            else:
                # THE LIKELY CAUSE FIRST, THE JOINS SECOND. Read 2026-11-18 at 21,045 of
                # 21,150 rows over tolerance: the three joins were all fine and the pass had
                # installed --pose-perblock --pose-perblock-copy --frame-direction on top of the
                # shipped weights, so the head being scored was not the shipped head at all. A
                # message that lists only the joins sends the reader to debug three correct
                # things. Near-TOTAL disagreement is the signature of a changed model; a broken
                # join hits one interface, one seed set or a scatter of rows.
                _inst = getattr(a, "arch_installed", [])
                _why = ("\n  THE LIKELY CAUSE, named first because it has happened: this pass "
                        "installed " + str(len(_inst)) + " architecture flag(s) -- "
                        + " ".join(_inst) + " -- so the head scored was shipped-PLUS-those-"
                        "pathways and is EXPECTED not to reproduce results.csv. Score the "
                        "shipped head with no pathway flags (shell_scripts/"
                        "score_shipped_head.sh), or declare the ablation with "
                        "--shipped-with-pathways --no-self-check."
                        if _inst else
                        "\n  No pathway flag was installed, so the model really is the shipped "
                        "one and the joins are the remaining suspects. "
                        + ("Nearly EVERY row disagrees, which is a changed model or a changed "
                           "input rather than a join: check for a crop, a different pool or a "
                           "rebuilt fold before the joins. "
                           if over > 0.9 * len(selfchk) else
                           "A minority of rows disagree, which is join-shaped: see the "
                           "per-interface counts above."))
                raise SystemExit(
                    f"STOP: the shipped head does not reproduce {over} of {len(selfchk)} stored "
                    f"ipTM value(s)." + _why +
                    f"\n  Otherwise one of the three joins -- interface->chain pair, "
                    f"pose->sample, or (iface,seed,sample)->DockQ -- is wrong and no number from "
                    f"this pass means anything.")
        elif _crop_selfcheck_informational:
            # EVERY ROW WITHIN TOLERANCE UNDER A CROP IS ITS OWN ALARM: it means the crop changed
            # nothing the head reads, so the "cropped" number is the uncropped one.
            raise SystemExit(
                f"STOP: {_crop_mode} was applied and yet every recomputed "
                f"shipped ipTM still matches results.csv within {a.iptm_tol}. The crop cannot "
                f"have reached the head, so this metric is an uncropped number mislabelled.")
        else:
            print("  the joins reproduce the fold's own ipTM, so the metric below is measuring "
                  "the head")

    # ---- COVERAGE, ENFORCED KEY BY KEY BEFORE ANY NUMBER IS COMPUTED
    # `if dq is not None` silently dropped every pose without a DockQ, and the only coverage check
    # was that an interface had at least ONE scored pose -- so one of 500 passed. All four of the
    # reviewer's conditions are now required: every intended key, unique rows, finite scores.
    seen = collections.Counter((iface, sd_, k) for iface, sd_, k, _v, _dq, _vm in rows)
    dup = [kk for kk, c in seen.items() if c > 1]
    if dup:
        raise SystemExit(f"STOP: {len(dup)} duplicate (iface, seed, sample) row(s), e.g. {dup[:4]}. "
                         f"A duplicated pose would be weighted twice in the selection.")
    nonfinite = [(iface, sd_, k) for iface, sd_, k, v, dq, _vm in rows
                 if not np.isfinite(v) or (dq is not None and not np.isfinite(dq))]
    if nonfinite:
        raise SystemExit(f"STOP: {len(nonfinite)} row(s) carry a non-finite ipTM or DockQ, e.g. "
                         f"{nonfinite[:4]}. argmax over a nan is undefined.")
    nodq = sorted((f"{i}/{s_}/{k}") for i, s_, k, _v, dq, _vm in rows if dq is None)
    if nodq and not a.allow_partial:
        raise SystemExit(f"STOP: {len(nodq)} scored pose(s) have no DockQ in {a.results}, e.g. "
                         f"{nodq[:5]}. Dropping them silently changes what the mean is over; "
                         f"recover them with phase_j_fill_scores.py or pass --allow-partial.")
    byif = collections.defaultdict(list)
    for iface, sd_, k, v, dq, _vm in rows:
        if dq is not None:
            byif[iface].append((v, dq, sd_, k))
    missing_if = sorted(want_ifaces - set(byif))
    if missing_if:
        raise SystemExit(f"STOP: {len(missing_if)} pool interface(s) have no scored pose: "
                         f"{missing_if[:6]}. The metric would cover a subset.")
    # AND EVERY INTERFACE MUST CARRY THE WHOLE BUDGET. An interface with one scored pose out of 500
    # satisfied the check above; depth is what the word "budget" in the output is asserting.
    # THE EXACT INTENDED KEY SET, NOT MERELY EQUAL DEPTH. Requiring every interface to carry the
    # same number of poses passes when a seed is missing from EVERY interface: the depths stay equal
    # and the label still claims the full sweep. The intended set is the cross product the budget
    # asserts -- every pool interface x every seed in the budget x every sample.
    have = {(iface, int(sd_), int(k)) for iface, sd_, k, _v, dq, _vm in rows if dq is not None}
    # THE INTENDED SET IS PER STRUCTURE, because a trimmed fold keeps a different 30 seeds for
    # each one. interface_chain_pairs builds the id as f"{pdb}_{c1}{c2}", so one rsplit recovers
    # the structure; a wrong derivation cannot pass silently, because intended_seeds hard-stops on
    # a pdb the manifest does not name.
    # AND THE SAMPLE IDS ARE IDS, NOT A COUNT. `range(a.nsample)` was the whole contract while a
    # unit's candidates were the fold's own 5, which are always 0..4. A 15-candidate unit carries
    # 0-4 plus 100..109, so no --nsample reproduces its key set: all ten regenerated candidates
    # fell outside `want` and the pass stopped with "lie OUTSIDE the intended set" -- the same
    # 5-candidate assumption as the pose join, one check further down. --sample-ids states them.
    want = {(iface, sd_, k) for iface in want_ifaces
            for sd_ in intended_seeds(a, iface.rsplit("_", 1)[0])
            for k in a.sample_id_list}
    extra = sorted(have - want)
    absent = sorted(want - have)
    if extra:
        raise SystemExit(f"STOP: {len(extra)} scored row(s) lie OUTSIDE the intended set, e.g. "
                         f"{extra[:4]}. The metric would average over poses the budget does not "
                         f"claim.")
    if absent and not a.allow_partial:
        _per = collections.Counter(i for i, _s, _k in absent)
        raise SystemExit(
            f"STOP: {len(absent)} of {len(want)} intended (interface, seed, sample) key(s) have no "
            f"scored pose, across {len(_per)} interface(s), e.g. {absent[:5]}.\n  A metric labelled "
            f"'budget {a.budget}' must cover every one of them. Equal depth is not the same "
            f"assertion: a seed missing from every interface leaves the depths equal. Pass "
            f"--allow-partial to report a number that does not mean what its label says.")
    n_pose = collections.Counter()
    for iface, sd_, _k, _v, dq, _vm in rows:
        if dq is not None:
            n_pose[iface] += 1
    want_depth = max(n_pose.values()) if n_pose else 0
    # "EACH" IS A CLAIM TOO, and under --mixed-budget it is false: want_depth is the MAXIMUM, so
    # this line read "1688 interface(s), 75 scored pose(s) each" over a pool where 741 of them
    # carry 5. The depth spread is printed instead, which is also the thing a reader of a mixed
    # pass most needs to see before the metric.
    if getattr(a, "mixed_budget", False):
        _cand_hist = collections.Counter(n_pose.values())
        print(f"coverage: {len(byif)} interface(s), MIXED candidate depth ("
              + ", ".join(f"{c} iface(s) x {d} pose(s)"
                          for d, c in sorted(_cand_hist.items(), reverse=True))
              + f"), {len(rows)} row(s) total, {len(have)} of {len(want)} intended key(s), "
                f"0 duplicates, 0 non-finite")
    else:
        print(f"coverage: {len(byif)} interface(s), {want_depth} scored pose(s) each, "
              f"{len(rows)} row(s) total, {len(have)} of {len(want)} intended key(s), 0 "
              f"duplicates, 0 non-finite")
    # THE TIE-BREAK IS EXPLICIT, so the selection cannot depend on row order. `max` returns the
    # FIRST maximal element, and row order differs between a sharded run (shards concatenated,
    # seeds interleaved) and a single-process one (seeds ascending), so two poses with equal ipTM
    # selected different DockQ depending on how the work was split. Ties now go to the lowest seed,
    # then the lowest sample -- the same answer either way.
    def _pick(v):
        return max(v, key=lambda t: (t[0], -t[2], -t[3]))

    # THE SECOND SELECTION, on the SAME poses. Built from the mean-pooled column when the pass
    # wrote one, so the two readouts differ only in which score chose the pose.
    # THE MEAN COLUMN GETS THE SAME CONTRACT AS THE MAX ONE.
    #
    # The first version simply skipped poses whose iptm_mean was missing or non-finite, so a pass
    # that scored every pose on the max and only some on the mean would report a mean-selected
    # metric over a SMALLER candidate set -- with the coverage check passing, because that check
    # reads the max column. A selector handed fewer candidates is not comparable to one handed
    # all of them, and the label would still say "budget N". Raised in review.
    byif_m = collections.defaultdict(list)
    _m_missing, _m_nonfinite = [], []
    for iface, sd_, k, _v, dq, vm in rows:
        if dq is None:
            continue
        if vm is None:
            _m_missing.append((iface, sd_, k))
            continue
        if not math.isfinite(vm):
            _m_nonfinite.append((iface, sd_, k))
            continue
        byif_m[iface].append((vm, dq, sd_, k))
    if (_m_missing or _m_nonfinite) and byif_m:
        # Partial means the column exists but does not cover the pass. Absent entirely is the
        # legacy format and is handled by the --select-by refusal below.
        msg = (f"{len(_m_missing)} pose(s) have no iptm_mean and {len(_m_nonfinite)} have a "
               f"non-finite one, out of {sum(len(v) for v in byif.values())} scored pose(s). "
               f"e.g. missing {_m_missing[:3]}, non-finite {_m_nonfinite[:3]}")
        # UNCONDITIONAL WHEN THE MEAN IS THE SELECTOR, and deliberately NOT waivable by
        # --allow-partial. That flag exists for the intended-key contract on the MAX column; using
        # it here would let the one thing this guard exists to prevent through on the same switch.
        # A mean-selected metric over fewer candidates than the max selector saw is not a weaker
        # version of the number, it is a different number wearing the same label.
        if a.select_by == "mean":
            raise SystemExit(
                f"STOP: {msg}\n  --select-by mean would then choose from a SMALLER candidate set "
                f"than the max selector saw, while the coverage check passes because it reads the "
                f"max column. Fix the pass (every scored pose needs a finite iptm_mean) or select "
                f"by the max; --allow-partial does NOT waive this.")
        print(f"  WARNING: {msg}; any mean-selected number below is over that reduced set.")
    if a.select_by == "mean" and not byif_m:
        raise SystemExit(
            "STOP: --select-by mean needs an iptm_mean column, which only --pool-mean writes. "
            "Selecting by a column that is not there would silently fall back to the max and "
            "report it under the wrong label.")
    if a.select_by == "mean":
        byif, byif_m = byif_m, byif
    sel = [_pick(v)[1] for v in byif.values()]
    orc = [max(dq for _v, dq, _s, _k in v) for v in byif.values()]
    n = len(sel)
    out = {"n_interfaces": n, "budget": a.budget,
           **({"dropped_ifaces": a.dropped_ifaces,
               "n_dropped_ifaces": len(a.dropped_ifaces)}
              if getattr(a, "dropped_ifaces", None) else {}),
           "mean_dockq": round(statistics.mean(sel), 4),
           "frac_acc": round(sum(1 for d in sel if d >= ACCEPTABLE) / n, 4),
           "oracle_mean_dockq": round(statistics.mean(orc), 4),
           "oracle_frac_acc": round(sum(1 for d in orc if d >= ACCEPTABLE) / n, 4),
           # LABELLED SO AN ABLATION CANNOT BE READ AS THE BASELINE. "shipped" means stock
           # Protenix weights through the stock pathway and nothing else; a deliberate
           # --shipped-with-pathways pass says so here, with its flags, because this json is the
           # unit that reaches the tables and the plots.
           "ckpt": ckpt_label(a)}
    out["select_by"] = a.select_by
    out["headroom"] = round(out["oracle_mean_dockq"] - out["mean_dockq"], 4)
    # WHICH SEEDS THIS NUMBER COVERS, RECORDED WITH THE NUMBER. budget + seed_base no longer imply
    # the intended set: a trimmed fold's kept ids come from a manifest, and two different manifests
    # with the same per-structure count would yield two different metrics whose json is otherwise
    # byte-shape identical. Review found the only trace was a print the trainer discards on success.
    out["seed_base"] = a.seed_base
    _sm = getattr(a, "seed_manifest", "")
    out["seed_manifest"] = os.path.abspath(_sm) if _sm else ""
    out["seed_manifest_digest"] = _SEED_MANIFEST_META.get(_sm, {}).get("digest", "")
    # BOTH POOLINGS REPORTED, so a mean-trained arm and the shipped max baseline can be read off
    # one pass and nobody has to trust that the two runs were otherwise identical.
    if byif_m:
        _alt = [_pick(v)[1] for v in byif_m.values()]
        _an = "max" if a.select_by == "mean" else "mean"
        out[f"mean_dockq_select_{_an}"] = round(statistics.mean(_alt), 4)
        out[f"frac_acc_select_{_an}"] = round(
            sum(1 for d in _alt if d >= ACCEPTABLE) / len(_alt), 4)
    # THE HEADLINE SAYS WHICH KIND OF NUMBER IT IS. A mixed pass printing the same "budget 15"
    # headline as the 947-interface uniform slice is how the two get pasted into one table.
    print(f"\nMETRIC ({out['ckpt']}, {n} interfaces, "
          + (f"MIXED budget, deepest {a.budget} seeds -- POOLED OVER MIXED DEPTHS, see the strata "
             f"below" if getattr(a, "mixed_budget", False) else f"budget {a.budget} seeds")
          + f", selected by {a.select_by.upper()}-pooled ipTM)")
    print(f"  mean_dockq {out['mean_dockq']:.4f}   frac_acc {out['frac_acc']:.4f}")
    for _k in ("mean_dockq_select_mean", "mean_dockq_select_max"):
        if _k in out:
            _f = _k.replace("mean_dockq", "frac_acc")
            print(f"  the OTHER pooling ({_k.rsplit('_', 1)[-1]}): mean_dockq "
                  f"{out[_k]:.4f}   frac_acc {out[_f]:.4f}")
    print(f"  oracle     {out['oracle_mean_dockq']:.4f}   {out['oracle_frac_acc']:.4f}   "
          f"headroom {out['headroom']:.4f}")
    # THE BASELINE IS THE SHIPPED HEAD OVER *THIS* POOL, DERIVED, NEVER HARDCODED.
    #
    # It used to be a fixed string -- 0.5775 / 0.7283, the FULL validation pool's numbers --
    # printed whatever --pool was actually scored. Every val10 log therefore invited the reader to
    # compare an 18-interface result against a 1,011-interface baseline: epoch 133 of the lr 1e-2
    # anchor read 0.2251, which looks like a collapse against 0.5775 and is in fact flat against
    # val10's own 0.2626. A baseline that does not move with --pool is worse than none.
    #
    # results.csv's `iptm` IS the shipped head's selection statistic, so the baseline is this same
    # selection run over the stored column instead of the recomputed one -- same _pick, same
    # tie-break, same interfaces, same budget, no second forward pass. It is the stored value at
    # 4dp rather than a fresh computation, which moved the full pool's mean by 0.0004 (0.5779
    # stored against 0.5775 recomputed), so it is labelled as the stored one.
    base_iptm = {(ifc, sd_, k): sv for _d, ifc, sd_, k, _v, sv in selfchk}
    b_by = collections.defaultdict(list)
    n_nobase = 0
    for iface, sd_, k, _v, dq, _vm in rows:
        if dq is None:
            continue
        sv = base_iptm.get((iface, sd_, k))
        if sv is None:
            n_nobase += 1
        else:
            b_by[iface].append((sv, dq, sd_, k))
    if n_nobase or set(b_by) != set(byif):
        # NO NUMBER RATHER THAN A PARTIAL ONE. A baseline over fewer poses, or over fewer
        # interfaces, is not the thing this result is being compared against -- and a silently
        # narrower baseline is the same class of error as the hardcoded one it replaced.
        print(f"  baseline to beat: UNAVAILABLE -- {n_nobase} scored pose(s) carry no stored ipTM "
              f"in {a.results}, and {len(set(byif) - set(b_by))} interface(s) carry none at all, "
              f"so the shipped head's selection cannot be reproduced over this pool.")
    else:
        b_sel = [_pick(v)[1] for v in b_by.values()]
        out["baseline_mean_dockq"] = round(statistics.mean(b_sel), 4)
        out["baseline_frac_acc"] = round(
            sum(1 for d in b_sel if d >= ACCEPTABLE) / len(b_sel), 4)
        print(f"  baseline   {out['baseline_mean_dockq']:.4f}   "
              f"{out['baseline_frac_acc']:.4f}   (shipped head over THESE {n} interface(s) at "
              f"budget {a.budget}, from results.csv's recorded ipTM at 4dp)")

    # ---- PER-DEPTH STRATA, WHICH IS WHAT A MIXED-BUDGET PASS ACTUALLY MEASURES.
    #
    # WHY THE POOLED NUMBER IS NOT ENOUGH. "frac acceptable at top 1" is a different problem at
    # different depths: on the training pool one interface picks one pose out of 75 and another
    # picks out of 5, and the shallow one is far more likely to have no acceptable pose to find at
    # all. Pooling them yields a number that moves when the DEPTH MIX changes and looks exactly
    # like the 947-interface budget-15 slice number while being a different measurement -- which
    # is the substitution every guard in this file exists to prevent. So the pass reports one
    # stratum per depth, each with its own oracle (what a perfect ranker over THOSE candidates
    # would get) and its own shipped baseline over THE SAME rows, and the pooled line is labelled
    # as covering mixed depths.
    #
    # DERIVED FROM THE MANIFEST, NOT FROM THE ROW COUNTS. The depth of an interface is a property
    # of the intended set, so it is read back through intended_seeds -- the same function the
    # coverage contract enforced above. Counting the rows per interface instead would make the
    # strata agree with the data by construction even when the data is short.
    if getattr(a, "mixed_budget", False):
        _depth_of = {i: len(intended_seeds(a, i.rsplit("_", 1)[0])) for i in byif}
        out["budget_mode"] = "mixed-per-structure"
        out["budget_max"] = a.budget
        out["depth_hist"] = {str(d): c for d, c in
                             sorted(collections.Counter(_depth_of.values()).items(),
                                    reverse=True)}
        if len(set(_depth_of.values())) == 1:
            print("  NOTE: every interface in THIS pass turned out to carry the same depth, so "
                  "the pooled number above is a uniform-budget number; the mixed labelling is "
                  "still applied, because the manifest's claim is what the label describes.")

        def _stratum(dqs, odqs, bdqs, d):
            s = {"n_interfaces": len(dqs), "seeds_per_interface": d,
                 "candidates_per_interface": d * a.nsample,
                 "mean_dockq": round(statistics.mean(dqs), 4),
                 "frac_acc": round(sum(1 for x in dqs if x >= ACCEPTABLE) / len(dqs), 4),
                 "oracle_mean_dockq": round(statistics.mean(odqs), 4),
                 "oracle_frac_acc": round(sum(1 for x in odqs if x >= ACCEPTABLE) / len(odqs), 4)}
            s["headroom"] = round(s["oracle_mean_dockq"] - s["mean_dockq"], 4)
            if bdqs is not None:
                s["baseline_mean_dockq"] = round(statistics.mean(bdqs), 4)
                s["baseline_frac_acc"] = round(
                    sum(1 for x in bdqs if x >= ACCEPTABLE) / len(bdqs), 4)
            return s

        out["strata"] = {}
        print(f"\nPER-DEPTH STRATA ({out['ckpt']}, selected by {a.select_by.upper()}-pooled ipTM; "
              f"the pooled line above covers all of these together)")
        print(f"  {'depth':>5} {'cands':>6} {'n':>5}   {'ours q':>7} {'ours top1':>9}   "
              f"{'ship q':>7} {'ship top1':>9}   {'oracle q':>8} {'oracle top1':>11}")
        for d in sorted(set(_depth_of.values()), reverse=True):
            _ifs = [i for i, dd in _depth_of.items() if dd == d]
            _sel = [_pick(byif[i])[1] for i in _ifs]
            _orc = [max(dq for _v, dq, _s, _k in byif[i]) for i in _ifs]
            # THE SAME VERDICT THE POOLED BASELINE REACHED, not a weaker one. Gating on
            # interface membership alone let a stratum print a ship column computed from a
            # NARROWER candidate set: with one pose per interface missing its stored ipTM, the
            # pooled line correctly said "baseline to beat: UNAVAILABLE" while the strata table
            # printed 0.2416/0.3008 and 0.1884/0.2245 against true values of 0.2417/0.3083 and
            # 0.1874/0.2313 -- and the closing paragraph then told the reader to compare against
            # exactly that narrowed column. Found in review. "baseline_mean_dockq" in `out` IS
            # the pooled verdict: it is set only on the branch where every scored pose carried a
            # stored ipTM and every interface had one.
            _bse = ([_pick(b_by[i])[1] for i in _ifs]
                    if "baseline_mean_dockq" in out and all(i in b_by for i in _ifs) else None)
            st = _stratum(_sel, _orc, _bse, d)
            out["strata"][f"depth_{d}"] = st
            print(f"  {d:>5} {d * a.nsample:>6} {len(_ifs):>5}   "
                  f"{st['mean_dockq']:>7.4f} {st['frac_acc']:>9.4f}   "
                  + (f"{st['baseline_mean_dockq']:>7.4f} {st['baseline_frac_acc']:>9.4f}   "
                     if _bse is not None else f"{'--':>7} {'--':>9}   ")
                  + f"{st['oracle_mean_dockq']:>8.4f} {st['oracle_frac_acc']:>11.4f}")
        print("  THE POOLED LINE IS NOT COMPARABLE TO A UNIFORM-BUDGET NUMBER: choosing among "
              f"{min(set(_depth_of.values())) * a.nsample} candidates and among "
              f"{a.budget * a.nsample} are different problems, and the pooled value moves with "
              "the depth mix alone. "
              + ("Compare it ONLY against the baseline column, which is the shipped head over "
                 "these same rows, or compare a stratum against another pass at the SAME depth "
                 "over the SAME interfaces."
                 if "baseline_mean_dockq" in out else
                 "AND THERE IS NO BASELINE COLUMN in this pass (see 'baseline to beat: "
                 "UNAVAILABLE' above), so the only valid comparison left is a stratum against "
                 "another pass at the SAME depth over the SAME interfaces."))

    if a.out:
        with open(a.out, "w") as fh:
            import json
            json.dump(out, fh, indent=1)
        print(f"  wrote {a.out}")
    return 0


def _ca_coords(feat, px, pose):
    """(T, 3) CA coordinates for one pose, and which tokens have one.

    CA, NOT THE DISTOGRAM REPRESENTATIVE. distogram_rep_atom_mask is CB for ordinary residues and
    CA only for glycine; ABAG-Rank measures CA-CA. On 10fj the two differ at 1,158 of 4,795 atoms,
    1.42 A apart on average, and at a 12 A cutoff the CB convention loses 198 real pairs and adds
    430 spurious ones.

    DERIVED FROM THE TRUNK, not read from a label npz: pose_direction.derive_frames returns the
    pae_rep_atom_mask, which IS the CA mask, and it was verified exact against the label npz on all
    500 training structures. validation/fold has 53 trunks and no labels, so a label-based mask
    could not be used on the held-out set at all.
    """
    import pose_direction
    _fai, ca_mask = pose_direction.derive_frames(feat)
    ca_mask = ca_mask.detach().cpu().numpy() if hasattr(ca_mask, "detach") else np.asarray(ca_mask)
    a2t = feat["atom_to_token_idx"]
    a2t = a2t.detach().cpu().numpy() if hasattr(a2t, "detach") else np.asarray(a2t)
    asym = feat["asym_id"]
    asym = asym.detach().cpu().numpy() if hasattr(asym, "detach") else np.asarray(asym)
    T = len(asym)
    xyz = px[pose] if px.ndim == 3 else px
    out = np.full((T, 3), np.nan, dtype=np.float32)
    seen = np.zeros(T, dtype=bool)
    for ai in np.where(ca_mask.astype(bool))[0]:
        t = int(a2t[ai])
        if not seen[t]:
            out[t] = xyz[ai]
            seen[t] = True
    return out, seen, asym


_VALID_CACHE = {}


def _valid_tokens(a, pdb, n_tokens):
    """[T] bool: tokens whose residue is known, from abag_rank/restypes.py.

    REQUIRED, NOT OPTIONAL. Without it the closest-pair fallback can select a pair that the
    feature builder later drops for containing an X, and the correct fallback -- the closest pair
    of KNOWN residues -- may lie beyond the dump cutoff and be gone for good.
    """
    if pdb not in _VALID_CACHE:
        f = os.path.join(a.dump_pae_restypes, f"{pdb}.npz")
        if not os.path.exists(f):
            raise SystemExit(
                f"STOP: {pdb}: no residue letters at {f}. --dump-pae needs them to apply "
                f"upstream's X filter before choosing the closest-pair fallback; run "
                f"abag_rank/restypes.py for this population first.")
        one = np.load(f)["residue_one_letter"]
        _VALID_CACHE[pdb] = np.array([str(c) != "X" for c in one], dtype=bool)
    v = _VALID_CACHE[pdb]
    if len(v) != n_tokens:
        raise SystemExit(f"STOP: {pdb}: {len(v)} residue letter(s) against {n_tokens} token(s).")
    return v


_PAE_ACC = {"pdb": None, "sum": None, "n": 0}


def _pae_accumulate(a, pdb, tpp, shard_tag):
    """Running per-complex sum of the DENSE PAE, so pae_col_mean can be exact.

    WHY THE SPARSE DUMP IS NOT ENOUGH. Upstream's stage 1 writes EVERY inter-chain pair with no
    distance cutoff (01_process_af3_predictions.py:1184-1190), and stage 3 means over those, so
    `pae_col_mean` for a pair includes the poses in which that pair is far apart. Our dump keeps
    only pairs within 16 A, so a pair at 8 A in one pose and 25 A in another contributes once
    instead of twice and the mean is wrong -- not by a rounding error but by the whole weight of
    the omitted poses. Centring is one of this model's central features, so that is a semantic
    difference, not a storage one. Caught in review.

    The fix does not need dense per-pose storage: the dense tensor is already in hand on the GPU,
    so a running sum and count per complex gives the exact mean for ~1.3 MB per complex (float32
    T x T), against ~60 GB to keep every pose. Partials are written per shard and merged, because
    a complex's poses are split across shards.
    """
    acc = _PAE_ACC
    if acc["pdb"] != pdb:
        _pae_flush(a, shard_tag)
        acc["pdb"], acc["sum"], acc["n"] = pdb, np.zeros_like(tpp, dtype=np.float64), 0
    if acc["sum"].shape != tpp.shape:
        raise SystemExit(f"STOP: {pdb}: PAE shape {tpp.shape} against accumulator "
                         f"{acc['sum'].shape}. Not the same molecule.")
    acc["sum"] += tpp
    acc["n"] += 1


def _pae_flush(a, shard_tag):
    """Write this complex's partial sum. Merged across shards by abag_rank/merge_pae_mean.py."""
    acc = _PAE_ACC
    if acc["pdb"] is None or acc["n"] == 0:
        return
    d = os.path.join(a.dump_pae, acc["pdb"])
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, f"_paesum_{shard_tag}.npz")
    # ATOMIC: a partial sum that looks complete would silently skew every centred feature of this
    # complex, so it is written aside and renamed.
    # np.savez_compressed APPENDS .npz to a name that lacks it, so what it actually writes is
    # <stem>.tmp.npz, not <stem>.tmp. Renaming the name we passed raises FileNotFoundError and
    # leaves a stray .tmp.npz that a directory scan could mistake for a result -- which is exactly
    # what the first run of this code did. Caught by the smoke test, not by review.
    tmp = f + ".tmp"
    np.savez_compressed(tmp, pae_sum=acc["sum"].astype(np.float64),
                        n_poses=np.int64(acc["n"]), pdb=acc["pdb"])
    os.replace(tmp + ".npz", f)
    acc["pdb"], acc["sum"], acc["n"] = None, None, 0


def _dump_pose(a, pdb, seed, sample, tpp, feat, px, pose):
    """Write ONLY what the reranker consumes, for one pose.

    WHAT IS SAVED AND WHY NOTHING MORE. A dense PAE matrix is 1.5 MB a pose, ~60 GB over our
    38,150; every inter-chain pair regardless of distance is ~2 MB a pose, ~76 GB. The reranker
    only ever sees pairs near the interface, so only pairs under --dump-pae-cutoff are written,
    plus -- unconditionally -- the single closest pair of every ordered chain pair, so the
    zero-contact fallback upstream applies can always be satisfied without going back to the GPU.
    That is ~3 GB in total.

    The cutoff here is deliberately WIDER than the 12 A the model uses, so the dataset can apply
    its own cutoff, sorting and truncation without a second pass.

    asym_i/asym_j travel with each pair because an interface is a CHAIN PAIR, and which asym pair
    an interface corresponds to is decided per pose by OST -- not by a static table. Keeping the
    chain of each pair lets the dataset select an interface's pairs by that per-pose answer.
    """
    rep, seen, asym = _ca_coords(feat, px, pose)
    # UPSTREAM DROPS X PAIRS BEFORE THE CUTOFF AND BEFORE THE FALLBACK
    # (preprocess_shards.process_single_sample), so a fallback chosen over all tokens can pick a
    # pair that features.py then discards, leaving the interface with no pair at all and no way to
    # recover one without another forward. restypes.py establishes that X residues are real here:
    # 103 of 5,549 sequences contain one. Caught in review.
    valid = _valid_tokens(a, pdb, len(asym))
    if tpp.shape[0] != len(asym):
        raise SystemExit(f"STOP: {pdb}/{seed}/{sample}: PAE is {tpp.shape[0]} tokens against "
                         f"{len(asym)} in the trunk. Not the same molecule.")
    d = np.linalg.norm(rep[:, None, :] - rep[None, :, :], axis=-1)
    ok = seen[:, None] & seen[None, :] & valid[:, None] & valid[None, :]
    inter = asym[:, None] != asym[None, :]
    keep = inter & ok & (d <= a.dump_pae_cutoff)
    # the closest pair of every ordered chain pair, so the fallback never needs the GPU again
    for ci in np.unique(asym):
        for cj in np.unique(asym):
            if ci == cj:
                continue
            m = (asym[:, None] == ci) & (asym[None, :] == cj) & ok
            if not m.any():
                continue
            dd = np.where(m, d, np.inf)
            i0, j0 = np.unravel_index(np.argmin(dd), dd.shape)
            if np.isfinite(dd[i0, j0]):
                keep[i0, j0] = True
    ii, jj = np.where(keep)
    out = os.path.join(a.dump_pae, pdb)
    os.makedirs(out, exist_ok=True)
    _f = os.path.join(out, f"{seed}_{sample}.npz")
    # ATOMIC. An interrupted export must not leave a file that looks complete to a dataset builder
    # enumerating the directory. Caught in review.
    np.savez_compressed(
        _f + ".tmp",
        inter_idx=ii.astype(np.int32), inter_jdx=jj.astype(np.int32),
        asym_i=asym[ii].astype(np.int16), asym_j=asym[jj].astype(np.int16),
        interchain_pae_vals=tpp[ii, jj].astype(np.float32),
        interchain_ca_distances=d[ii, jj].astype(np.float32),
        n_tokens=np.int32(len(asym)), cutoff=np.float32(a.dump_pae_cutoff),
        pdb=pdb, seed=np.int32(seed), sample=np.int32(sample))
    os.replace(_f + ".tmp.npz", _f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/validation/fold")
    ap.add_argument("--cache-suffix", default="",
                    help="READ THE CACHE FROM <fold>/trunks<SUFFIX> AND <fold>/labels<SUFFIX> "
                         "INSTEAD OF trunks/ and labels/. Default \"\" is exactly today's "
                         "behaviour. Same flag and same spelling as phase_k_train.py's, so the "
                         "scoring pass and the training run cannot end up pointed at different "
                         "candidate sets -- which, with one flag on one side only, is a "
                         "divergence neither side's output would show. There is no fallback: a "
                         "missing suffixed directory is a hard STOP naming the suffix.")
    ap.add_argument("--results", default=f"{ROOT}/validation/fold/results.csv")
    ap.add_argument("--pool", default=f"{ROOT}/validation/fold/pool.csv")
    ap.add_argument("--roles", default=f"{ROOT}/validation/fold/chain_roles.csv")
    ap.add_argument("--ckpt", default="", help="a head state dict from phase_k_train; empty = shipped")
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--budget", type=int, default=100, help="seeds per interface, from --seed-base")
    ap.add_argument("--seed-base", type=int, default=400000)
    ap.add_argument("--seed-manifest", default="",
                    help="json recording WHICH seeds a trimmed fold kept per structure "
                         "({structures: {pdb: {seeds: [...]}}, seed_range: [lo, hi]}). Without it "
                         "the intended set is the contiguous window from --seed-base, which a "
                         "trimmed fold does not satisfy.")
    ap.add_argument("--mixed-budget", action="store_true",
                    help="ALLOW THE --seed-manifest TO KEEP A DIFFERENT NUMBER OF SEEDS PER "
                         "STRUCTURE, and label the result as the mixed-budget measurement it is. "
                         "--budget then names the DEEPEST structure rather than every structure, "
                         "and the metric json carries depth_hist plus one `strata` entry per "
                         "depth, each with its own oracle and its own shipped baseline over the "
                         "same rows. REQUIRED FOR THE WHOLE TRAINING SET, which cannot be scored "
                         "under one budget at all: 947 of its 1,688 interfaces have 15 trunks and "
                         "741 have one, so --budget 15 stopped on 5,516 of 12,795 intended units. "
                         "Only works WITH a manifest that itself declares mixed:true; the flag on "
                         "a uniform manifest, and a mixed manifest without the flag, are both "
                         "hard stops, so no existing uniform pass can lose its depth assertion by "
                         "picking up one half of this pair. The POOLED mean_dockq/frac_acc of a "
                         "mixed pass is NOT comparable to a uniform-budget number -- selecting "
                         "among 5 candidates and among 75 are different problems -- which is why "
                         "the per-depth strata are reported beside it.")
    ap.add_argument("--nsample", type=int, default=5,
                    help="poses per unit, as the fold wrote them. Part of the coverage contract: "
                         "the intended key set is interfaces x seeds x THIS, so a budget label "
                         "asserts a specific number of rows rather than merely equal depth.")
    ap.add_argument("--sample-ids", default="",
                    help="WHICH sample ids a unit carries, e.g. \"0-4,100-109\" for the "
                         "15-candidate cache, in deeprank_features.parse_samples' spelling. "
                         "Default \"\" means 0..--nsample-1, exactly today's contract. IT IS NOT "
                         "A COUNT: the coverage check compares the ids it SAW against the ids it "
                         "INTENDED, and a 15-candidate unit's ids are 0-4 plus 100..109, which no "
                         "value of --nsample can produce -- every regenerated candidate then "
                         "lands outside the intended set and the pass stops. Must agree with "
                         "--nsample, so a 15-candidate pass cannot label itself as 5.")
    ap.add_argument("--iptm-tol", type=float, default=2e-3,
                    help="how closely the recomputed ipTM must reproduce results.csv with the "
                         "SHIPPED head. bf16 trunk tensors are stored and reloaded and the head runs "
                         "under autocast, so exact equality is not the bar.")
    ap.add_argument("--frame-direction", action="store_true",
                    help="the checkpoint was trained with phase_k_train --frame-direction, so the "
                         "head carries a frame_dir_proj the stock model does not. Installs that "
                         "pathway before loading, and reads frame_atom_index / pae_rep_atom_mask "
                         "from the label npz beside each trunk. phase_k_train passes this "
                         "automatically; without it the checkpoint load refuses the extra tensor.")
    # CROPPING, SO A HEAD CAN BE SCORED ON THE INPUTS IT WAS TRAINED ON.
    #
    # This evaluator had no crop path at all, so every number it has ever produced is on FULL
    # structures -- while phase_k_train crops EVERY pose it trains on (o2qczq: 199,800 of 199,800,
    # median 53% of tokens kept). "In-sample" therefore meant the structures were training
    # structures and NOT that the inputs were training inputs, and a head read off its training
    # distribution is not being given a fair reading.
    #
    # THE CROP RULE IS NOT HERE AND NOT IN THE TRAINER EITHER. It is the Protenix PAIR-ANCHOR
    # crop, chosen OFFLINE by run_logging/crop_itm_rank.py::sample_crops_pair_anchor and written
    # to a pool by run_logging/select_crop_pool.py; this evaluator reads that pool through
    # --crop-pool (below) and slices with BC.slice_cached_unit, exactly as the trainer's
    # _crop_masks does. Pass the arm's own pool and --crop-index and the crop is reproduced by
    # construction -- a pool entry is a fixed token list, so there is no rule to re-derive and
    # nothing to drift.
    #
    # THE CONTACT-PLUS-MARGIN RULE THIS BLOCK USED TO DESCRIBE IS GONE. --crop-margin,
    # --crop-tokens and --crop-predicted-margin were deleted on 2026-11-13 and
    # BC.interface_crop_tokens / BC.crop_tokens_from_coords with them; the (contact, margin,
    # all_poses) triple below is a historical record, not a knob this evaluator turns.
    #
    # UNCROPPED IS STILL THE DEFAULT, and should stay the default: inference runs on whole
    # structures, so the uncropped number is the one that says whether a head is USEFUL. The
    # cropped number says whether it LEARNED something, which is a different question.
    ap.add_argument("--crop-contact", type=float, default=5.0,
                    help="INERT. It was the heavy-atom distance defining an interface token for "
                         "the retired contact-plus-margin crop, read by --crop-margin and "
                         "--crop-predicted-margin; both flags were deleted 2026-11-13. The live "
                         "crop is the pair-anchor pool --crop-pool reads, whose radius is baked "
                         "in when run_logging/crop_itm_rank.py builds it. Accepted only so an "
                         "old argv still parses.")
    ap.add_argument("--crop-all-poses", action="store_true",
                    help="INERT, for the same reason as --crop-contact. It chose the retired "
                         "margin crop from the union over all poses rather than pose 0; a "
                         "--crop-pool entry is one fixed token list, so there is no per-pose "
                         "choice left to make.")
    ap.add_argument("--pose-split-check", action="store_true",
                    help="score one pose per forward pass with NO crop. Scores must match the "
                         "batched path exactly. It exists because the retired "
                         "--crop-predicted-margin (deleted 2026-11-13) had to score poses one at "
                         "a time, and if splitting the pose dimension changed a score on its "
                         "own, every per-pose crop number would have been measuring the split "
                         "rather than the crop. Kept as a standing check on the pose split, "
                         "which --crop-pool does not need.")
    ap.add_argument("--labels", default="",
                    help="label npz root; defaults to <fold>/labels. The retired --crop-margin "
                         "needed it because that crop was DERIVED from ground-truth coordinates, "
                         "which is why this evaluator could once avoid reading labels at all. "
                         "--crop-pool still needs it, but only as bookkeeping: the crop comes "
                         "from the pool and reads no ground truth, and the label arrays are "
                         "re-indexed alongside the features by BC.slice_cached_unit.")
    ap.add_argument("--pose-perblock", action="store_true",
                    help="the checkpoint was trained with phase_k_train --pose-perblock, so the "
                         "head carries pose_perblock_proj tensors the stock model does not. "
                         "phase_k_train passes this automatically; without it the checkpoint load "
                         "refuses the extra tensors.")
    ap.add_argument("--pose-perblock-tied", action="store_true",
                    help="the checkpoint was trained with weight sharing across injected blocks. "
                         "The tensor COUNT differs between tied and untied, so this must match "
                         "how the head was trained or the load fails.")
    ap.add_argument("--pose-perblock-copy", action="store_true",
                    help="scoring counterpart of the trainer's --pose-perblock-copy: each injected\n"
                         "block gets its OWN copy of block 0's injection, so the "
                         "checkpoint carries pose_perblock_linear_no_bias_d* tensors "
                         "the stock model lacks. UNLIKE --pose-perblock-share this mode "
                         "DOES add tensors, so the state-dict guard below catches its "
                         "omission rather than silently scoring one-depth injection.")
    ap.add_argument("--pose-perblock-share", action="store_true",
                    help="the checkpoint was trained with --pose-perblock-share: block 0's OWN "
                         "pretrained injection (linear_no_bias_d AND linear_no_bias_d_wo_onehot) "
                         "re-applied at every block, with ZERO extra tensors. The tensor COUNT is "
                         "therefore IDENTICAL to a stock head, so unlike the other pathway flags "
                         "this one cannot be caught by the checkpoint-load guard -- omit it and "
                         "the checkpoint loads cleanly and is scored with the pose injected at "
                         "ONE depth instead of four, silently and wrongly. phase_k_train passes "
                         "it automatically. Not accepting it is what made arm wd656y exit 1 after "
                         "its first epoch: the flag was forwarded to a parser that did not know it.")
    # ------------------------------------------------------------------------------------------
    # THE COMPOSITIONAL SURFACE (phases/pose_axes.py), which the trainer now forwards instead of
    # the four mode flags above. THE EVALUATOR MUST BE ABLE TO BUILD WHATEVER THE TRAINER BUILT:
    # the axes express configurations the mode flags cannot -- blocks carrying onehot AND the raw
    # distance at zero init, a readout site carrying only one term -- and an evaluator that could
    # not name them would either refuse every such checkpoint or, where the tensor count happens
    # to match, score a different function.
    #
    # THE FLAGS ARE SPELLED OUT HERE, not registered by a shared helper, because
    # run_logging/pathway_flags.py reads this file's `ap.add_argument("--...")` calls with a regex
    # to learn what the evaluator accepts; a flag it cannot see is dropped from a derived eval
    # argv in silence, which is the failure that file exists to prevent.
    #
    # NO --pose-block-init / --pose-readout-init, for the same reason there has never been a
    # --pose-readout-copy-distance here: every head tensor comes from the checkpoint a few hundred
    # lines below, so an initialisation is overwritten before anything is scored, and the tensor
    # NAMES are a function of the TERMS alone.
    ap.add_argument("--pose-block-terms", default="",
                    help="the checkpoint was trained with phase_k_train --pose-block-terms, so "
                         "the head carries per-block injection tensors the stock model does not. "
                         "A comma list of onehot, dist, orient. The terms decide the tensor NAMES "
                         "and COUNT (onehot alone is pose_perblock_proj; onehot+dist is "
                         "pose_perblock_linear_no_bias_d plus ..._wo_onehot), so this must match "
                         "how the head was trained or the key-set guard below refuses the load. "
                         "phase_k_train passes it automatically.")
    ap.add_argument("--pose-block-weights", default="untied",
                    choices=["untied", "tied", "shared"],
                    help="how the per-block distance projections shared weights during training: "
                         "untied (one per depth), tied (one for the whole stack) or shared (block "
                         "0's OWN tensors, ZERO extra). tied changes the tensor COUNT and shared "
                         "removes the tensors entirely -- and shared therefore CANNOT be caught by "
                         "the load guard: omit it and the checkpoint loads cleanly and is scored "
                         "with the pose injected at ONE depth instead of four, silently and "
                         "wrongly, which is exactly the trap --pose-perblock-share documents.")
    ap.add_argument("--pose-readout-sites", default="",
                    help="the readout sites the checkpoint was trained with: a comma list of pre "
                         "and post. `pre` adds NO tensors beyond the post-only arm's -- it moves "
                         "the injection to pae_ln's input -- so its absence is not caught by the "
                         "load guard and the evaluator would score the pose added AFTER the "
                         "layernorm while the trainer trained it added BEFORE. pre,post adds a "
                         "second, independently weighted site whose pose_readout_post_* tensors "
                         "ARE in the checkpoint. phase_k_train passes this automatically.")
    ap.add_argument("--pose-readout-terms", default="",
                    help="which terms those readout sites carry: a comma list of onehot, dist, "
                         "orient. Each term is one tensor per site, so this decides the key set; a "
                         "mismatch fails the load. phase_k_train passes it automatically.")
    # --------------------------------------------------------------------------------------
    # THE READOUT SITE (phases/pose_readout.py), the fifth injection, SAME STORY AS --pose-inblock
    # BELOW: the trainer's --pose-readout adds pose_readout_d / pose_readout_d_wo_onehot (and
    # pose_readout_frame_dir with --frame-direction) to the confidence head, _head_ckpt_tensors
    # saves EVERY head tensor, so those keys are in the checkpoint -- and without these flags the
    # key-set guard below refuses every such checkpoint and the arm trains to completion with no
    # held-out or extra-eval number at all.
    ap.add_argument("--pose-readout", action="store_true",
                    help="the checkpoint was trained with phase_k_train --pose-readout, so the "
                         "head carries pose_readout_* tensors the stock model does not. Requires "
                         "--pose-perblock (or --pose-inblock): the hook READS that wrapper's "
                         "per-forward pose geometry. phase_k_train passes this automatically.")
    ap.add_argument("--pose-readout-prenorm", action="store_true",
                    help="the injection went into pae_ln's INPUT, not its output. SAME TENSOR "
                         "COUNT either way, so the state-dict guard cannot catch this one: omit "
                         "it and the checkpoint loads cleanly and is scored with the pose added "
                         "AFTER the layernorm instead of before it -- a different function, "
                         "silently. Same trap as --pose-perblock-share.")
    # --------------------------------------------------------------------------------------
    # IN-BLOCK POSE INJECTION, the pathway that had no scoring counterpart at all.
    #
    # phase_k_train --pose-inblock registers pose_inblock_d / pose_inblock_d_wo_onehot (and two
    # more with --pose-inblock-pae) on the confidence head. _head_ckpt_tensors saves every head
    # tensor, so those keys are IN the checkpoint -- and this evaluator knew nothing about them,
    # so the exact key-set guard below refused every in-block checkpoint as carrying tensors the
    # model does not have. The arm could train to completion and have no held-out DockQ at all.
    # Found by review before any in-block arm was launched, which is the only reason it was not
    # discovered as a dead eval shard after an epoch of GPU time.
    ap.add_argument("--pose-readout-post-zero", action="store_true",
                    help="the arm's second, post-layernorm injection site. The checkpoint carries "
                         "pose_readout_post_* tensors, so an eval without this flag fails the load.")
    ap.add_argument("--pose-mlp", action="store_true",
                    help="the checkpoint was trained with phase_k_train --pose-mlp, so the head "
                         "carries 15 pose_mlp_* tensors the stock model does not -- the shared "
                         "first layer of the nonlinear pose branch and its six per-site second "
                         "layers. The key-set guard below refuses every such checkpoint without "
                         "this flag, so an arm would train to completion with no eval number at "
                         "all. phase_k_train passes it automatically. Requires the flags that own "
                         "its six sites: --frame-direction, --pose-perblock, --pose-readout, "
                         "--pose-readout-prenorm and --pose-readout-post-zero; pose_mlp.install "
                         "refuses rather than scoring a four-site branch.")
    ap.add_argument("--pose-inblock", action="store_true",
                    help="the checkpoint was trained with phase_k_train --pose-inblock, so the "
                         "head carries pose_inblock_d* tensors the stock model does not. Installs "
                         "the same injection at the same point (inside the block, after "
                         "tri_mul_in) before loading. phase_k_train passes this automatically; "
                         "without it the checkpoint load refuses the extra tensors.")
    ap.add_argument("--pose-inblock-block", type=int, default=-1,
                    help="which pairformer block carries the injection. -1 (the default) means the "
                         "LAST block, matching the trainer's default. THE DEPTH IS PART OF THE "
                         "OPERATOR: the same two tensors at a different depth is a different "
                         "function, and the key-set guard cannot see the difference because the "
                         "tensor names do not carry the block index.")
    ap.add_argument("--pose-inblock-pae", action="store_true",
                    help="the checkpoint also carries the SECOND injection, after pae_ln in the "
                         "PAE readout (pose_inblock_pae_d*). phase_k_train passes this "
                         "automatically whenever it trained with it.")
    ap.add_argument("--no-self-check", action="store_true")
    ap.add_argument("--shipped-with-pathways", action="store_true",
                    help="deliberately score the SHIPPED (untrained) weights THROUGH an installed "
                         "pose/frame pathway -- an ablation, NOT the shipped baseline. Without it "
                         "a shipped pass that installs any pathway flag is refused at startup "
                         "(see refuse_shipped_with_pathways): that combination was run by accident "
                         "once and cost twelve minutes of three cards before the merge caught it. "
                         "Requires --no-self-check, because an installed pathway changes the model "
                         "and its ipTM cannot reproduce results.csv -- which is the post-hoc guard "
                         "you would otherwise pay the whole pass to hit. The metric json records "
                         "ckpt \"shipped+pathways\" with the flag list, so no reader can take it "
                         "for the baseline.")
    ap.add_argument("--allow-roles-fallback", action="store_true",
                    help="use chain_roles.csv when OST's per-pose mapping is unusable. OFF by "
                         "default: that table assigns one model chain per reference chain for the "
                         "whole structure, which is measured WRONG for chemically identical chains "
                         "(9eg6 on every pose, 7zra on some), and --ckpt runs skip the self-check "
                         "that caught it. An unmapped chain that is FORCED by elimination needs no "
                         "fallback and no flag.")
    ap.add_argument("--selfcheck-out", default="",
                    help="write EVERY row that fails the self-check to this csv, so the failure can "
                         "be analysed without re-running the evaluator.")
    ap.add_argument("--limit-units", type=int, default=0)
    ap.add_argument("--crop-pool", default="",
                    help="DIRECTORY of per-structure crop pools, the SAME format the trainer's "
                         "--crop-pool takes (run_logging/select_crop_pool.py). Scores every unit "
                         "on one crop instead of the whole structure.\n"
                         "WHICH CROP: --crop-index, default 0, the SAME one for every unit and "
                         "every epoch. The trainer rotates `epoch %% n` because it wants a "
                         "different view each epoch; an evaluator must not, or two checkpoints "
                         "would be scored on different inputs and the comparison between them "
                         "would be of the crops as much as of the heads.\n"
                         "THIS IS A PROXY, NOT A DEPLOYMENT NUMBER. The pool is selected so each "
                         "crop's DockQ regret against the UNCROPPED selection is within a "
                         "threshold (0.05 on validation/crop_final), which is what makes it "
                         "usable to rank checkpoints cheaply -- roughly 3x faster, since the cost "
                         "is quadratic in tokens and these are 256 against a 482-token median. "
                         "Every number this project reports against shipped is uncropped, and a "
                         "cropped one is not comparable with them.")
    ap.add_argument("--crop-index", type=int, default=0,
                    help="which crop of each structure's pool to use. Fixed across units and "
                         "checkpoints on purpose; see --crop-pool.")
    ap.add_argument("--extra-poses", default="",
                    help="REGENERATED POSE STORES the pose->sample join may draw on, as "
                         "\"<dir>:<base>,...\" in phase_j_build_cache's spelling, e.g. "
                         "\"poses_extra:100,poses_extra2:105,poses_pinned:200,poses_pinned2:205\". "
                         "Default \"\" keeps phase_j's EXTRA_SPECS, which is poses_extra:100 and "
                         "poses_extra2:105 ONLY -- 15 sample ids, not the 30 the trainer sees. The "
                         "trainer reaches 30 because it is passed --extra-poses explicitly; this "
                         "script had no such flag, so an epoch-10 eval silently covered half the "
                         "pose grid the baseline was built over. Note poses_pinned3 is deliberately "
                         "absent from every default: those poses are excluded from the cohort.")
    ap.add_argument("--join-cache", default="",
                    help="cache the pose->sample join (unit_dir and sample indices) in this json "
                         "and reuse it. The join is derived from the trunk's coordinates and the "
                         "pose cifs, neither of which changes between epochs, so re-deriving it "
                         "every pass costs a measured 3.6 min per shard for an answer that cannot "
                         "differ. OFF by default: it changes nothing about the metric, but a stale "
                         "cache would, so it is opt-in and keyed on the trunk's mtime and size.")
    # THE HELD-OUT PAE LOSS, IN THIS PASS'S OWN FORWARD. Off by default.
    #
    # WHY IT BELONGS HERE: the DockQ metric and the PAE loss were two passes over the same poses,
    # and once --val-loss-uncropped is on they see IDENTICAL inputs -- so the second forward was
    # duplication, ~12 min of three cards per epoch. The confidence head already produces the
    # 64-bin logits; run_logging/pae_eval_loss.py computes the loss from them before they are
    # discarded.
    #
    # WRITTEN TO A SIDECAR, NOT INTO rows_out. That row tuple is a six-field contract shared by
    # the sharded and plain paths and has already broken twice when a field was added -- once
    # raising ValueError on one path and NameError on the other. A separate file keyed by
    # (pdb, seed, sample) also happens to be exactly the shape run_logging/val_pae_split.py
    # already reads, so the good/bad split needs no new reader.
    ap.add_argument("--pae-loss", action="store_true",
                    help="compute the training PAE loss for every scored pose in this pass, from "
                         "the logits the confidence head already produced, and write it beside "
                         "--rows-out. Needs --pair-iptm-only, --pae-scored-pairs and labels.")
    ap.add_argument("--pae-loss-labels", default="",
                    help="label root for --pae-loss; defaults to <fold>/labels.")
    ap.add_argument("--pae-loss-out", default="",
                    help="sidecar path; defaults to paeloss_<rows-out basename> in the "
                         "same directory. Deliberately NOT rows_*.pae.csv: that matches the "
                         "rows_*.csv glob six other readers use.")
    ap.add_argument("--dump-pae", default="",
                    help="write per-pose EXPECTED ALIGNED ERROR (Angstroms) for the ABAG-Rank "
                         "export, into <dir>/<pdb>/<seed>_<sample>.npz. Only the inter-chain pairs "
                         "in that complex's fixed pair set are written -- dense matrices would be "
                         "~60 GB over 38,150 poses against ~1.4 GB sparse. Requires "
                         "--pair-iptm-only (that path already computes the PAE probabilities) and "
                         "--dump-pae-pairsets. The sample index comes from the coordinate-identity "
                         "join, not from a (pdb, seed, sample) guess.")
    ap.add_argument("--dump-pae-restypes", default="",
                    help="directory of per-token residue letters from abag_rank/restypes.py. "
                         "Required with --dump-pae: upstream drops X pairs BEFORE the cutoff and "
                         "before the closest-pair fallback, so the fallback must know them.")
    ap.add_argument("--dump-pae-cutoff", type=float, default=16.0,
                    help="CA-CA cutoff for what the dump keeps. Wider than the 12 A the model "
                         "uses, so the dataset can apply its own cutoff and the closest-pair "
                         "fallback without a second GPU pass.")
    ap.add_argument("--select-by", choices=("max", "mean"), default="max",
                    help="WHICH POOLED ipTM SELECTS THE POSE. max is shipped ipTM and the default, "
                         "so every existing number stays comparable. mean requires --pool-mean and "
                         "is what an arm trained with --rank-pool mean must be scored by: training "
                         "one quantity and selecting by another measures neither. Both selections "
                         "are REPORTED whenever --pool-mean is on, so the choice only moves which "
                         "one is the headline. Added after review found the trainer optimising the "
                         "mean while this evaluator selected by the max.")
    ap.add_argument("--pool-mean", action="store_true",
                    help="ALSO compute chain_pair ipTM pooled as the MEAN over anchor rows and "
                         "write it as an extra iptm_mean column. ADDITIVE AND DEFAULT OFF: the "
                         "selection, the self-check and every existing column stay on the MAX, "
                         "which is what shipped ipTM is and what every baseline in this repo "
                         "used, so the two poolings can be compared offline from one pass "
                         "instead of being swapped and recomputed. Needs --pair-iptm-only, "
                         "whose path already has the PAE probabilities.")
    ap.add_argument("--pair-iptm-only", action="store_true",
                    help="compute chain_pair_iptm directly from PAE instead of the whole Protenix "
                         "summary, whose other fields this script computes and discards. Measured "
                         "bit-identical (largest difference 0.000e+00 over 25 units) and 2.7 min "
                         "faster per 26.1 min pass; see phase_k_eval_stage_timing.py. OFF by "
                         "default because a metric path is not changed on a 25-unit sample without "
                         "being asked.")
    ap.add_argument("--prefetch", action="store_true",
                    help="read the next unit's trunk on a background thread while the GPU scores "
                         "this one. Load is a measured 4.7 min per shard of a 26.1 min pass and is "
                         "strictly serial with the forward today, at 813 MB/s against a disk that "
                         "does 1782. OFF by default.")
    ap.add_argument("--allow-partial", action="store_true",
                    help="report a metric that does NOT cover its stated budget: missing trunks, "
                         "poses without DockQ, or interfaces of unequal depth. OFF by default, "
                         "because a number labelled 'budget 100' computed from one seed is worse "
                         "than no number.")
    ap.add_argument("--out", default="")
    # ---- SHARDING. The evaluator is embarrassingly parallel: every unit loads its own trunk and
    # scores independently, so nothing has to be communicated between shards and no process group
    # is needed -- which also keeps it clear of the NCCL fault on this box. A shard does the GPU
    # work for its slice and writes per-pose ROWS; the aggregate checks (self-check, coverage,
    # metric) can only be judged on the UNION, so they run once in --rows-in mode, on CPU.
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--drop-unmapped-poses", action="store_true",
                    help="IN --rows-out MODE ONLY: write the rows that resolved, record the "
                         "unmapped poses in the meta, and EXIT 0 instead of refusing. The shard "
                         "previously hard-stopped, which killed every shard of the pass and left "
                         "the merge nothing to drop -- 4zto's 50-of-75 failure records took down "
                         "a 67,425-pose in-sample run three times that way. The interfaces whose "
                         "poses went missing are then short of their sub-pool's depth and are "
                         "dropped BY NAME by --drop-incomplete-ifaces at the merge, which is "
                         "where that decision belongs. It is deliberately inert outside "
                         "--rows-out: a single-process metric run still refuses, because there "
                         "no later step would catch the gap.")
    ap.add_argument("--drop-incomplete-ifaces", action="store_true",
                    help="MERGE ONLY. Report over the interfaces that are COMPLETE and drop the "
                         "ones that are not, naming them in the metric json and on stdout. "
                         "Without it a single unresolvable pose discards every finished pose in "
                         "the run: 4zto's OST chain mapping failed when its poses were generated "
                         "(\"Target chain M is not available in target processed\"), 50 of its 75 "
                         "pose jsons are failure records, and that refused a merge holding 67,325 "
                         "of 67,425 deep rows -- an hour of GPU for nothing, twice. An interface "
                         "is dropped WHOLE rather than counted at partial depth, because a "
                         "selection over 25 of 75 candidates is a different and easier problem "
                         "than the one the budget label claims. The baseline must then be computed "
                         "over the same reduced interface set or the comparison is invalid.")
    ap.add_argument("--rows-out", default="",
                    help="write this shard's per-pose rows here and exit before the aggregate "
                         "checks, which are meaningless on a slice.")
    ap.add_argument("--rows-in", default="",
                    help="comma-separated row csvs from --rows-out. Runs the self-check, the "
                         "coverage contract and the metric on their union, on CPU, with no model.")
    a = ap.parse_args()
    # THE CACHE SUBDIRECTORY NAMES, from phase_k_train.cache_dirs -- the SAME function the trainer
    # resolves them with, not a second spelling of it. That is what makes "the scoring pass and
    # the training run cannot diverge" a property of the code rather than of whoever typed the
    # argv. Every read of the cache below joins these onto --fold rather than the literals.
    # THE INTENDED SAMPLE IDS, resolved once and used by the coverage contract below. Keyed to
    # --nsample so the two cannot disagree: --sample-ids says WHICH candidates a unit carries and
    # --nsample says HOW MANY, and a pass that scored 15 while labelling its depth 5 would be
    # wrong in every per-interface count it prints.
    a.sample_id_list = parse_sample_ids(a.sample_ids) if a.sample_ids else list(range(a.nsample))
    if len(a.sample_id_list) != a.nsample:
        raise SystemExit(f"STOP: --sample-ids names {len(a.sample_id_list)} sample(s) "
                         f"({a.sample_id_list[:4]}...) but --nsample is {a.nsample}. Pass "
                         f"--nsample {len(a.sample_id_list)}.")
    import phase_k_train as _PKT
    _, a.trunk_subdir, a.label_subdir, _ = _PKT.cache_dirs(a.fold, a.labels, a.cache_suffix)
    if a.cache_suffix:
        # LOUD, AND BEFORE THE MODEL LOADS. No fallback to trunks/ or labels/: a suffix that names
        # nothing means the pass would otherwise score the ORIGINAL 5-candidate cache while its
        # output claimed the suffixed one, and no number it writes would show the difference.
        # RESOLVED THROUGH cache_dirs, NOT BY JOINING ONTO a.fold. --fold is a comma-separated
        # LIST, so os.path.join(a.fold, ...) produces one bogus path with the subdirectory glued
        # to the last root ("A,B/trunks15") and this guard then refuses a cache that is present
        # under both roots. That is exactly the multi-root bug the shared resolver exists to
        # prevent, so the guard has to ask it rather than re-derive the answer.
        _roots, _tsub, _lsub, _ldirs = _PKT.cache_dirs(a.fold, a.labels, a.cache_suffix)
        _miss = [os.path.join(r, _tsub) for r in _roots
                 if not os.path.isdir(os.path.join(r, _tsub))]
        _miss += [d for d in _ldirs if not os.path.isdir(d)]
        if _miss:
            raise SystemExit(
                f"STOP: --cache-suffix {a.cache_suffix!r} selects {a.trunk_subdir}/ and "
                f"{a.label_subdir}/ under --fold, and these do not exist: {_miss}.\n"
                f"  This pass will NOT fall back to trunks/ or labels/. Build the suffixed cache "
                f"(run_logging/build_overfit20_cache15.py for suffix 15), point --fold at the "
                f"root that carries it, or drop --cache-suffix.")
        print(f"cache: reading {a.trunk_subdir}/ and {a.label_subdir}/ under {a.fold} "
              f"-- NOT trunks/ or labels/")
    # THE FLAG-VS-CHECKPOINT CHECK FIRST, because it is the cheapest refusal in this file and the
    # most expensive one to discover late: see refuse_shipped_with_pathways for the twelve GPU
    # minutes it is paying back.
    #
    # NOT ON THE MERGE PATH, and that is not a hole. phase_k_eval_sharded.py hands the merge the
    # shards' --extra but NO --ckpt (merge_rows restores it from the shard metas), so a TRAINED
    # head's merge arrives here looking shipped with every pathway flag present -- refusing it
    # would break every sharded evaluation in the project, including the trainer's own. The merge
    # is checked inside merge_rows instead, against the shards' own recorded flags, which is the
    # honest record of what was installed rather than whatever this invocation was handed.
    _arch_installed = arch_flags_installed(a, ap)
    # CARRIED ON THE NAMESPACE so the shard meta, the metric label and the self-check's own
    # explanation all describe the SAME pass rather than three recomputations of it.
    a.arch_installed = _arch_installed
    if not a.rows_in:
        refuse_shipped_with_pathways(_arch_installed, a, "startup")
    # THE ONE NORMALISATION POINT FOR POSE INJECTION, the trainer's verbatim (phase_k_train.py,
    # just after its own parse_args), so a combination that is a hard stop when training is a hard
    # stop when scoring too.
    #
    # AFTER arch_flags_installed AND AFTER THE SHIPPED REFUSAL, deliberately. Those two read the
    # flags as they were TYPED, and the shipped refusal is the cheapest and most informative stop
    # in this file: a shipped pass that names a pathway flag must be refused for THAT, not for
    # whatever is incomplete about the flag combination. Normalising first made
    # `--pose-perblock-share` on a shipped pass report "share without --pose-perblock" and leave
    # the twelve-GPU-minute substitution unmentioned.
    try:
        _POSE_BLK, _POSE_RD = _PAX.normalise(a)
    except _PAX.PoseConfigError as e:
        raise SystemExit(str(e))
    # AND THE ABLATION CANNOT BE HALF-ASKED-FOR. --shipped-with-pathways says the model is
    # deliberately not the shipped one, so results.csv cannot be reproduced and the self-check
    # WILL stop the merge -- after the GPU work. Refused here instead.
    if a.shipped_with_pathways and not a.ckpt and not a.no_self_check:
        raise SystemExit(
            "STOP: --shipped-with-pathways needs --no-self-check. The installed pathway changes "
            "the model, so its recomputed ipTM cannot reproduce results.csv, so the self-check at "
            "the merge would stop this pass with every forward pass already paid for. Pass both "
            "flags, or drop --shipped-with-pathways and score the shipped head as shipped.")
    # CHECKED FROM argv, BEFORE ANYTHING LOADS. Two crop rules at once is knowable here, and a
    # refusal that waits for the model load arrives minutes later and on a worker.
    #
    # --mixed-budget WITHOUT A MANIFEST IS THE THIRD HALF-OPEN DOOR, and it is checked here
    # because intended_seeds returns the contiguous window before it ever reads a manifest:
    # the flag's own double-lock could not see that case. Reproduced in review -- the completed
    # uniform budget-15 slice pass re-merged with --mixed-budget and no --seed-manifest exited 0
    # and wrote budget_mode "mixed-per-structure", budget_max 15 and a strata block over a pool
    # with ONE depth, with seed_manifest "". Every number was right and every label was wrong,
    # which is the one substitution the mixed labelling exists to prevent.
    if a.mixed_budget and not a.seed_manifest:
        raise SystemExit("STOP: --mixed-budget needs --seed-manifest. Without one the intended "
                         "seed set is the contiguous window from --seed-base, which is a UNIFORM "
                         "depth -- so the pass would label a uniform measurement 'mixed' in its "
                         "json and its headline while no manifest recorded what the depths were. "
                         "Pass the mixed manifest, or drop --mixed-budget.")
    if a.dump_pae:
        if not a.pair_iptm_only:
            raise SystemExit("STOP: --dump-pae needs --pair-iptm-only; the PAE probabilities it "
                             "reuses are computed only on that path.")
        if not a.dump_pae_restypes or not os.path.isdir(a.dump_pae_restypes):
            raise SystemExit(f"STOP: --dump-pae needs --dump-pae-restypes; got "
                             f"{a.dump_pae_restypes!r}. Upstream's X filter runs before the "
                             f"cutoff and before the fallback, so the dump must apply it too.")
        os.makedirs(a.dump_pae, exist_ok=True)
        # RUN-LEVEL PROVENANCE. Every npz records its structure, seed and sample but nothing about
        # WHICH MODEL produced the PAE. Exporting half a dataset, then resuming into the same
        # directory with a different checkpoint, yields valid files carrying two models' PAE and
        # nothing to detect it. So the identity is written once and checked on reuse. Caught in
        # review.
        _prov = {"ckpt": os.path.abspath(a.ckpt) if a.ckpt else "",
                 "model_name": a.model_name, "fold": os.path.abspath(a.fold),
                 "pool": os.path.abspath(a.pool) if a.pool else "",
                 "seed_base": a.seed_base, "budget": a.budget,
                 "seed_manifest": os.path.abspath(a.seed_manifest) if a.seed_manifest else "",
                 "cutoff": a.dump_pae_cutoff, "nshards": a.nshards,
                 "restypes": os.path.abspath(a.dump_pae_restypes)}
        _pf = os.path.join(a.dump_pae, "_provenance.json")
        if os.path.exists(_pf):
            try:
                _old = json.load(open(_pf))
            except (ValueError, OSError) as _e:
                raise SystemExit(f"STOP: {_pf} is unreadable ({type(_e).__name__}: {_e}). With "
                                 f"the atomic write below this should be impossible; an "
                                 f"unparseable provenance means the directory is being written "
                                 f"by something else.")
            _diff = {k for k in set(_old) | set(_prov) if _old.get(k) != _prov.get(k)}
            _diff -= {"nshards"}          # sharding is a layout choice, not a model change
            if _diff:
                raise SystemExit(
                    f"STOP: {a.dump_pae} was exported under different settings and resuming into "
                    f"it would mix models in one dataset:\n    "
                    + "\n    ".join(f"{k}: existing {_old.get(k)!r} vs now {_prov.get(k)!r}"
                                     for k in sorted(_diff))
                    + "\n  Export to a new directory, or delete that one deliberately.")
        else:
            # ATOMIC, because all shards start within milliseconds and this path is racy three
            # ways: two shards can both find the file absent and both write it, and a third can
            # read it mid-write and fail to parse. A unique temp name plus os.replace makes every
            # read see either no file or a complete one, and makes concurrent writers idempotent
            # -- they are in the same run, so their content is identical. Caught in review.
            _tmp = f"{_pf}.{os.getpid()}.tmp"
            with open(_tmp, "w") as _fh:
                json.dump(_prov, _fh, indent=1)
            os.replace(_tmp, _pf)

    if a.rows_in:
        merge_rows(a)
        return

    import torch
    import phase_j_rescore_cache as RC
    import phase_j_build_cache as BC

    pairs_by_pdb, unresolved = interface_chain_pairs(a.pool, a.roles)
    refs_by_pdb = pool_ref_pairs(a.pool)
    n_ost, n_static, n_differ, differ_pdbs = 0, 0, 0, collections.Counter()
    n_chain_gone, chain_gone = 0, []
    fallback_poses = []          # poses scored WHOLE because their crop was undefinable
    unmapped = []
    if unresolved:
        raise SystemExit(f"STOP: {len(unresolved)} pool interface(s) cannot be mapped to model "
                         f"chains via {a.roles}: {unresolved[:6]}. The metric would silently cover "
                         f"a subset.")
    want_ifaces = {i for v in pairs_by_pdb.values() for i, _x, _y in v}
    print(f"pool: {len(want_ifaces)} interface(s) over {len(pairs_by_pdb)} structure(s)")

    # join 3, read once
    dockq, stored_iptm = {}, {}
    with open(a.results) as fh:
        for r in csv.DictReader(fh):
            try:
                k = (r["iface"], int(r["seed"]), int(r["sample"]))
                dockq[k] = float(r["dockq"]); stored_iptm[k] = float(r["iptm"])
            except (TypeError, ValueError):
                pass
    print(f"results.csv: {len(dockq)} scored (iface, seed, sample) row(s)")

    # EVERY INTENDED UNIT, AND A MISSING TRUNK IS FATAL. This appended only the trunks that
    # happened to exist, so a "100-seed" metric could be computed from one seed and still print
    # "budget 100" -- review round 9 reproduced exactly that. The budget is a CLAIM about coverage,
    # so it is enforced rather than described.
    # PER ROOT, THROUGH cache_dirs. --fold is a comma-separated LIST, so os.path.join(a.fold, ...)
    # builds one bogus path with the subdirectory glued to the last root ("A,B/trunks15") and every
    # unit then reads as missing -- which is how a set whose caches are present under both roots
    # stopped with "20 of 20 intended unit(s) have no trunk". The resolver is asked rather than the
    # answer re-derived, for the same reason the guard above asks it.
    _troots, _tsub, _, _ = _PKT.cache_dirs(a.fold, a.labels, a.cache_suffix)
    units, missing_trunk, n_intended = [], [], 0
    for pdb in sorted(pairs_by_pdb):
        for sd_ in intended_seeds(a, pdb):
            n_intended += 1
            # FIRST ROOT THAT CARRIES IT, and a unit present under two roots is an error rather
            # than a silent first-wins: two roots offering the same unit means two different
            # caches could be scored under one label.
            _hits = [os.path.join(r, _tsub, pdb, f"free_{sd_}.npz") for r in _troots
                     if os.path.exists(os.path.join(r, _tsub, pdb, f"free_{sd_}.npz"))]
            _hits = list(dict.fromkeys(os.path.realpath(h) for h in _hits))
            if len(_hits) > 1:
                raise SystemExit(
                    f"STOP: {pdb}/free_{sd_} resolves to {len(_hits)} distinct trunks across the "
                    f"--fold roots: {_hits}. One unit must come from one cache; name the single "
                    f"root that carries it.")
            (units if _hits else missing_trunk).append(
                (pdb, sd_, _hits[0]) if _hits else f"{pdb}/free_{sd_}")
    if missing_trunk and not a.allow_partial:
        raise SystemExit(
            f"STOP: {len(missing_trunk)} of {n_intended} intended unit(s) have no "
            f"trunk under {[os.path.join(r, _tsub) for r in _troots]}, "
            f"e.g. {missing_trunk[:5]}.\n  "
            + (f"Under --mixed-budget every structure must still carry EVERY seed its manifest "
               f"keeps for it; a manifest listing a seed with no trunk is the manifest being "
               f"wrong about the fold, not a depth to be rounded down silently. Rebuild it from "
               f"the trunks on disk (run_logging/build_train_seed_manifest.py), "
               if getattr(a, "mixed_budget", False) else
               f"A metric labelled 'budget {a.budget}' must cover {a.budget} seeds for every "
               f"structure. Lower --budget, ")
            + f"or pass --allow-partial to report a number that does NOT mean what its label "
              f"says."
            + ("\n  THE WHOLE TRAINING FOLD IS NOT UNIFORM: 459 of the 853 structures in "
               "training/combined/pool.csv have 15 trunks and 394 have exactly one, so no single "
               "--budget covers it. Scoring all of it takes --mixed-budget with the per-structure "
               "manifest (run_logging/build_train_seed_manifest.py), not a lower uniform budget."
               if "training/fold" in a.fold and not getattr(a, "mixed_budget", False) else ""))
    if a.limit_units:
        if not a.allow_partial:
            raise SystemExit("STOP: --limit-units subsets the data, so the metric would not be the "
                             "metric. Pass --allow-partial to acknowledge that explicitly.")
        units = units[:a.limit_units]
    if a.nshards > 1:
        if not a.rows_out:
            raise SystemExit("STOP: --nshards without --rows-out would compute a metric from a "
                             "slice and label it with the full budget. A shard writes rows; the "
                             "metric is computed once, in --rows-in mode, over their union.")
        # STRIDED, not contiguous. units are ordered by structure, and structure sizes vary 2-3x, so
        # contiguous blocks would hand one shard the large complexes. A stride interleaves them.
        units = units[a.shard::a.nshards]
        print(f"shard {a.shard} of {a.nshards}: {len(units)} unit(s)")
    # n_intended, NOT structures x budget: under --mixed-budget the intended unit count is the SUM
    # of the per-structure depths (7,279 for the training pool, not 853 x 15 = 12,795), and
    # printing the product made a complete mixed pass look like it had lost 43% of its units.
    print(f"units: {len(units)} of {n_intended} intended "
          + (f"({len(pairs_by_pdb)} structures, MIXED depth, deepest {a.budget} seeds)"
             if getattr(a, "mixed_budget", False)
             else f"({len(pairs_by_pdb)} structures x {a.budget} seeds)")
          + ("  [PARTIAL -- --allow-partial]" if a.allow_partial else ""))

    # THE MODEL IS LOADED LAST, after everything that can be checked from the filesystem has
    # been. Enumerating units after the build meant a coverage failure cost a 40 s model load and
    # needed a free GPU to even observe, which is also why it could not be tested without one.
    if os.environ.get("LAYERNORM_TYPE") != "openfold":
        raise SystemExit("STOP: set LAYERNORM_TYPE=openfold (without it coordinates are NaN)")
    dev = torch.device("cuda")
    model, configs = RC.build_model(a.ckpt_dir, a.model_name, dev)
    # INSTALLED BEFORE THE CHECKPOINT IS LOADED, because a head trained with --frame-direction
    # carries frame_dir_proj.weight and the guard below refuses any tensor the model does not
    # have. That refusal is the right behaviour -- scoring a trained head with the pathway absent
    # would measure a different function than the one trained -- so this flag is how the trainer
    # keeps the two in step, and phase_k_train passes it automatically.
    # ACTIVATION CHECKPOINTING OFF BEFORE ANY PATHWAY IS INSTALLED.
    #
    # Scoring runs entirely under torch.no_grad(), so checkpointing buys nothing here -- there is
    # no backward to recompute activations for. It was left at Protenix's config default of 1,
    # which was harmless until per-block orientation arrived: those copies read
    # pose_direction's direction cache, which the outer forward clears after the stack, so a
    # recomputed block would find it missing or holding a LATER sample's geometry.
    # pose_perblock.install refuses that combination, and the refusal fired here first -- run
    # 2g65a6 trained epoch 1 and then died because all three eval shards raised
    # "per-block orientation needs blocks_per_ckpt off, got 1". The trainer passes
    # --blocks-per-ckpt to itself but not to the evaluator, and the evaluator never set it at all.
    #
    # Set unconditionally rather than only for the orientation arms: under no_grad it is the
    # right value for every arm, and a conditional would leave the same trap for the next
    # pathway that caches per-sample state.
    model.confidence_head.pairformer_stack.blocks_per_ckpt = None

    # SAME REASON, SAME PLACE, and the refusals are the trainer's refusals verbatim so that a
    # combination which is a hard stop when training is a hard stop when scoring too. A pathway
    # whose evaluator is more permissive than its trainer is how a number gets reported for an
    # architecture that was never trained.
    #
    # AND BEFORE pose_direction, BECAUSE THAT IS THE TRAINER'S ORDER (phase_k_train.py:1820 then
    # :1826). This block was first written after pose_direction and pose_perblock, which inverted
    # the memory_efficient_forward nesting between the two processes whenever --frame-direction was
    # also set: both modules wrap that method, so whichever installs second is the outer wrapper,
    # and train and eval would have disagreed about which one that is. pose_direction does not
    # touch _prep_blocks, so the inversion is probably numerically harmless -- "probably" is the
    # reason to match the order rather than reason about it. NOTE --pose-inblock with
    # --frame-direction is still an UNEXERCISED combination in both processes.
    if a.pose_inblock:
        if a.pose_perblock:
            raise SystemExit(
                "STOP: --pose-inblock with --pose-perblock. Both replace "
                "pairformer_stack._prep_blocks, so one of the two injections is silently dropped "
                "depending on install order. The trainer refuses this combination; so does this.")
        import pose_inblock
        _pib_blk = a.pose_inblock_block
        if _pib_blk < 0:
            _pib_blk = len(model.confidence_head.pairformer_stack.blocks) - 1
        pose_inblock.install(model, block_index=_pib_blk, pae_inject=a.pose_inblock_pae)
    elif a.pose_inblock_pae:
        raise SystemExit("STOP: --pose-inblock-pae without --pose-inblock. The readout injection "
                         "reads the pose geometry the in-block wrapper stashes, so on its own it "
                         "would never fire and the flag would be a silent no-op.")
    if a.frame_direction:
        import pose_direction
        pose_direction.install(model)
    # SAME REASON, SAME PLACE: a head trained with --pose-perblock carries pose_perblock_proj
    # tensors the stock model does not, and the guard below refuses any tensor the model lacks.
    # THE AXES, RESOLVED ONCE AT PARSE TIME (_PAX.normalise) exactly as the trainer resolves them,
    # so the two processes cannot disagree about what a flag means. init is NOT passed: every head
    # tensor is overwritten from the checkpoint below, and the tensor names follow the terms.
    if _POSE_BLK is not None:
        import pose_perblock
        pose_perblock.install(model, terms=_POSE_BLK["terms"],
                              weights=_POSE_BLK["weights"])
    # LAST, AND IN THE TRAINER'S ORDER (phase_k_train.py:2212): pose_readout.install refuses
    # unless a stack injection has already published the geometry it reads. copy_distance is NOT
    # forwarded and must not be: every head tensor comes from the checkpoint a few lines below, so
    # the initialisation is overwritten and only the SITE (prenorm) changes what is scored.
    if _POSE_RD is not None:
        import pose_readout
        pose_readout.install(model, sites=_POSE_RD["sites"], terms=_POSE_RD["terms"])
    # AFTER ALL THREE, AND IN THE TRAINER'S ORDER (phase_k_train.py:2313). pose_mlp reads the
    # geometry the other modules publish and injects at their sites, so it installs last; its
    # install() names any missing prerequisite rather than scoring a branch with fewer sites than
    # the checkpoint was trained with. hidden_dim is NOT a flag: it is fixed in pose_mlp, so the
    # trainer and the evaluator cannot disagree about it unless the module itself changes between
    # them. The guard below compares KEY SETS, not shapes -- a changed width would still fail, but
    # on the parameter copy raising rather than on the guard, so the module constant is what keeps
    # this honest.
    if a.pose_mlp:
        import pose_mlp
        pose_mlp.install(model)
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu")
        have = dict(model.named_parameters())
        # BOTH DIRECTIONS, OR THE ARCHITECTURE CAN DIFFER SILENTLY.
        #
        # This used to check only that every checkpoint key exists in the model. The other
        # direction was unchecked, so a head whose confidence_head has MORE trainable tensors than
        # the checkpoint loaded cleanly and left the extras at their initial values -- and because
        # both pose pathways are zero-init, "initial" means zero, i.e. the pathway silently
        # absent. Review reproduced a TIED pathway-A checkpoint, which holds one projection,
        # loading into an UNTIED model, which wants three, leaving two at zero and the run
        # reporting a number for an architecture it was not given.
        #
        # The checkpoint is written as exactly the trainable head tensors, so set equality against
        # the model's own head parameters is the right test and needs no extra metadata.
        prefixes = [n for n, _m in model.named_modules() if n.endswith("confidence_head")]
        if not prefixes:
            raise SystemExit("STOP: the model has no module named *confidence_head, so the head "
                             "parameter set cannot be established to check the checkpoint "
                             "against.")
        head_names = {n for n in have
                      if any(n == pr or n.startswith(pr + ".") for pr in prefixes)}
        extra = sorted(set(sd) - set(have))
        absent = sorted(head_names - set(sd))
        if extra or absent:
            raise SystemExit(
                f"STOP: {a.ckpt} does not match this model's head.\n"
                + (f"  {len(extra)} checkpoint tensor(s) the model does not have, e.g. "
                   f"{extra[:4]}\n" if extra else "")
                + (f"  {len(absent)} head tensor(s) the checkpoint does not supply, e.g. "
                   f"{absent[:4]}\n" if absent else "")
                + f"  The head has {len(head_names)} trainable tensor(s); the checkpoint has "
                  f"{len(sd)}.\n"
                  f"  Pass the same pathway flags the run trained with -- --frame-direction, "
                  f"--pose-perblock, --pose-perblock-tied, --pose-perblock-share, "
                  f"--pose-inblock, --pose-inblock-pae, --pose-readout -- or the "
                  f"pathway is scored as though it were absent. NOTE "
                  f"--pose-perblock-share and --pose-readout-prenorm add NO tensors, so this "
                  f"guard cannot catch their absence: the load succeeds and the score is simply "
                  f"wrong.")
        with torch.no_grad():
            for k, v in sd.items():
                have[k].data.copy_(v.to(have[k].device))
        print(f"loaded {len(sd)} head tensor(s) from {a.ckpt}, exact match against "
              f"{len(head_names)} head parameter(s)")
    else:
        # AND WHETHER IT IS REALLY THE SHIPPED HEAD. This line said "using the SHIPPED head"
        # while three pose-injection pathways had just been installed above it and printed their
        # own cheerful confirmations; the log read as a shipped pass. The startup guard makes the
        # second branch unreachable without --shipped-with-pathways, and it is printed anyway so
        # that the log of an ablation can never be mistaken for the log of the baseline.
        _inst = getattr(a, "arch_installed", [])
        if _inst:
            print(f"using the shipped WEIGHTS through {len(_inst)} INSTALLED pathway(s) "
                  f"({' '.join(_inst)}) -- an ablation (--shipped-with-pathways), NOT the "
                  f"shipped baseline")
        else:
            print("using the SHIPPED head (no --ckpt), with no pathway installed")

    # THE POSE->SAMPLE JOIN IS CACHEABLE, and it is the only part of this loop that is. It is a
    # function of the trunk's own coordinates and the pose cifs on disk, so for a fixed validation
    # set it returns the same answer every epoch -- 3.6 min per shard, fifteen times over, for a
    # constant. The key carries the trunk's size and mtime so a refold or a rebuild invalidates it
    # rather than silently reusing a mapping to superseded poses, which is the exact failure
    # resolve_seed_dir was written to prevent.
    join_cache, join_hits, join_new = {}, 0, 0
    _alt_root = {}               # pdb -> the other fold root its poses were found under, printed once
    # ONE FILE PER SHARD. The sharded driver passes --extra to EVERY shard, so a single path would
    # have three processes writing one json and the last writer would win with a third of the
    # entries -- or catch a half-written file mid-read. Each shard owns its own, keyed by index.
    if a.join_cache and a.nshards > 1:
        _st, _ext = os.path.splitext(a.join_cache)
        a.join_cache = f"{_st}_shard{a.shard}{_ext or '.json'}"
    if a.join_cache and os.path.exists(a.join_cache):
        try:
            join_cache = json.load(open(a.join_cache))
            print(f"join cache: {len(join_cache)} entry(ies) from {a.join_cache}")
        except Exception as e:
            print(f"join cache: ignoring {a.join_cache} ({type(e).__name__}: {e})")
            join_cache = {}

    _extra_specs = (tuple(x.strip() for x in a.extra_poses.split(",") if x.strip())
                    if a.extra_poses else BC.EXTRA_SPECS)
    _extra_tag = ",".join(_extra_specs)
    print(f"EXTRA POSE STORES: {_extra_tag or '<none>'} "
          f"({'--extra-poses' if a.extra_poses else 'phase_j default EXTRA_SPECS'})", flush=True)

    def _join_key(pdb, sd_, tp):
        st = os.stat(tp)
        # THE POSE SET IS PART OF THE KEY. Without it a --join-cache written by a 15-pose pass is
        # reused verbatim by a 30-pose one: the cached entry returns its 15 sample ids, the extra
        # stores are never consulted, and the pass quietly evaluates half the grid while reporting
        # success. The join itself depends on which stores were searched, so the key must too.
        return f"{pdb}/{sd_}|{st.st_size}|{int(st.st_mtime)}|{_extra_tag}"

    # PREFETCH READS BYTES, NOT TENSORS. The thread only pulls the npz off disk into the page cache;
    # load_unit still does the numpy-to-device work on the main thread, so no CUDA call is made from
    # a second thread and the device tensors are built in exactly the order they were before.
    _pf_pool = None
    if a.prefetch:
        from concurrent.futures import ThreadPoolExecutor
        _pf_pool = ThreadPoolExecutor(max_workers=1)

        def _warm(path):
            try:
                with open(path, "rb", buffering=0) as fh:
                    while fh.read(8 << 20):
                        pass
            except OSError:
                pass
        print("prefetch: one background reader warming the next trunk")
    _pf_future = None

    rows, selfchk, n_nosample = [], [], 0
    pae_loss_rows = []           # (pdb, seed, sample, pae_loss) when --pae-loss is on
    # THE CONTEXT IS BUILT ONCE PER PROCESS. It constructs a ProtenixLoss, stubs the three terms
    # the arms do not train, and installs the scored-chain-pair mask hook -- all of which must
    # happen before the first unit, not per unit.
    _PAE_CTX = None
    if a.pae_loss:
        if not a.pair_iptm_only:
            raise SystemExit("STOP: --pae-loss needs --pair-iptm-only; the full confidence() path "
                            "discards the 64-bin logits before this could read them.")
        # THE MASK COMES FROM --pool AND --roles, the pass's OWN pool. The trainer calls these
        # --pae-scored-pairs and --pae-scored-roles and the first version of this block asked for
        # those names here, which do not exist in this file -- so the mask would have come from a
        # missing attribute. They are the same two tables: the pool names the scored interfaces by
        # reference chain and roles maps reference chain to model chain. Using --pool also makes
        # the masked pairs exactly the interfaces this pass reports DockQ for, which is the
        # property that makes the two numbers describe the same thing.
        if not a.pool or not a.roles:
            raise SystemExit("STOP: --pae-loss needs --pool and --roles to build the scored "
                            "chain-pair mask. Unmasked, the loss would average every chain pair "
                            "including the intra-chain blocks, which is not the quantity the "
                            "training curve plots.")
        _pl_labels = a.pae_loss_labels or os.path.join(a.fold, a.label_subdir)
        if not os.path.isdir(_pl_labels):
            raise SystemExit(f"STOP: --pae-loss found no label root at {_pl_labels}.")
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                        "..", "run_logging"))
        import pae_eval_loss as _PEL
        _PAE_CTX = _PEL.PaeLossCtx(configs, a.pool, a.roles, _pl_labels, torch,
                                   split_accept=0.23)
        print(f"PAE LOSS IN THIS PASS: labels {_pl_labels}, mask from {a.pool} + {a.roles}, "
              f"written to {a.pae_loss_out or (a.rows_out + '.pae.csv')}", flush=True)
    _CROPPOOL = {}
    if a.crop_pool:
        if not os.path.isdir(a.crop_pool):
            raise SystemExit(f"STOP: --crop-pool {a.crop_pool} is not a directory.")
        # ONE FILE PER STRUCTURE, N masks of possibly DIFFERENT lengths -- a pool can mix rungs,
        # because a structure that found no passing crop at 256 escalates. So the masks are a
        # list of index arrays, not one rectangular block. Same reader as the trainer's.
        for _f in sorted(os.listdir(a.crop_pool)):
            if not _f.endswith(".npz"):
                continue
            _z = np.load(os.path.join(a.crop_pool, _f), allow_pickle=True)
            _ks = sorted((k for k in _z.files if k.startswith("c") and k[1:].isdigit()),
                         key=lambda k: int(k[1:]))
            _rows = [np.asarray(r, dtype=np.int64) for k in _ks for r in _z[k]]
            if _rows:
                _CROPPOOL[_f[:-4]] = _rows
        if not _CROPPOOL:
            raise SystemExit(f"STOP: --crop-pool {a.crop_pool} produced no masks.")
        _nn = [len(v) for v in _CROPPOOL.values()]
        print(f"CROP POOL: {len(_CROPPOOL)} structure(s) from {a.crop_pool}, "
              f"{min(_nn)}..{max(_nn)} crop(s) each, using index {a.crop_index} for all of them "
              f"-- a PROXY, not comparable with any uncropped number")

    # _CROPTOK AND --crop-tokens ARE GONE, and so are --crop-margin and
    # --crop-predicted-margin (all three deleted 2026-11-13). The only crop rule left is the
    # pair-anchor pool, and this evaluator applies it ITSELF when --crop-pool is given -- see the
    # branch below -- reading the pool's token list and slicing with BC.slice_cached_unit. With
    # no --crop-pool every unit is scored uncropped, which is what every pass before this flag
    # did and what every number reported against shipped still is.
    _n_cropped = _n_nocrop = _tok_full = _tok_kept = 0
    _labels_root = a.labels or os.path.join(a.fold, a.label_subdir)
    if a.pose_split_check:
        print("POSE-SPLIT CHECK: one pose per forward pass, NO crop. These scores must reproduce "
              "the batched path exactly, or every per-pose crop number is measuring the split.")
    _crop_sizes = {}          # pdb -> [kept tokens per pose], the premise of the per-pose mode
    for n, (pdb, sd_, tp) in enumerate(units, 1):
        if _pf_pool is not None:
            if _pf_future is not None:
                _pf_future.result()          # this unit's bytes; started one iteration ago
            if n < len(units):
                _pf_future = _pf_pool.submit(_warm, units[n][2])
        _perpose = []
        _fallback_pi = set()     # cached pose indices; translated to sample ids after the join
        # THE JOIN NEEDS THE UNCROPPED COORDINATES. BC.resolve_seed_dir matches ci_coordinate
        # against the pose cifs by coordinate IDENTITY, so handing it a cropped array would break
        # the one join in this file that is not a (pdb, seed, sample) guess -- and silently, since
        # a failed join just drops the unit. The crop applies to what the HEAD consumes; px stays
        # whole. This also keeps every existing join cache valid, because the join is unchanged.
        _px_full = None
        # --crop-tokens AND --crop-margin WERE HERE and went with their flags: the first read a
        # mask whose builder no longer exists, the second derived its window from
        # label_coordinate so nothing it produced was a deployment number. --crop-pool is the one
        # rule left, and this is the evaluator's half of it.
        if a.crop_pool:
            # A MISSING POOL ENTRY IS FATAL, never a quiet fall-through to the whole structure:
            # a pass where some units were cropped and some were not would still write a complete
            # metric and name itself after the crop. Same refusal the trainer makes.
            _rows = _CROPPOOL.get(pdb)
            if _rows is None:
                raise SystemExit(f"STOP: --crop-pool has no entry for {pdb}. The pool holds "
                                 f"{len(_CROPPOOL)} structure(s); this pool needs {pdb} too.")
            if a.crop_index >= len(_rows) or a.crop_index < 0:
                raise SystemExit(f"STOP: --crop-index {a.crop_index} but {pdb} has "
                                 f"{len(_rows)} crop(s).")
            _zc = np.load(tp)
            _px_full = np.asarray(_zc["ci_coordinate"])
            _ntok = int(np.asarray(_zc["ci_feat_asym_id"]).reshape(-1).shape[0])
            _idx = _rows[a.crop_index]
            if _idx.size and int(_idx.max()) >= _ntok:
                raise SystemExit(f"STOP: {pdb} crop {a.crop_index} indexes token "
                                 f"{int(_idx.max())} but its cached trunk has {_ntok}. The pool "
                                 f"was built against a different cache and slicing with it would "
                                 f"scramble the structure.")
            _kt = np.zeros(_ntok, dtype=bool)
            _kt[_idx] = True
            # THE LABEL NPZ IS STILL NEEDED, and that is bookkeeping rather than supervision:
            # slice_cached_unit re-indexes the unit's cached label arrays alongside the features.
            # The CROP itself comes from the pool and reads no ground truth.
            _lp = os.path.join(_labels_root, pdb, f"free_{sd_}.npz")
            if not os.path.exists(_lp):
                raise SystemExit(f"STOP: --crop-pool needs the label npz to slice the unit's "
                                 f"arrays and {_lp} does not exist.")
            _lab = np.load(_lp, allow_pickle=True)
            _a2t = np.asarray(_zc["ci_feat_atom_to_token_idx"]).reshape(-1)
            _inr = (_a2t >= 0) & (_a2t < _ntok)
            _ka = np.zeros(_a2t.shape[0], dtype=bool)
            _ka[_inr] = _kt[_a2t[_inr]]
            feat, s_in, s_tr, z, x, nc = BC.slice_cached_unit(_zc, _lab, _kt, _ka, dev, torch)[:6]
            _n_cropped += 1
            _tok_full += int(_kt.shape[0]); _tok_kept += int(_kt.sum())
        elif a.pose_split_check:
            # ONE SLICE PER POSE, WITH NOTHING CROPPED. --crop-predicted-margin was deleted
            # 2026-11-13 along with --crop-tokens and --crop-margin, leaving --crop-pool (applied
            # by the TRAINER) as the only crop rule; the evaluator is uncropped. What survives
            # here is the pose SPLIT, which was the control that made the cropped numbers
            # readable and is still the way to check that splitting a unit per pose changes
            # nothing on its own.
            _zc = np.load(tp)
            _px_full = np.asarray(_zc["ci_coordinate"])
            _perpose = []
            # LOADED ONCE: all five slices are identical here, and re-reading the unit per pose
            # put five copies of a 333 MB npz on the device at once for no change in the result.
            _u6_shared = RC.load_unit(tp, dev)[:6]
            for _pi in range(_px_full.shape[0]):
                _perpose.append((_pi, _u6_shared))
            feat = _perpose[0][1][0]
        else:
            feat, s_in, s_tr, z, x, nc = RC.load_unit(tp, dev)
        if a.frame_direction and not _perpose:
            # DERIVED FROM THE TRUNK, not read from a label npz. An earlier version read
            # lf_frame_atom_index and lf_pae_rep_atom_mask from the labels beside the trunk and
            # hard-stopped when they were absent -- which made --frame-direction unscorable on
            # validation/fold, where there are 53 trunks and no labels, i.e. on the only data the
            # measurement means anything. pose_direction.derive_frames reconstructs both from
            # atom_to_token_idx and atom_to_tokatom_idx, which load_unit already returns, and that
            # reconstruction was verified EXACT against the label npz on all 500 training
            # structures with zero mismatches.
            _fai, _pae = pose_direction.derive_frames(feat)
            pose_direction.set_unit(_fai, feat["has_frame"], _pae, pdb=pdb)
        _pl_fn = _PAE_CTX.unit_fn(pdb, sd_, BC) if _PAE_CTX is not None else None
        # THE PER-UNIT PAE-LOSS CLOSURE. Built here rather than inside pair_iptm_only because
        # it needs `ks` -- the coordinate-identity pose->sample join -- which is resolved below,
        # per unit. _pl_fn is therefore installed AFTER the join for the per-pose path and before
        # the single call for the unit path; see the two call sites.
        _CONF = ((lambda *_a, **_k: RC.pair_iptm_only(*_a, want_pae=a.dump_pae,
                                                      want_mean=a.pool_mean, **_k))
                 if a.pair_iptm_only else RC.confidence)
        if _perpose:
            summ = []
            for _pi, (_f, _si, _st, _z, _x, _nc) in _perpose:
                if a.frame_direction:
                    # PER POSE, because each pose carries its own crop and therefore its own token
                    # numbering. Setting this once per unit would point pose 3's frames at pose
                    # 0's residues.
                    _fai, _pd = pose_direction.derive_frames(_f)
                    pose_direction.set_unit(_fai, _f["has_frame"], _pd, pdb=pdb)
                _s = _CONF(model, configs, _f, _si, _st, _z, _x[_pi:_pi + 1], _nc,
                           **({"pae_loss_fn": _pl_fn} if _pl_fn is not None else {}))
                _s = _s if isinstance(_s, (list, tuple)) else [_s]
                if len(_s) != 1:
                    raise SystemExit(f"STOP: scoring one pose returned {len(_s)} summaries. The "
                                     f"pose dimension is not what drives the output, so slicing "
                                     f"it would silently mis-pair scores with poses.")
                summ.append(_s[0])
        else:
            # THE UNIT IS NAMED WHEN THIS RAISES. A confidence-head failure 2,000 units into a
            # 2,185-unit shard printed a bare torch device error and no pdb, so the only way to
            # find the structure was to reconstruct the strided unit order by hand -- after an
            # hour of GPU had already been spent and discarded. The traceback is re-raised
            # unchanged; this only adds the one fact it was missing.
            try:
                summ = _CONF(model, configs, feat, s_in, s_tr, z, x, nc,
                             **({"pae_loss_fn": _pl_fn} if _pl_fn is not None else {}))
            except Exception as _e_conf:
                _nt = (int(feat["asym_id"].shape[-1])
                       if hasattr(feat.get("asym_id"), "shape") else "?")
                _dev = {k: str(getattr(feat.get(k), "device", "n/a"))
                        for k in ("asym_id", "has_frame", "atom_to_token_idx", "is_ligand")}
                print(f"  CONFIDENCE HEAD FAILED on {pdb}/free_{sd_}: {type(_e_conf).__name__}: "
                      f"{_e_conf}\n    tokens={_nt}  feat devices={_dev}  "
                      f"x.device={getattr(x, 'device', 'n/a')}", flush=True)
                raise
            summ = summ if isinstance(summ, (list, tuple)) else [summ]
        # join 2: candidate -> sample, by coordinate identity. The pose DIRECTORY is still resolved
        # by the trunk, because a refold leaves two finished directories for one seed and neither
        # filesystem order nor poses/index.tsv says which run wrote this trunk.
        #
        # AND THE DIRECTORY IS NO LONGER THE WHOLE UNIT. A 15-candidate cache (--cache-suffix 15)
        # holds samples 0-4 from that directory plus 100..109 from the REGENERATED batches under
        # poses_extra/ and poses_extra2/, so matching against one directory joined zero of 20
        # units. BC.resolve_unit_candidates matches against the directory AND the batches under the
        # one contract -- equal counts, each cached candidate within 0.01 A of exactly one file and
        # beyond 0.5 A of every other, 1:1, refuse otherwise -- and resolves a 5-candidate cache to
        # the same directory and the same sample ids it always did, because the counts decide which
        # candidate set can match at all.
        px = (_px_full if _px_full is not None else
              (x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)))
        _jk = _join_key(pdb, sd_, tp) if a.join_cache else None
        try:
            if _jk is not None and _jk in join_cache:
                unit_dir, ks = join_cache[_jk][0], list(join_cache[_jk][1])
                join_hits += 1
            else:
                _proots = pose_search_roots(a.fold, tp)
                if len(_proots) > 1 and pdb not in _alt_root:
                    _alt_root[pdb] = _proots[1]
                    print(f"  {pdb}: cache is a symlink into {_proots[1]}; its pose directory and "
                          f"regenerated batches are searched there as well as under {a.fold}")
                unit_dir, ks = BC.resolve_unit_candidates(a.fold, pdb, sd_, px, 0.01, 0.5,
                                                          extras=_extra_specs,
                                                          roots=_proots[1:])
                if _jk is not None:
                    join_cache[_jk] = [unit_dir, [int(v) for v in ks]]
                    join_new += 1
        except Exception as e:
            n_nosample += 1
            if n_nosample <= 5:
                print(f"  {pdb}/{sd_}: cannot join poses to samples ({type(e).__name__}: "
                      f"{str(e)[:90]})")
            continue
        # THE JOIN IS ONTO THE WHOLE UNIT, ALWAYS. A join that returned fewer sample ids than the
        # unit has candidates would mean some candidate was scored and then dropped from the
        # output without anything saying so -- the partial join this file refuses on principle.
        # match_candidates cannot return a short vector; this asserts it at the one place that
        # would be harmed, because `ks` is what every row, dump and loss below is keyed by.
        if len(ks) != px.shape[0] or len(summ) != len(ks):
            raise SystemExit(f"STOP: {pdb}/{sd_}: {px.shape[0]} cached candidate(s), "
                             f"{len(summ)} score(s) and {len(ks)} joined sample id(s). The rows "
                             f"below pair summ[i] with ks[i], so these three must agree.")
        # WHICH asym_id VECTOR produced each pose's matrix. Under per-pose cropping every pose
        # has its own, so one per-unit vector would remap the wrong chains.
        _asym_for = ((lambda _i: _perpose[_i][1][0]["asym_id"]) if _perpose
                     else (lambda _i: feat["asym_id"]))
        if _fallback_pi:
            # AFTER THE JOIN, NOT BEFORE. rows are keyed by the joined sample id ks[i]; the
            # fallback was detected at crop time, where only the cached pose index exists. Writing
            # the pose index meant the sidecar could not be matched to a row without redoing the
            # coordinate join -- which is the whole reason the join cache exists.
            for _pi in sorted(_fallback_pi):
                if _pi < len(ks):
                    fallback_poses.append((pdb, int(sd_), int(ks[_pi])))
        # THE PAE LOSS RIDES THE SAME CANONICAL JOIN as the dump: `ks` comes from
        # BC.resolve_seed_dir, which matches poses to samples BY COORDINATE IDENTITY. The loss was
        # computed per POSE inside the forward (the join did not exist yet); this is where it
        # becomes a (pdb, seed, sample) fact. Under the per-pose path each summary carries the
        # whole dict, so the first one is read and the rest are the same object.
        if _PAE_CTX is not None and summ:
            _plz = summ[0].get("pae_loss_by_sample")
            if _plz:
                for _pi, _lv in _plz.items():
                    if _pi < len(ks):
                        pae_loss_rows.append((pdb, int(sd_), int(ks[_pi]), float(_lv)))
                    else:
                        _PAE_CTX.n_no_row += 1
        for i, s_i in enumerate(summ):
            # THE PAE DUMP RIDES THE CANONICAL JOIN. `ks` comes from BC.resolve_seed_dir, which
            # matches poses to samples BY COORDINATE IDENTITY -- the only join in this file that is
            # not a (pdb, seed, sample) guess. Writing the dump anywhere else would reintroduce
            # exactly the mismatch that made the ipTM join verification fail on 7zra_BC/7zra_AC.
            if a.dump_pae:
                # FATAL, NOT SKIPPED. want_pae=True always returns this key, which is exactly why
                # its absence means something changed underneath us -- and a pose silently missing
                # from the export while evaluation carries on is how a dataset ends up short
                # without anything saying so. Caught in review.
                if "token_pair_pae" not in s_i:
                    raise SystemExit(f"STOP: {pdb}/{sd_}: --dump-pae is on but the confidence "
                                     f"path returned no token_pair_pae.")
                _tp = s_i["token_pair_pae"]
                _tp = _tp.detach().cpu().numpy() if hasattr(_tp, "detach") else np.asarray(_tp)
                _tp = _tp[0] if _tp.ndim == 3 else _tp
                _pae_accumulate(a, pdb, _tp, f"s{a.shard}")
                _dump_pose(a, pdb, int(sd_), int(ks[i]), _tp, feat, px, i)
            cpi = s_i["chain_pair_iptm"]
            cpi = cpi.detach().cpu().numpy() if hasattr(cpi, "detach") else np.asarray(cpi)
            cpi = cpi[0] if cpi.ndim == 3 else cpi
            cim = None
            if a.pool_mean:
                if "chain_pair_itm_mean" not in s_i:
                    raise SystemExit("STOP: --pool-mean is on but the confidence path returned no "
                                     "chain_pair_itm_mean. Silently writing an empty column would "
                                     "look like 'mean pooling does nothing'.")
                cim = s_i["chain_pair_itm_mean"]
                cim = (cim.detach().cpu().numpy() if hasattr(cim, "detach")
                       else np.asarray(cim))
                cim = cim[0] if cim.ndim == 3 else cim
            k = int(ks[i])
            # JOIN 1, PER POSE. OST's own chain mapping for THIS pose, falling back to the static
            # chain_roles table only when it cannot be read -- and counting both, so the output says
            # how much of the metric rests on which.
            pose_pairs, why = ost_chain_pairs(unit_dir, pdb, k, refs_by_pdb[pdb])
            if pose_pairs is None:
                # NO SILENT FALLBACK. chain_roles has been measured wrong for chemically identical
                # chains, and with --ckpt the self-check that would have caught it does not run, so
                # an unresolvable mapping is recorded and the run stops rather than scoring.
                n_static += 1
                unmapped.append(f"{pdb}/{sd_} sample {k}: {why}")
                if a.allow_roles_fallback:
                    pose_pairs = pairs_by_pdb[pdb]
                else:
                    continue
            else:
                n_ost += 1
                if pose_pairs != pairs_by_pdb[pdb]:
                    n_differ += 1
                    differ_pdbs[pdb] += 1
            # PROTENIX COMPACTS THE ASYM IDS before it builds chain_pair_iptm
            # (sample_confidence.py:508-512: when len(unique) != max+1 it remaps them to
            # 0..N-1). A crop that removes a WHOLE chain therefore shifts every row of that
            # matrix, and indexing it with the original ids reads a different chain pair --
            # silently, because the old `max(ai,aj) >= cpi.shape[0]` guard just dropped the
            # overflowing pair and scored the rest against the wrong partner. Rebuilding the
            # same mapping from the asym_id actually handed to the head is the fix; it is the
            # identity whenever nothing was dropped, so uncropped runs are unaffected.
            _cmap = _cpi_index(_asym_for(i))
            for iface, ai, aj in pose_pairs:
                mi, mj = _cmap.get(int(ai)), _cmap.get(int(aj))
                if mi is None or mj is None:
                    # AN EVALUATED CHAIN DID NOT SURVIVE THE CROP. There is no score for a pair
                    # whose chain is absent, and inventing one from a neighbouring row is the
                    # bug above. Recorded per pose and surfaced at the end.
                    n_chain_gone += 1
                    if len(chain_gone) < 20:
                        chain_gone.append(f"{pdb}/{sd_} sample {k}: {iface} needs asym "
                                          f"{ai},{aj}; crop kept {sorted(_cmap)}")
                    continue
                if max(mi, mj) >= cpi.shape[0]:
                    raise SystemExit(f"STOP: {pdb}/{sd_} sample {k}: remapped chain index "
                                     f"{mi},{mj} is outside a {cpi.shape[0]}-chain matrix. The "
                                     f"asym_id handed to the head and the matrix it returned "
                                     f"disagree.")
                # THE TWO MATRICES DO NOT SHARE AN INDEXING CONVENTION, and this is the one
                # place that reads both.
                #   cpi  comes from Protenix, which COMPACTS asym ids to 0..N-1
                #        (sample_confidence.py:508-512)            -> index with mi, mj
                #   cim  comes from our _chain_pair_itm_mean, which allocates max(id)+1 rows and
                #        writes at the ORIGINAL ids
                #        (phase_j_rescore_cache.py:155)            -> index with ai, aj
                # Using the compacted index on BOTH was the bug: with chains 0,2,3 surviving, the
                # MEAN for pair (0,2) read row 1, an all-zero row, and (0,3) read (0,2)'s value.
                # They agree whenever no chain is missing, which is why this never showed up
                # uncropped.
                v = float(cpi[mi, mj])
                vm = None
                if cim is not None:
                    if max(int(ai), int(aj)) >= cim.shape[0]:
                        raise SystemExit(
                            f"STOP: {pdb}/{sd_} sample {k}: original chain index {ai},{aj} is "
                            f"outside a {cim.shape[0]}-row MEAN matrix. That matrix is allocated "
                            f"at max(asym_id)+1, so this means the pair's chains are not in the "
                            f"asym_id the head was given.")
                    vm = float(cim[int(ai), int(aj)])
                key = (iface, sd_, k)
                rows.append((iface, sd_, k, v, dockq.get(key), vm))
                if key in stored_iptm:
                    # THE KEY, NOT JUST THE MAGNITUDE. Reporting "1014 rows disagree, max 0.2378"
                    # says a join is wrong and nothing about WHICH, so the next step is a 73-minute
                    # re-run to find out. Carrying the key costs nothing and makes the failure
                    # actionable: whether it is a handful of interfaces (join 1), a set of seeds
                    # (join 2) or scattered (join 3) is visible in the output itself.
                    selfchk.append((abs(v - stored_iptm[key]), iface, sd_, k,
                                    v, stored_iptm[key]))
        if n % 200 == 0:
            print(f"  ...{n}/{len(units)} units", flush=True)

    if _pf_pool is not None:
        if _pf_future is not None:
            _pf_future.result()
        _pf_pool.shutdown(wait=True)

    # WRITTEN ONLY ON A CLEAN PASS. The cache is a shortcut past resolve_seed_dir, which exists to
    # refuse an ambiguous pose directory; persisting entries from a pass that then failed to join
    # some unit would hand the next pass a half-built shortcut. So it is written after the
    # no-join check below, not here. The counters print either way.
    # THE LAST COMPLEX'S PARTIAL SUM. Without this flush the final pdb of every shard would have
    # no _paesum file and its pae_col_mean would be computed from fewer poses than it has -- the
    # same semantic error the accumulator exists to prevent, applied to one complex per shard.
    if a.dump_pae:
        _pae_flush(a, f"s{a.shard}")
        print(f"  PAE means: partial sums written as _paesum_s{a.shard}.npz "
              f"({a.nshards} shard(s)); run abag_rank/merge_pae_mean.py before building features")
    if a.join_cache:
        print(f"join cache: {join_hits} hit(s), {join_new} newly derived "
              f"({join_hits / max(1, join_hits + join_new) * 100:.0f}% reused)")

    if n_nosample:
        raise SystemExit(f"STOP: {n_nosample} unit(s) could not be joined to their sample cifs. "
                         f"Selecting a pose and reading another sample's DockQ would score the "
                         f"wrong thing, so this is fatal rather than skipped.")

    if a.join_cache and join_new:
        tmp = a.join_cache + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(join_cache, fh)
        os.replace(tmp, a.join_cache)       # atomic: a half-written cache is the one a reader takes
        print(f"join cache -> {a.join_cache} ({len(join_cache)} entry(ies))")

    # THE CROP IS REPORTED, NEVER ASSUMED. A crop that silently kept everything would produce an
    # "uncropped" number under a cropped label, which is the whole failure this run is about.
    if a.crop_pool:
        _kf = (_tok_kept / _tok_full) if _tok_full else float("nan")
        print(f"\ncrop: {_n_cropped} unit(s) on --crop-pool index {a.crop_index}; kept "
              f"{_tok_kept}/{_tok_full} token(s) ({100 * _kf:.1f}%). PROXY -- not comparable "
              f"with an uncropped number.")
    # THE PER-POSE CROP REPORT WAS HERE, with its kept-token fraction and the crop-size
    # spread diagnostic. It went with --crop-predicted-margin on 2026-11-13; the evaluator
    # no longer crops anything, so there is nothing to report.

    print(f"\njoin 1: OST's per-pose chain mapping used on {n_ost} pose(s), unresolvable on "
          f"{n_static}")
    if a.rows_out:
        # The shard's own work is done and verified per pose: every unit joined to its samples, and
        # every pose's chain pair resolved from OST or refused. What CANNOT be judged here is
        # coverage -- a shard holds a slice by construction -- so the rows go out and the aggregate
        # checks wait for the union.
        # WRITE FIRST, REFUSE SECOND. An unmapped pose is a bookkeeping failure at the join,
        # discovered after every unit in the shard has already been through the GPU. Raising
        # before the write threw away a measured ~50 min of finished forward passes on two of
        # three shards, so the rows and the meta go to disk unconditionally and the refusal
        # comes after. The meta records the unmapped poses and the aggregate refuses to merge
        # a shard that has any, so a partial shard can be kept without being silently counted.
        with open(a.rows_out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["iface", "seed", "sample", "iptm", "dockq", "stored_iptm"]
                       + (["iptm_mean"] if a.pool_mean else []))
            for iface, sd2, k2, v2, dq, vm in rows:
                key = (iface, sd2, k2)
                sv = stored_iptm.get(key)
                # FULL PRECISION, NOT 6 DECIMALS. repr() round-trips a float exactly.
                # Rounding here manufactured ties that do not exist in the computed
                # values, and the selection is an argmax -- so a tie was broken by
                # whichever row the merge read first, which depends on shard order.
                # Review reproduced a selected DockQ moving 0.9 -> 0.1 from the rounding
                # alone. dockq keeps 4 decimals: that is the precision results.csv has.
                w.writerow([iface, sd2, k2, repr(v2),
                            "" if dq is None else f"{dq:.4f}",
                            "" if sv is None else repr(sv)]
                           + ([("" if vm is None else repr(vm))] if a.pool_mean else []))
        # THE SIDECAR, WRITTEN UNCONDITIONALLY WITH THE ROWS and before any refusal, for the
        # same reason the rows are: a coverage refusal after the forward passes threw away a
        # measured ~50 min of finished GPU work on two of three shards.
        if _PAE_CTX is not None:
            # NOT rows_<...>.csv.pae.csv. SIX downstream readers glob "rows_*.csv" --
            # plot_fullset, arm_table, armB_table, export_pose5_results, margin_and_variance --
            # and that pattern matches a ".csv.pae.csv" suffix too, so the sidecar was being read
            # as if it were a rows file (KeyError: 'iface' on the lucky ones, a silently polluted
            # figure on any reader that skipped bad rows). The prefix keeps it out of that glob.
            _pl_out = a.pae_loss_out or os.path.join(
                os.path.dirname(a.rows_out),
                "paeloss_" + os.path.basename(a.rows_out))
            with open(_pl_out, "w", newline="") as fh:
                _w = csv.writer(fh)
                _w.writerow(["pdb", "seed", "sample", "pae_loss"])
                for _pq, _ps, _pk, _pv in pae_loss_rows:
                    # FULL PRECISION. These means are compared across arms at four decimals and
                    # differences of 0.08 matter; repr() round-trips exactly.
                    _w.writerow([_pq, _ps, _pk, repr(_pv)])
            print("  " + _PAE_CTX.report(), flush=True)
            print(f"  PAE loss sidecar: {len(pae_loss_rows)} row(s) -> {_pl_out}", flush=True)
        with open(a.rows_out + ".meta.json", "w") as fh:
            json.dump({"shard": a.shard, "nshards": a.nshards, "units": len(units),
                       "rows": len(rows), "n_ost": n_ost, "n_unresolvable": n_static,
                       "n_differ": n_differ, "differ_pdbs": dict(differ_pdbs),
                       "n_unmapped": len(unmapped), "unmapped": unmapped[:50],
                       "budget": a.budget, "ckpt": a.ckpt,
                       # WHAT THIS SHARD INSTALLED, RECORDED WITH ITS ROWS. The merge is handed
                       # the shards' --extra but no --ckpt, so without this field it has to
                       # believe its own command line about an architecture it never built. A
                       # shipped pass whose shards installed pose injections is then named by
                       # the flags themselves rather than guessed at. Empty on every clean pass.
                       "pathway_flags": getattr(a, "arch_installed", [])},
                      fh, indent=1)
        print(f"shard {a.shard}: {len(rows)} row(s) -> {a.rows_out}")
        if unmapped and a.drop_unmapped_poses:
            for u in unmapped[:10]:
                print(f"    {u}")
            print(f"  --drop-unmapped-poses: {len(unmapped)} pose(s) in this shard have no usable "
                  f"OST chain mapping and were NOT written. They are named in the meta; their "
                  f"interfaces will be short of depth and must be dropped by name at the merge.",
                  flush=True)
            return
        if unmapped:
            for u in unmapped[:10]:
                print(f"    {u}")
            raise SystemExit(f"STOP: {len(unmapped)} pose(s) in this shard have no usable OST chain "
                             f"mapping and none forced by elimination. The rows that DID resolve "
                             f"are on disk and the meta names the ones that did not; the aggregate "
                             f"will refuse this shard until they are resolved or excluded. "
                             f"RECOVERY: where the ost_json is a FAILURE record, "
                             f"`python -I run_logging/rescue_ost_mapping.py --pdb <pdb> --verify` "
                             f"re-runs the fixed scorer on CPU and writes OST's own mapping beside "
                             f"it; --drop-unmapped-poses drops them by name instead.")
        return
    if unmapped and not a.allow_roles_fallback:
        for u in unmapped[:10]:
            print(f"    {u}")
        raise SystemExit(
            f"STOP: {len(unmapped)} pose(s) have no usable OST chain mapping and none that is forced "
            f"by elimination. chain_roles.csv is NOT an acceptable substitute -- it is measured wrong "
            f"for chemically identical chains, and with --ckpt the shipped-head self-check does not "
            f"run, so a wrong chain pair here would mis-score silently. Pass "
            f"--allow-roles-fallback only if you have established the static table is right for "
            f"these structures, and say why. RECOVERY FIRST: where the ost_json is a FAILURE "
            f"record the mapping is recoverable without that assumption -- "
            f"`python -I run_logging/rescue_ost_mapping.py --pdb <pdb> --verify` re-runs the fixed "
            f"scorer on CPU and writes OST's own per-pose answer beside the failure record.")
    if unmapped:
        print(f"  FELL BACK to chain_roles on {len(unmapped)} pose(s) because "
              f"--allow-roles-fallback was given; the static table is wrong for chemically "
              f"identical chains, so this metric is only as good as that assumption")
    if n_differ:
        print(f"  the two DISAGREED on {n_differ} pose(s), across {len(differ_pdbs)} structure(s): "
              + ", ".join(f"{k}:{v}" for k, v in differ_pdbs.most_common(8)))
        print(f"  OST's is authoritative -- it is the mapping results.csv's own DockQ was computed "
              f"under, and for chemically identical chains a static table cannot be right for every "
              f"pose.")

    aggregate(a, rows, selfchk, want_ifaces)

if __name__ == "__main__":
    sys.exit(main())
