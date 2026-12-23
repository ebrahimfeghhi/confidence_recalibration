"""THE one place that decides how identical copies of a chain are arranged, per candidate pose.

WHY THIS EXISTS. Five things in this repo independently decided which chain pair an interface
is: the one-row pool table, the per-candidate OST records, the cached label's copy arrangement,
the analysis cache's slicing, and a hand-written list of known-bad structures. None checked the
others, and where two chemically identical copies exist they could disagree -- putting a label on
one copy and the score it is compared against on the other. This module replaces that with a
single resolver, and every caller is expected to use it rather than re-deciding.

THE MECHANISM, and why it is not the vendor permutation. Protenix's chain_permutation is invoked
on our path (phase_j_build_cache calls permute_label_to_match_mini_rollout once per pose, with
both gate flags enabled), so it is not a missing or disabled step. Measured on the 60 ambiguous
candidates of the overfit set it returned the identity arrangement on 60 of 60 -- it never
permuted at all -- which left the deposit-order correspondence in place and produced labels
fitting 10.3-19.7 A where the alternative arrangement fits 1.37-1.47 A. So it is replaced here by
an exhaustive choice: enumerate the arrangements of identical copies and take the one with the
lowest fit error. For two copies that is two superpositions, and it is exact rather than
heuristic.

ONE ARRANGEMENT PER POSE, COVERING ALL OF THAT POSE'S INTERFACES. The error minimised is the MEAN
of the superposed RMSDs over each scored interface's own two chains. A whole-complex RMSD would
be the wrong objective -- it is dominated by whichever chain is placed worst, and DockQ is scored
per interface. Measured on the overfit set every ambiguous pose prefers the same arrangement on
every one of its interfaces unanimously, so mean, sum and worst-case agree there; the mean is
used because it weights each interface of a pose equally.

WHAT "IDENTICAL" MEANS HERE. Chains with equal atom count and identical ref_element and
mol_atom_index sequences: the same molecule atom for atom, as the model itself was given it.
NOT entity_mol_id -- the bioassembly records identical copies as separate entities, so grouping
on it finds nothing (it reported zero ambiguous candidates across all 300 of the overfit set,
including the two blueprints that are the known positives). An identity key that misses the known
positives is not a usable key.

THE INDEPENDENT CHECK, and why it does not raise by default. OST decides the same question per
pose, by its own DockQ-based criterion, and its answer is recorded alongside each pose. The two
routes agree on 19 of the 20 overfit poses that carry a record. The one exception is a pose that
is wrong under EITHER arrangement -- DockQ at most 0.174 against siblings at 0.71-0.94 -- so
stopping a run on it would discard data over an ambiguity that barely moves its label. Hence the
severity rule in `verdict`: a disagreement on an incorrect pose is logged, a disagreement on a
pose that either arrangement scores as acceptable is a hard error, because two methods assigning
a GOOD pose differently means something is actually wrong. Rates are reported over EVALUABLE
poses -- those that carry an OST record at all -- since those are the only ones the check speaks
to. Poses 100-109 of every unit currently carry no record; recovering them is separate work.
"""
import itertools
import json
import os
import sys as _sys

# DockQ's "acceptable" boundary. Below it a pose is incorrect, so which copy its label describes
# cannot matter much; at or above it the two routes must not disagree.
DOCKQ_ACCEPTABLE = 0.23

# More than this many arrangements means something other than the two-copy case this was measured
# on, and silently sampling a subset would make the "lowest error" claim false.
MAX_ARRANGEMENTS = 24


def chain_blocks(mol_id):
    """-> {chain: (lo, hi)} over atoms. A non-contiguous chain is refused, not worked around."""
    import numpy as np
    m = np.asarray(mol_id).reshape(-1)
    out = {}
    for c in np.unique(m):
        idx = np.nonzero(m == c)[0]
        if idx[-1] - idx[0] + 1 != len(idx):
            raise ValueError(f"chain {c} is not contiguous in mol_id; block slicing would be "
                             f"silently wrong")
        out[int(c)] = (int(idx[0]), int(idx[-1]) + 1)
    return out


def identical_groups(mol_id, ref_element, mol_atom_index):
    """-> [[chain, ...]] of chains that are interchangeable atom for atom. See module docstring."""
    import numpy as np
    m = np.asarray(mol_id).reshape(-1)
    el = np.asarray(ref_element)
    mai = np.asarray(mol_atom_index).reshape(-1)
    sig = {}
    for c, (lo, hi) in chain_blocks(m).items():
        sig.setdefault((hi - lo, el[lo:hi].tobytes(), mai[lo:hi].tobytes()), []).append(c)
    return [sorted(v) for v in sig.values() if len(v) > 1]


def arrangements(groups, all_chains):
    """-> [{chain: source chain}] over EVERY chain, identity spelled out in full.

    Emitting a partial map for the no-group case made an equality test against a full assignment
    dict fail on every unambiguous row -- a probe bug that looked exactly like a finding. The
    identity arrangement is therefore always a complete mapping.
    """
    per = [[dict(zip(g, p)) for p in itertools.permutations(g)] for g in groups]
    total = 1
    for p in per:
        total *= len(p)
    if total > MAX_ARRANGEMENTS:
        raise ValueError(f"{total} arrangements exceeds MAX_ARRANGEMENTS={MAX_ARRANGEMENTS}")
    out = []
    for combo in itertools.product(*per) if per else [()]:
        m = {int(c): int(c) for c in all_chains}
        for d in combo:
            m.update({int(k): int(v) for k, v in d.items()})
        out.append(m)
    return out


def permute_label(coord, mask, mol_id, arr):
    """-> (coord, mask) with each chain's truth taken from arr[chain]."""
    import numpy as np
    blocks = chain_blocks(mol_id)
    c2 = np.array(coord, copy=True)
    m2 = np.array(mask, copy=True)
    for dst, src in arr.items():
        if dst == src:
            continue
        lo, hi = blocks[dst]
        slo, shi = blocks[src]
        if hi - lo != shi - slo:
            raise ValueError(f"chains {dst} and {src} are grouped as identical but hold "
                             f"{hi - lo} and {shi - slo} atoms")
        c2[lo:hi] = coord[slo:shi]
        m2[lo:hi] = mask[slo:shi]
    return c2, m2


def kabsch_rmsd(pred, true, keep):
    """-> superposed RMSD over `keep` atoms; nan when fewer than 3 are resolved.

    Superposed, because a rigid transform is applied to every pose regardless: without the
    superposition this would measure pose placement rather than the copy correspondence.
    """
    import numpy as np
    p = np.asarray(pred, float)[keep]
    t = np.asarray(true, float)[keep]
    if len(p) < 3:
        return float("nan")
    pc, tc = p - p.mean(0), t - t.mean(0)
    u, _s, vt = np.linalg.svd(pc.T @ tc)
    r = u @ np.diag([1.0, 1.0, float(np.sign(np.linalg.det(u @ vt)))]) @ vt
    return float(np.sqrt((((pc @ r) - tc) ** 2).sum(1).mean()))


def pair_error(pose_coord, coord, mask, mol_id, pairs):
    """-> mean superposed RMSD over each scored interface's own two chains.

    One number per arrangement for the whole pose. `pairs` is [(iface_id, chain_i, chain_j)];
    an interface whose two chains have too few resolved atoms contributes nan and is excluded
    from the mean, and a pose where NO interface can be measured returns nan so the caller can
    treat it as unresolvable rather than silently pick arrangement zero.
    """
    import numpy as np
    blocks = chain_blocks(mol_id)
    vals = []
    for _ifc, ci, cj in pairs:
        keep = np.zeros(len(mask), bool)
        for c in (int(ci), int(cj)):
            if c not in blocks:
                raise ValueError(f"interface names chain {c}, which is not in mol_id")
            lo, hi = blocks[c]
            keep[lo:hi] = True
        keep &= np.asarray(mask).astype(bool)
        vals.append(kabsch_rmsd(pose_coord, coord, keep))
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


class Resolved(object):
    """The resolver's answer for ONE pose: the arranged truth and the pairs it was scored on."""

    def __init__(self, arrangement, coord, mask, pairs, errors, groups, resolvable, why=""):
        self.arrangement = arrangement      # {chain: source chain}
        self.coord = coord                  # truth, arranged to match THIS pose
        self.mask = mask
        self.pairs = pairs                  # [(iface_id, chain_i, chain_j)] as scored
        self.errors = errors                # per-arrangement mean scored-pair RMSD
        self.groups = groups                # the interchangeable-copy groups found
        self.resolvable = resolvable
        self.why = why

    @property
    def ambiguous(self):
        return len(self.errors) > 1

    @property
    def is_identity(self):
        return all(k == v for k, v in self.arrangement.items())


def resolve(feat, label_coord, label_mask, pose_coord, pairs):
    """-> Resolved for one pose. THE entry point; callers must not re-decide the arrangement.

    `feat` supplies mol_id, ref_element and mol_atom_index -- the model's own view of the atoms,
    so nothing here can disagree with what the model was given.
    """
    import numpy as np
    mol_id = np.asarray(feat["mol_id"]).reshape(-1)
    groups = identical_groups(mol_id, feat["ref_element"], feat["mol_atom_index"])
    arrs = arrangements(groups, sorted(chain_blocks(mol_id)))
    if not pairs:
        return Resolved(arrs[0], np.asarray(label_coord), np.asarray(label_mask), pairs,
                        [float("nan")], groups, False, "no scored interface for this pose")
    errs, built = [], []
    for arr in arrs:
        c2, m2 = permute_label(label_coord, label_mask, mol_id, arr)
        errs.append(pair_error(pose_coord, c2, m2, mol_id, pairs))
        built.append((c2, m2))
    if all(np.isnan(e) for e in errs):
        return Resolved(arrs[0], built[0][0], built[0][1], pairs, errs, groups, False,
                        "no interface had enough resolved atoms to superpose")
    k = int(np.nanargmin(errs))
    return Resolved(arrs[k], built[k][0], built[k][1], pairs, errs, groups, True)


def ost_arrangement(chain_mapping, ref_to_chain):
    """-> {chain: source chain} implied by OST's reference -> model mapping, or None.

    `ref_to_chain` maps a reference chain letter to the chain index its truth occupies in the
    label (deposit order). OST's mapping says which model chain that reference chain was matched
    to, so the composition is exactly the arrangement: model chain <- label chain.
    """
    if not chain_mapping:
        return None
    out = {}
    for ref, mdl in chain_mapping.items():
        if ref not in ref_to_chain:
            return None
        out[ord(mdl) - ord("A")] = int(ref_to_chain[ref])
    return out


def verdict(resolved, ost_arr, dockq_by_arrangement):
    """-> (level, detail) comparing the resolver's choice with OST's, by SEVERITY not by rate.

    level is "agree", "no_record", "logged" or "error". A rate threshold was considered and
    dropped: with only the poses that carry a record being evaluable, one expected disagreement
    on a bad pose out of twenty is 5% and would trip any small percentage, while the same single
    disagreement is 1.7% of all ambiguous poses and would trip none. Severity does not depend on
    the denominator.

    `dockq_by_arrangement` maps an arrangement (json of the sorted mapping) to that arrangement's
    DockQ for this pose; the maximum over the two arrangements in question decides the level. It
    is consulted ONLY on a disagreement, so the scorer runs on the rare pose and not on every one.
    """
    if not resolved.ambiguous:
        return "agree", "no interchangeable copies"
    if ost_arr is None:
        return "no_record", "no OST record for this pose; not evaluable"
    if ost_arr == resolved.arrangement:
        return "agree", ""
    vals = []
    for arr in (resolved.arrangement, ost_arr):
        key = json.dumps({str(k): v for k, v in sorted(arr.items())})
        if key in dockq_by_arrangement and dockq_by_arrangement[key] is not None:
            vals.append(float(dockq_by_arrangement[key]))
    if not vals:
        return "error", ("resolver and OST disagree and no DockQ is available for either "
                         "arrangement, so the severity rule cannot be applied")
    hi = max(vals)
    if hi >= DOCKQ_ACCEPTABLE:
        return "error", (f"resolver and OST disagree on a pose that scores {hi:.4f} >= "
                         f"{DOCKQ_ACCEPTABLE} under one of the two arrangements; a correct pose "
                         f"assigned differently by the two routes means something is wrong")
    return "logged", (f"disagreement on an incorrect pose (max DockQ {hi:.4f} < "
                      f"{DOCKQ_ACCEPTABLE} under both arrangements); expected ambiguity")


# ---------------------------------------------------------------------------------------------
# GRADING SUPPORT. Kept here rather than copied into each caller: the severity rule is only
# meaningful if every caller reads DockQ the same way, and the first two attempts at this got it
# wrong in two different ways -- an empty map (nothing to grade, so everything escalated) and a
# maximum over every pair OST reports rather than this study's interfaces (which read 0.868 and
# 0.922 for a pose whose scored interfaces are 0.174 and 0.037, inverting the verdict). One
# spelling, used by the acceptance test and by the rebuild.
# Imports are lazy so the core resolver stays usable without the scorer on the path.

def forced_chain_map(arr, ref_to_chain):
    """-> OST `-c` pairs forcing the arrangement `arr`, as ["D:C", "E:D", ...].

    arr maps a MODEL chain index to the LABEL chain whose truth it takes. ref_to_chain maps a
    reference chain letter to its position in deposit order. So reference chain R must be matched
    to the model chain m for which arr[m] == ref_to_chain[R]: compose the two and invert. Checked
    by hand against 7k7i/500003 pose 4, where the identity arrangement yields D:C E:D and the
    swap yields D:D E:C, which are exactly the two mappings measured for that pose.
    """
    inv = {}
    for m, lab in arr.items():
        inv.setdefault(int(lab), int(m))
    out = []
    for ref, lab in sorted(ref_to_chain.items()):
        if int(lab) not in inv:
            return None
        out.append(f"{ref}:{chr(ord('A') + inv[int(lab)])}")
    return out


def dockq_for_arrangements(pdb, unit_dir, pid, arrs, ref_to_chain, scratch, allowed_pairs,
                           repo_root=None):
    """-> {arrangement key: max DockQ over the pose's interfaces} by RUNNING the scorer.

    WHY THE SCORER AND NOT THE STORED NUMBER. The stored DockQ was measured under whichever
    arrangement OST itself chose, so it answers for one of the two and says nothing about the
    other. The severity rule needs both. ost_dockq.invoke is used rather than score() because
    invoke has no auto-mapper fallback -- the forced map is guaranteed to be the one used, which
    is the whole point here. This runs ONLY on a disagreement, so it costs one or two OST calls
    per affected pose and none at all on the rest.

    The maximum over the pose's interfaces is taken because the rule asks whether EITHER
    arrangement makes this pose acceptable anywhere: a pose with one good interface is a good
    pose, and two routes assigning it differently is the case worth stopping for.
    """
    import json as _json
    # LOCATE THE SCORER, do not assume where it is. eval/ sits at the REPOSITORY root, one level
    # above extra_training, and joining it onto extra_training silently produced a path that does
    # not exist -- which surfaces as ModuleNotFoundError halfway through a rebuild rather than at
    # the start. Both candidates are tried and a miss is named.
    _base = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _cands = [os.path.join(_base, "eval"), os.path.join(os.path.dirname(_base), "eval")]
    _hit = next((c for c in _cands if os.path.exists(os.path.join(c, "ost_dockq.py"))), None)
    if _hit is None:
        raise SystemExit(f"STOP: ost_dockq.py not found under any of {_cands}; the severity rule "
                         f"cannot be graded without the scorer")
    if _hit not in _sys.path:
        _sys.path.insert(0, _hit)
    import ost_dockq
    import phase_j_build_cache as _BC
    import rescue_ost_mapping as _RM
    model = _BC.sample_cifs(unit_dir, pdb)[int(pid)]
    # unit_reference(ud, nsample, fallback): it scans the unit's OWN ost_json files for the
    # reference its stored scores were measured against, so the numbers here are comparable with
    # what is on disk. The fallback is training/refs/<pdb>.cif, which is where the scorer's
    # references live -- NOT prep/job_cifs, which is the model-side job cif.
    ref = _RM.unit_reference(unit_dir, 128,
                             os.path.join(_base, "training", "refs", f"{pdb}.cif"))
    if not os.path.exists(ref):
        raise SystemExit(f"STOP: no reference cif for {pdb} (tried the unit's ost_json and "
                         f"{ref}); the severity rule cannot be graded without one")
    out = {}
    for arr in arrs:
        cmap = forced_chain_map(arr, ref_to_chain)
        if cmap is None:
            continue
        key = _json.dumps({str(k): v for k, v in sorted(arr.items())})
        dest = os.path.join(scratch, f"dockq_{pdb}_{pid}_{'_'.join(cmap)}.json")
        if not ost_dockq.invoke(model, ref, dest, chain_map=cmap):
            out[key] = None
            continue
        parsed = ost_dockq.parse(dest)
        # ONLY THIS STUDY'S INTERFACES. OST reports every contacting pair it finds, which for
        # 7k7i includes N,O (the two antibody chains against each other) and D,E (the two
        # identical copies against each other). Taking the max over all of them read 0.868 and
        # 0.922 for a pose whose actual scored interfaces are 0.174 and 0.037 -- and that
        # mis-read turned a harmless disagreement into a hard error. The pool's reference chain
        # pairs are the only ones the rule is about.
        vals = []
        if isinstance(parsed, dict):
            for k2, v in parsed.items():
                cs = frozenset(str(k2).split(","))
                if cs not in allowed_pairs:
                    continue
                d = v.get("dockq") if isinstance(v, dict) else None
                if d is not None:
                    vals.append(float(d))
        if not vals:
            raise SystemExit(f"STOP: {pdb} pose {pid}: the scorer reported no DockQ for any of "
                             f"this study's interfaces {sorted(map(sorted, allowed_pairs))}; "
                             f"the severity rule must not be graded on other pairs")
        out[key] = max(vals)
    return out

