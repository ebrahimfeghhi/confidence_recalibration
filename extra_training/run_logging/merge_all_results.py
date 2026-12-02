#!/usr/bin/env python
"""One master CSV of every antibody-to-antigen pose result we hold, across all three datasets.

WHAT IS IN IT. One row per pose, for ANTIBODY-TO-ANTIGEN chain pairs only. Pairs that score an
antibody against itself (heavy vs light) or an antigen against another antigen are excluded --
every structure in all three datasets is an antibody-antigen complex, but not every pair of
chains inside one is the binding site we care about.

THREE DATASETS:
    pxm          PXM-2025
    foldbench    FoldBench
    sabdab       our SAbDab pull, split into train / val83 / sab98

COLUMNS
    dataset      pxm | foldbench | sabdab
    split        train | val83 | sab98 for sabdab; empty for the other two
    structure    PDB id
    interface    the chain pair's name as its source store writes it, <pdb>_<chains>
    seed         the fold seed. THIS is what picks the trunk.
    pose         diffusion sample index inside that seed, 0..4. Arbitrary but stable: it is the
                 source store's own `sample` number, i.e. the order the sampler emitted them.
                 Pose 0 of one seed has nothing in common with pose 0 of the next.
    dockq        DockQ of that pose at that chain pair
    iptm         chain-pair ipTM, max-pooled, for that chain pair and pose
    has_trunk    1 if a cached pair rep (trunk) exists for (structure, seed), else 0
    role_source  how the pair was established to be antibody-to-antigen; see below
    source       the file the row came from

has_trunk IS KEYED ON (structure, seed). One trunk per structure per seed, shared by all of
that structure's chain pairs and all of its poses -- which is exactly why ranking poses inside
one seed is hard. Built by scanning the trunk roots for trunks/<pdb>/free_<seed>.npz, so it
reports what is on disk rather than trusting a stored has_trunk column.

HOW A PAIR IS ESTABLISHED TO BE ANTIBODY-TO-ANTIGEN. This is the whole difficulty of the join,
because the letters in an interface name are NOT a single consistent chain-naming system.

  role_source = ab_ag_table   (pxm, foldbench)
      Their chain_roles.csv names ab_chain and ag_chain outright, and the result stores carry
      explicit chain1/chain2 columns, so the join is exact. All 292 PXM and all 160 FoldBench
      pairs match a roles row and all of them are antibody-to-antigen.

  role_source = model_chains  (sabdab, where available)
      The DockQ store records the MODEL chains it actually scored, e.g. 10fj_AB -> "C+A". Those
      resolve against chain_roles' model_chain column with no guessing. This is authoritative
      and is preferred wherever it exists: 10fj_AB reads as heavy-vs-antigen0 through it, while
      guessing from the letters A and B gives heavy-vs-light, which is wrong.

  role_source = unanimous_roles  (sabdab, the rest)
      Without a model_chains record the interface letters have to be resolved against
      chain_roles, which holds THREE naming systems (auth_chain, model_chain, ref_chain) whose
      letters overlap. Resolving under each system separately gives conflicting answers for 475
      of sabdab's chain pairs, so no single system can be trusted. A pair is therefore kept only
      when EVERY system that resolves it agrees it is antibody-to-antigen. Pairs where the
      systems disagree about that are dropped as ambiguous and counted, never guessed.

EXCLUSIONS are counted and printed by reason, so nothing disappears silently:
    not_abag     resolved, but heavy-vs-light or antigen-vs-antigen
    ambiguous    naming systems disagree on whether it is antibody-to-antigen
    no_roles     no roles row for the structure at all

SOURCES ARE READ-ONLY. Nothing here writes to a result store.
"""
import argparse
import collections
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # extra_training/
REPO = os.path.dirname(HERE)                                          # repo root

AB_ROLES = {"H", "L"}
NAMING = ("auth_chain", "model_chain", "ref_chain")

# dataset, split, results path, schema, roles path, roles kind
SOURCES = [
    ("pxm", "", f"{REPO}/experimental_data/protenix/pxm2025/pxm2025_baseline_results.csv",
     "baseline", f"{REPO}/experimental_data/protenix/pxm2025/chain_roles.csv", "ab_ag"),
    ("foldbench", "", f"{REPO}/experimental_data/protenix/foldbench/foldbench_baseline_results.csv",
     "baseline", f"{REPO}/experimental_data/protenix/foldbench/chain_roles.csv", "ab_ag"),
    ("foldbench", "extra",
     f"{REPO}/experimental_data/protenix/foldbench/foldbench_baseline_remaining_folds/results.csv",
     "arm", f"{REPO}/experimental_data/protenix/foldbench/chain_roles.csv", "ab_ag"),
    ("sabdab", "train", f"{HERE}/training/fold/results_with_trunks.csv",
     "arm", f"{HERE}/training/fold/chain_roles_all.csv", "hlag"),
    ("sabdab", "val83", f"{HERE}/validation/fold/results.csv",
     "arm", f"{HERE}/validation/fold/chain_roles_all83.csv", "hlag"),
    ("sabdab", "sab98", f"{HERE}/validation/fold_sab98/results.csv",
     "arm", f"{HERE}/validation/fold_sab98/chain_roles.csv", "hlag"),
]

# Stores that record the MODEL chains a DockQ score was computed on. Authoritative.
MODEL_CHAIN_STORES = [
    f"{HERE}/training/fold/poses_extra/dockq_extra.csv",
    f"{HERE}/validation/fold/poses_extra/dockq_extra.csv",
    f"{HERE}/training/fold/poses_extra2/dockq_extra.csv",
    f"{HERE}/validation/fold/poses_extra2/dockq_extra.csv",
    f"{HERE}/training/refill/refill_rows.csv",
    # The pinned stores record model_chains too. MEASURED INERT TODAY -- 1,829 interfaces covered
    # with or without these six entries, 0 newly covered, 0 classifications changed -- because
    # poses_extra/dockq_extra.csv already covers all 1,687 train and all 141 val pairs and
    # load_model_chains uses setdefault, so the first store to name an interface wins. They are
    # listed anyway so the pinned stores stop being the only pose sets whose role resolution
    # depends on a different batch's file still being there.
    f"{HERE}/training/fold/poses_pinned/dockq_pinned.csv",
    f"{HERE}/training/fold/poses_pinned2/dockq_pinned.csv",
    f"{HERE}/training/fold/poses_pinned_b/dockq_pinned.csv",
    f"{HERE}/training/fold/poses_pinned_c1/dockq_pinned.csv",
    f"{HERE}/training/fold/poses_pinned_c2/dockq_pinned.csv",
    f"{HERE}/validation/fold/poses_pinned/dockq_pinned.csv",
]

TRUNK_ROOTS = [
    f"{HERE}/training/fold/trunks",
    f"{HERE}/training/fold_regen/trunks",
    f"{HERE}/training/fold_deferred/trunks",
    f"{HERE}/validation/fold/trunks",
    f"{HERE}/validation/fold_sab98/trunks",
    f"{HERE}/validation/fold_trunkfix/trunks",
    f"{HERE}/validation/fold_deferred/trunks",
]

# (split, scores csv, roles csv) for DeepRank-Ab. Built by run_logging/collect_deeprank_scores.py
# out of the per-pair predictions csvs the feature runs leave in deeprank_features/.
DEEPRANK_SOURCES = [
    ("train", f"{HERE}/training/fold/deeprank_scores.csv",
     f"{HERE}/training/fold/chain_roles_all.csv"),
    ("val83", f"{HERE}/validation/fold/deeprank_scores.csv",
     f"{HERE}/validation/fold/chain_roles_all83.csv"),
]

# (split, pose-blind scores csv) from run_logging/poseblind_iptm.py. ONE VALUE PER (interface,
# seed), not per pose: it is the confidence head with its only pose pathway zeroed, so the pose
# cannot change it and every pose of a unit carries the same number by construction.
POSEBLIND_SOURCES = [
    ("train", f"{HERE}/training/fold/poseblind_iptm.csv"),
    ("val83", f"{HERE}/validation/fold/poseblind_iptm.csv"),
]

COLS = ["dataset", "split", "structure", "interface", "seed", "pose", "pose_set",
        "dockq", "iptm", "iptm_mean", "deeprank_dockq",
        "iptm_blind", "iptm_mean_blind", "has_trunk", "role_source", "source"]

# The regenerated poses: SAME trunks, same seeds, fresh diffusion noise. DockQ and ipTM live in
# two separate files that have to be joined on (interface, seed, sample), and the DockQ scorer
# runs behind the generator, so at any moment some poses have an ipTM and no DockQ yet. Only
# fully scored poses are written -- an inner join, not a left join.
# (split, dockq csv, iptm csv, roles csv) per regenerated pose set. The val fold names its
# roles file chain_roles_all83.csv and its rows belong to split val83, which is the only thing
# that differs; a set whose files do not exist yet is skipped, so the 105-109 batch can be added
# here before it finishes generating.
REGEN_SOURCES = [
    ("train", f"{HERE}/training/fold/poses_extra/dockq_extra.csv",
     f"{HERE}/training/fold/poses_extra/results_extra*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv"),
    ("val83", f"{HERE}/validation/fold/poses_extra/dockq_extra.csv",
     f"{HERE}/validation/fold/poses_extra/results_extra*.csv",
     f"{HERE}/validation/fold/chain_roles_all83.csv"),
    ("train", f"{HERE}/training/fold/poses_extra2/dockq_extra.csv",
     f"{HERE}/training/fold/poses_extra2/results_extra*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv"),
    ("val83", f"{HERE}/validation/fold/poses_extra2/dockq_extra.csv",
     f"{HERE}/validation/fold/poses_extra2/results_extra*.csv",
     f"{HERE}/validation/fold/chain_roles_all83.csv"),
    ("train", f"{HERE}/training/fold/poses_extra3/dockq_extra.csv",
     f"{HERE}/training/fold/poses_extra3/results_extra*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv"),
    ("val83", f"{HERE}/validation/fold/poses_extra3/dockq_extra.csv",
     f"{HERE}/validation/fold/poses_extra3/results_extra*.csv",
     f"{HERE}/validation/fold/chain_roles_all83.csv"),
]

# THE PINNED-NOISE POSES, same two-file shape as the regenerated ones above and merged through the
# same code path, with ONE addition: a scope filter.
#
# WHY A FILTER HERE AT ALL. Every figure that scales the seed axis takes the 15 numerically lowest
# seed ids a structure has and drops a structure that cannot supply 15 (see
# paper_figures/trunk_vs_diffusion_selectability.py:168 and
# paper_figures/within_seed_variance_shares.py:31). The pinned stores do not already satisfy that:
# arm 1 ran over the whole train trunk store before it was stopped, so results_pinned.csv carries
# 200-204 rows for the 394 single-seed and 3 ten-seed train structures; and every val83 structure
# holds THIRTY seeds on disk, so an unfiltered merge would put 15 out-of-scope seeds per val
# structure into the master. The filter is (structure, seed) membership derived from the trunk
# inventory by run_logging/pinned_partitions.py, applied at merge time.
#
# IT IS OPT-IN PER SOURCE, NOT GLOBAL. Applying the same window to poses_extra/extra2 would
# retroactively drop rows the master already carries, which is a different decision from adding
# these, and not one this change makes.
#
# (split, dockq csv, iptm glob, roles csv, fold root for the scope inventory)
PINNED_SOURCES = [
    ("train", f"{HERE}/training/fold/poses_pinned/dockq_pinned.csv",
     f"{HERE}/training/fold/poses_pinned/results_pinned*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv", f"{HERE}/training/fold"),
    ("train", f"{HERE}/training/fold/poses_pinned2/dockq_pinned.csv",
     f"{HERE}/training/fold/poses_pinned2/results_pinned*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv", f"{HERE}/training/fold"),
    ("train", f"{HERE}/training/fold/poses_pinned_b/dockq_pinned.csv",
     f"{HERE}/training/fold/poses_pinned_b/results_pinned*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv", f"{HERE}/training/fold"),
    ("train", f"{HERE}/training/fold/poses_pinned_c1/dockq_pinned.csv",
     f"{HERE}/training/fold/poses_pinned_c1/results_pinned*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv", f"{HERE}/training/fold"),
    ("train", f"{HERE}/training/fold/poses_pinned_c2/dockq_pinned.csv",
     f"{HERE}/training/fold/poses_pinned_c2/results_pinned*.csv",
     f"{HERE}/training/fold/chain_roles_all.csv", f"{HERE}/training/fold"),
    ("val83", f"{HERE}/validation/fold/poses_pinned/dockq_pinned.csv",
     f"{HERE}/validation/fold/poses_pinned/results_pinned*.csv",
     f"{HERE}/validation/fold/chain_roles_all83.csv", f"{HERE}/validation/fold"),
]


def pinned_scope(fold, min_seeds=15, max_seeds=15, _cache={}):
    """The in-scope (pdb, seed) pairs for one fold, from the trunk inventory.

    THE CACHE KEY CARRIES THE WINDOW, not just the fold. Nothing passes a non-default window
    today, so keying on `fold` alone looked equivalent -- and would have silently served the
    15-seed set to a caller that asked for 30."""
    key = (fold, min_seeds, max_seeds)
    if key not in _cache:
        sys.path.insert(0, os.path.join(HERE, "run_logging"))
        import pinned_partitions as PP
        rows, _dropped = PP.survey(fold, os.path.join(fold, "poses_pinned"),
                                   min_seeds, max_seeds)
        _cache[key] = {(r["pdb"], s) for r in rows for s in r["seeds"]}
    return _cache[key]


def trunk_index():
    """{(pdb, seed)} for every cached pair rep on disk."""
    have, per_root = set(), {}
    for root in TRUNK_ROOTS:
        if not os.path.isdir(root):
            per_root[root] = None
            continue
        n = 0
        for pdb in os.listdir(root):
            d = os.path.join(root, pdb)
            if not os.path.isdir(d):
                continue
            for fn in os.listdir(d):
                if fn.endswith(".npz") and fn.startswith("free_"):
                    try:
                        have.add((pdb, int(fn[5:-4])))
                        n += 1
                    except ValueError:
                        pass
        per_root[root] = n
    return have, per_root


def load_model_chains():
    """{iface: "C+A"} -- the model chains a DockQ score was actually computed on."""
    m = {}
    for path in MODEL_CHAIN_STORES:
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for r in csv.DictReader(fh):
                iface, mc = (r.get("iface") or "").strip(), (r.get("model_chains") or "").strip()
                if iface and mc:
                    m.setdefault(iface, mc)
    return m


def load_ab_ag(path):
    """pxm / foldbench: {(pdb, frozenset{c1, c2}): (ab_chain, ag_chain)}.

    Also returns a per-pdb list of the chain pairs, so a store that carries no chain1/chain2
    columns (the foldbench top-up uses the arm schema) can still be resolved by matching the
    letters in its interface name against the pairs this structure actually has. Without that
    fallback the top-up's 4,550 poses were dropped wholesale as "no roles".
    """
    out, by_pdb = {}, collections.defaultdict(list)
    if not os.path.exists(path):
        return out, by_pdb
    with open(path) as fh:
        for r in csv.DictReader(fh):
            c1, c2 = (r.get("chain_1") or "").strip(), (r.get("chain_2") or "").strip()
            if not (c1 and c2):
                continue
            pdb = r["pdb"].strip()
            val = ((r.get("ab_chain") or "").strip(), (r.get("ag_chain") or "").strip())
            out[(pdb, frozenset((c1, c2)))] = val
            by_pdb[pdb].append((c1, c2, val))
    return out, by_pdb


def chains_from_iface(by_pdb, pdb, iface):
    """(c1, c2, (ab, ag)) for the roles pair whose letters match this interface name.

    Tries every split of the chain string and accepts a split only when it names a pair this
    structure actually has, in either order. Returns None when nothing matches, or when two
    different pairs both match -- an ambiguous name is not resolved by guessing.
    """
    if "_" not in iface:
        return None
    ch = iface.split("_", 1)[1]
    hits = []
    for c1, c2, val in by_pdb.get(pdb, []):
        if ch in (c1 + c2, c2 + c1):
            hits.append((c1, c2, val))
    return hits[0] if len(hits) == 1 else None


def load_hlag(path):
    """sabdab: one {pdb: {chain_letter: role}} per naming system, kept SEPARATE."""
    maps = {s: collections.defaultdict(dict) for s in NAMING}
    if not os.path.exists(path):
        return maps
    with open(path) as fh:
        for r in csv.DictReader(fh):
            pdb, role = (r.get("pdb") or "").strip(), (r.get("role") or "").strip()
            if not (pdb and role):
                continue
            for s in NAMING:
                v = (r.get(s) or "").strip()
                if v:
                    maps[s][pdb][v] = role
    return maps


def _is_abag(ra, rb):
    ag = lambda r: bool(r) and r.startswith("ag")
    return (ra in AB_ROLES and ag(rb)) or (ag(ra) and rb in AB_ROLES)


def load_antigen_chains(path):
    """{pdb: {naming: {chain_letter: model_chain}}} for the ANTIGEN chains only.

    DeepRank keys a score by the antigen's MODEL chain, because it scores one whole
    antibody-antigen complex. An interface in this table is named in whichever system its source
    used, so the letter has to be resolved the way classify_hlag resolves roles -- by trying each
    naming -- and then translated to the model chain the scorer used.
    """
    out = collections.defaultdict(lambda: {s: {} for s in NAMING})
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for r in csv.DictReader(fh):
            pdb = (r.get("pdb") or "").strip()
            role = (r.get("role") or "").strip()
            model = (r.get("model_chain") or "").strip()
            if not (pdb and model and role.startswith("ag")):
                continue
            for naming in NAMING:
                v = (r.get(naming) or "").strip()
                if v:
                    out[pdb][naming][v] = model
    return out


def antigen_model_chain(ag_chains, pdb, iface):
    """The antigen's model chain for this interface, or None.

    ONE SCORE COVERS BOTH OF AN ANTIGEN'S INTERFACES. A paired antibody gives a heavy-antigen and
    a light-antigen interface over the SAME complex, and DeepRank scored the complex, so both rows
    resolve to the same antigen chain and receive the same number. That is the quantity, not a
    defect of the join -- but it does mean deeprank_dockq on an interface row is not an
    interface-specific score and must not be read as one.
    """
    if "_" not in iface:
        return None
    letters = iface.split("_", 1)[1]
    per = ag_chains.get(pdb)
    if not per:
        return None
    for naming in NAMING:
        known = per[naming]
        if not known:
            continue
        for i in range(1, len(letters)):
            for part in (letters[:i], letters[i:]):
                if part in known:
                    return known[part]
    return None


def classify_hlag(maps, model_chains, pdb, iface):
    """-> (keep, role_source|reason). Prefers the recorded model chains; else unanimity."""
    mc = model_chains.get(iface)
    if mc and "+" in mc:
        a, b = mc.split("+", 1)
        known = maps["model_chain"].get(pdb, {})
        if a in known and b in known:
            return _is_abag(known[a], known[b]), "model_chains" if _is_abag(
                known[a], known[b]) else "not_abag"

    if "_" not in iface:
        return False, "no_roles"
    ch = iface.split("_", 1)[1]
    verdicts = []
    for s in NAMING:
        known = maps[s].get(pdb, {})
        for i in range(1, len(ch)):
            a, b = ch[:i], ch[i:]
            if a in known and b in known:
                verdicts.append(_is_abag(known[a], known[b]))
                break
    if not verdicts:
        return False, "no_roles"
    if all(verdicts):
        return True, "unanimous_roles"
    if not any(verdicts):
        return False, "not_abag"
    return False, "ambiguous"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{HERE}/training/fold/abag_all_results.csv")
    ap.add_argument("--keep-non-abag", action="store_true",
                    help="also write pairs that are not antibody-to-antigen (default: drop)")
    a = ap.parse_args()

    have, per_root = trunk_index()
    print(f"cached trunks on disk: {len(have)} (structure, seed) pair(s)")
    for root, n in per_root.items():
        print(f"    {os.path.relpath(root, REPO)}: "
              f"{'MISSING' if n is None else str(n) + ' npz'}")

    model_chains = load_model_chains()
    print(f"interfaces with a recorded model-chain pair: {len(model_chains)}")

    rows, seen, report = [], set(), []
    for dataset, split, path, schema, roles_path, kind in SOURCES:
        if not os.path.exists(path):
            report.append((dataset, split, "FILE MISSING", 0, collections.Counter()))
            continue
        ab_ag, ab_ag_by_pdb = (load_ab_ag(roles_path) if kind == "ab_ag"
                               else ({}, collections.defaultdict(list)))
        maps = load_hlag(roles_path) if kind == "hlag" else {}
        kept, why = 0, collections.Counter()
        with open(path) as fh:
            rd = csv.DictReader(fh)
            fields = rd.fieldnames or []
            ipcol = "pair_iptm" if "pair_iptm" in fields else "iptm"
            for r in rd:
                if schema == "arm" and "arm" in fields and \
                        (r.get("arm") or "").strip() not in ("", "free"):
                    why["non_free_arm"] += 1
                    continue
                iface = (r.get("iface") or "").strip()
                if not iface:
                    why["bad_row"] += 1
                    continue
                pdb = (r.get("pdb") or iface.split("_")[0]).strip()
                try:
                    seed, pose = int(r["seed"]), int(r["sample"])
                    dockq, iptm = float(r["dockq"]), float(r[ipcol])
                except (KeyError, TypeError, ValueError):
                    why["bad_row"] += 1
                    continue

                if kind == "ab_ag":
                    c1, c2 = (r.get("chain1") or "").strip(), (r.get("chain2") or "").strip()
                    hit = ab_ag.get((pdb, frozenset((c1, c2)))) if (c1 and c2) else None
                    if hit is None:
                        # No chain columns (arm schema): match the interface name instead.
                        m = chains_from_iface(ab_ag_by_pdb, pdb, iface)
                        if m is not None:
                            c1, c2, hit = m
                    if hit is None:
                        ok, tag = False, "no_roles"
                    elif hit[0] and hit[1] and {hit[0], hit[1]} == {c1, c2}:
                        ok, tag = True, "ab_ag_table"
                    else:
                        ok, tag = False, "not_abag"
                else:
                    ok, tag = classify_hlag(maps, model_chains, pdb, iface)

                if not ok and not a.keep_non_abag:
                    why[tag] += 1
                    continue

                key = (dataset, split, iface, seed, pose)
                if key in seen:
                    why["duplicate"] += 1
                    continue
                seen.add(key)
                rows.append({
                    "dataset": dataset, "split": split, "structure": pdb,
                    "interface": iface, "seed": seed, "pose": pose,
                    "pose_set": "orig",
                    "dockq": f"{dockq:.6f}", "iptm": f"{iptm:.6f}",
                    "iptm_mean": "", "deeprank_dockq": "",
                    "iptm_blind": "", "iptm_mean_blind": "",
                    "has_trunk": 1 if (pdb, seed) in have else 0,
                    "role_source": tag,
                    "source": os.path.relpath(path, REPO),
                })
                kept += 1
        report.append((dataset, split, os.path.relpath(path, REPO), kept, why))

    # ---- the regenerated poses, joined across their two files ----------------------------
    # PINNED SETS RIDE THE SAME LOOP, carrying a fold root whose trunk inventory is their scope
    # filter; the regen sets carry None and are unfiltered, exactly as before.
    for _rsplit, REGEN_DOCKQ, REGEN_IPTM, _rroles, _scope_fold in (
            [(s[0], s[1], s[2], s[3], None) for s in REGEN_SOURCES] + PINNED_SOURCES):
        _scope = pinned_scope(_scope_fold) if _scope_fold else None
        if os.path.exists(REGEN_DOCKQ):
            # GLOB, NOT ONE PATH. --shard appends its tag to --scores-out, so a sharded
            # generation run leaves results_extra_shard0of2.csv and results_extra_shard1of2.csv
            # and no results_extra.csv at all. Guarding on a single filename skipped the whole
            # batch without a word and the master stayed 95,805 poses short.
            _iptm_files = sorted(glob.glob(REGEN_IPTM))
            maps = load_hlag(_rroles)
            ipr = {}
            for _f in _iptm_files:
                with open(_f) as fh:
                    for r in csv.DictReader(fh):
                        try:
                            ipr[(r["iface"], int(r["seed"]), int(r["sample"]))] = r
                        except (KeyError, TypeError, ValueError):
                            continue
            if not ipr:
                print(f"  NO SCORES for {os.path.relpath(REGEN_DOCKQ, REPO)}: "
                      f"{len(_iptm_files)} file(s) matched {os.path.relpath(REGEN_IPTM, REPO)}; "
                      f"its poses are NOT in this master.")
            kept, why = 0, collections.Counter()
            with open(REGEN_DOCKQ) as fh:
                for r in csv.DictReader(fh):
                    iface = (r.get("iface") or "").strip()
                    if not iface:
                        why["bad_row"] += 1
                        continue
                    try:
                        seed, pose = int(r["seed"]), int(r["sample"])
                        dockq = float(r["dockq"])
                    except (KeyError, TypeError, ValueError):
                        why["bad_row"] += 1
                        continue
                    hit = ipr.get((iface, seed, pose))
                    if hit is None:
                        why["no_iptm_yet"] += 1
                        continue
                    try:
                        iptm = float(hit["iptm"])
                        iptm_mean = float(hit["iptm_mean"])
                    except (KeyError, TypeError, ValueError):
                        why["bad_row"] += 1
                        continue
                    pdb = (r.get("pdb") or iface.split("_")[0]).strip()
                    # THE SCOPE FILTER, for the pinned sets only -- see PINNED_SOURCES. Dropped
                    # under its own reason so the count is visible in the report rather than
                    # hiding inside no_iptm_yet or not_abag.
                    if _scope is not None and (pdb, seed) not in _scope:
                        why["out_of_pinned_scope"] += 1
                        continue
                    ok, tag = classify_hlag(maps, model_chains, pdb, iface)
                    if not ok and not a.keep_non_abag:
                        why[tag] += 1
                        continue
                    key = ("sabdab", _rsplit, iface, seed, pose)
                    if key in seen:
                        why["duplicate"] += 1
                        continue
                    seen.add(key)
                    rows.append({
                        "dataset": "sabdab", "split": _rsplit, "structure": pdb,
                        "interface": iface, "seed": seed, "pose": pose,
                        "pose_set": "regen",
                        "dockq": f"{dockq:.6f}", "iptm": f"{iptm:.6f}",
                        "iptm_mean": f"{iptm_mean:.6f}", "deeprank_dockq": "",
                        "iptm_blind": "", "iptm_mean_blind": "",
                        "has_trunk": 1 if (pdb, seed) in have else 0,
                        "role_source": tag,
                        "source": os.path.relpath(REGEN_DOCKQ, REPO),
                    })
                    kept += 1
            report.append(("sabdab", _rsplit + "+", os.path.relpath(REGEN_DOCKQ, REPO),
                           kept, why))

    # ---- DeepRank-Ab, joined onto the rows that are already here ------------------------
    # A POST-PASS, not a branch inside each loop. The orig and regen rows are assembled in two
    # places and the join is identical for both, so doing it once here keeps a single definition
    # of how an interface maps to an antigen.
    dr_hit = collections.Counter()
    for _dsplit, DR_SCORES, DR_ROLES in DEEPRANK_SOURCES:
        if not os.path.exists(DR_SCORES):
            continue
        ag_chains = load_antigen_chains(DR_ROLES)
        score = {}
        with open(DR_SCORES) as fh:
            for r in csv.DictReader(fh):
                try:
                    score[(r["pdb"], r["antigen"], int(r["seed"]), int(r["sample"]))] = \
                        r["predicted_dockq"]
                except (KeyError, TypeError, ValueError):
                    continue
        for d in rows:
            if d["dataset"] != "sabdab" or d["split"] != _dsplit or d.get("deeprank_dockq"):
                continue
            ag = antigen_model_chain(ag_chains, d["structure"], d["interface"])
            if ag is None:
                dr_hit[(_dsplit, "no_antigen_chain")] += 1
                continue
            v = score.get((d["structure"], ag, int(d["seed"]), int(d["pose"])))
            # A MISS IS USUALLY A POSE WITH NO CONTACT, NOT A FAILURE. DeepRank never builds a
            # graph when pdb2sql finds no antibody-antigen contact atoms, so those poses have no
            # score and the cell stays empty. They are DockQ ~ 0 poses.
            if v is None:
                dr_hit[(_dsplit, "no_score")] += 1
                continue
            d["deeprank_dockq"] = v
            dr_hit[(_dsplit, "joined")] += 1
    if dr_hit:
        print("\nDEEPRANK-Ab JOINED ONTO POSE ROWS")
        for k in sorted(dr_hit):
            print(f"  {k[0]:<8}{k[1]:<20}{dr_hit[k]}")

    # ---- pose-blind ipTM, repeated across each unit's poses --------------------------------
    # NOT A PER-POSE QUANTITY, and the column names say blind so it cannot be mistaken for one.
    # A consumer ranking poses WITHIN a seed on this column is ranking a constant: the pose
    # pathway is zeroed, proven by poseblind_iptm.py's --verify-blind (two random poses, max
    # |dPAE| 0.000e+00). It ranks SEEDS, which is where ipTM's within-interface variance lives.
    pb_hit = collections.Counter()
    for _psplit, PB_SCORES in POSEBLIND_SOURCES:
        if not os.path.exists(PB_SCORES):
            continue
        blind = {}
        with open(PB_SCORES) as fh:
            for r in csv.DictReader(fh):
                try:
                    blind[(r["iface"], int(r["seed"]))] = (r["iptm_blind"],
                                                           r["iptm_mean_blind"])
                except (KeyError, TypeError, ValueError):
                    continue
        for d in rows:
            if d["dataset"] != "sabdab" or d["split"] != _psplit or d.get("iptm_blind"):
                continue
            v = blind.get((d["interface"], int(d["seed"])))
            if v is None:
                pb_hit[(_psplit, "no_blind_score")] += 1
                continue
            d["iptm_blind"], d["iptm_mean_blind"] = v
            pb_hit[(_psplit, "joined")] += 1
    if pb_hit:
        print("\nPOSE-BLIND ipTM JOINED ONTO POSE ROWS (one value per unit, repeated)")
        for k in sorted(pb_hit):
            print(f"  {k[0]:<8}{k[1]:<20}{pb_hit[k]}")

    rows.sort(key=lambda d: (d["dataset"], d["split"], d["pose_set"],
                             d["interface"], d["seed"], d["pose"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".part"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, a.out)

    print("\nPOSES KEPT, AND WHY ROWS WERE DROPPED")
    print(f"{'dataset':<10} {'split':<7} {'kept':>8}   dropped")
    for dataset, split, path, kept, why in report:
        drop = "  ".join(f"{k}={v}" for k, v in sorted(why.items())) or "none"
        print(f"{dataset:<10} {split:<7} {kept:>8}   {drop}")

    print("\nANTIBODY-TO-ANTIGEN CHAIN PAIRS KEPT")
    print(f"{'dataset':<10} {'split':<7} {'set':<6} {'poses':>8} {'pairs':>7} "
          f"{'structs':>8} {'folds':>7} {'w/ trunk':>9} {'%':>6}")
    agg = collections.defaultdict(lambda: {"n": 0, "if": set(), "st": set(),
                                           "sd": set(), "tr": 0})
    for d in rows:
        k = (d["dataset"], d["split"], d["pose_set"])
        g = agg[k]
        g["n"] += 1
        g["if"].add(d["interface"])
        g["st"].add(d["structure"])
        g["sd"].add((d["structure"], d["seed"]))
        g["tr"] += int(d["has_trunk"])
    for k in sorted(agg):
        g = agg[k]
        pct = 100.0 * g["tr"] / g["n"] if g["n"] else 0.0
        print(f"{k[0]:<10} {k[1]:<7} {k[2]:<6} {g['n']:>8} {len(g['if']):>7} "
              f"{len(g['st']):>8} {len(g['sd']):>7} {g['tr']:>9} {pct:>5.1f}%")
    tot = sum(g["n"] for g in agg.values())
    tot_tr = sum(g["tr"] for g in agg.values())
    print(f"{'TOTAL':<10} {'':<7} {'':<6} {tot:>8} {'':>7} {'':>8} {'':>7} {tot_tr:>9} "
          f"{100.0 * tot_tr / tot if tot else 0:>5.1f}%")

    rs = collections.Counter(d["role_source"] for d in rows)
    print("\nhow each kept pose was established to be antibody-to-antigen:",
          "  ".join(f"{k}={v}" for k, v in rs.most_common()))
    print(f"\n-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
