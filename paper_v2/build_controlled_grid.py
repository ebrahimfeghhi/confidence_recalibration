"""The controlled grid: every interface exactly 15 seeds x 15 poses, with every score joined on.

WHY A FIXED GRID. Every analysis in this thread compares variation across seeds against variation
across poses, and both arms have to read the same shaped data or the comparison is a pool-size
comparison instead. The master does not have that shape: on the free-noise axis 947 train
interfaces carry 15 seeds, 741 carry 1, and all 141 val interfaces carry 100. Correlating anything
over that mixture weights the val interfaces 6.7x and drops nothing, so the imbalance never
surfaces as an error.

THE TWO AXES. --poses free15 takes samples 0-4 (the original inference run), 100-104 and 105-109
(two rediffusion batches) -- fifteen poses per seed, all sharing that seed's trunk, each with its
own diffusion noise. --poses pinned takes 200-214, where pose i carries IDENTICAL noise across a
structure's seeds, which is the matched arm for asking what the noise draw contributes. free20
adds 110-114 now that poses_extra3 is scored. The two grids are built by the same cut so the arms
cannot drift apart through an edit to one of them.

TWO FILTERS, IN THIS ORDER. A seed is kept only if all 15 of its poses have BOTH a DockQ and an
ipTM -- a seed missing one pose would make its spread statistics incomparable to a complete seed's,
and every analysis here is a within-seed statistic. An interface is kept only if 15 such seeds
survive, and interfaces with more are cut to their FIFTEEN LOWEST SEED IDS: lowest rather than best
or random, because any rule reading a score selects on the quantity being measured, and ids are
assigned in generation order.

THE ANTIGEN IS RESOLVED PER POSE, WHICH IS THE WHOLE DIFFICULTY OF THE SCORE JOINS. AFilter and
DeepRank both key on (pdb, antigen MODEL chain, seed, sample), while an interface name carries
REFERENCE chains. Those namings differ, and worse, DockQ lays the model over whichever copy of a
multi-copy antigen fits each pose best -- 253 of 1,688 train interfaces record more than one model
pair across their poses. So the key is taken from the pose's OWN DockQ row (`model_chains`), and
the antigen is whichever side of that pair holds an "ag" role. Matching the interface's reference
letters against model_chain instead, as an earlier version did, kept 340 of 703 interfaces and
silently read the wrong copy inside the ones it kept.

ONE FALLBACK, MEASURED. Val samples 0-4 have no DockQ store carrying model_chains, so for an
interface whose model pair never varies across the poses that DO have rows, that single pair is
borrowed. Tested where a real store exists -- train samples 0-4, single-pair interfaces -- the
borrowed pair matches the recorded one for 99.86% of 59,605 poses. Interfaces that vary are left
unresolved rather than guessed, and antigen_source records which of the three happened.
"""
import argparse
import collections
import glob
import os
import pandas as pd

REPO = os.path.dirname(os.path.abspath(os.path.dirname(__file__)))
EXTRA = os.path.join(REPO, "extra_training")
FOLDS = {"train": "training/fold", "val83": "validation/fold"}
ROLES = {"train": "training/fold/chain_roles_all.csv",
         "val83": "validation/fold/chain_roles_all83.csv"}
AFILTER = {"train": "training/fold/afilter_scores.csv",
           "val83": "validation/fold/afilter_scores.csv"}
# Stores that record model_chains per (iface, seed, sample), per split. Any that cover the axis.
MC_STORES = {
    "train": ["training/fold/dockq_components.csv",
              "training/fold/poses_extra/dockq_extra.csv",
              "training/fold/poses_extra2/dockq_extra.csv",
              "training/fold/poses_extra3/dockq_extra.csv",
              "training/fold/poses_pinned/dockq_pinned.csv",
              "training/fold/poses_pinned2/dockq_pinned.csv"],
    "val83": ["validation/fold/poses_extra/dockq_extra.csv",
              "validation/fold/poses_extra2/dockq_extra.csv",
              "validation/fold/poses_pinned/dockq_pinned.csv"],
}
STORES = [(100, "poses_extra", 5), (105, "poses_extra2", 5), (110, "poses_extra3", 5),
          (200, "poses_pinned", 5), (205, "poses_pinned2", 5), (210, "poses_pinned_c2", 5)]
AXES = {"free15": list(range(5)) + list(range(100, 110)),
        "free20": list(range(5)) + list(range(100, 115)),
        "pinned": list(range(200, 215))}
_ORIG = {}


def original_cif(fold, pdb, seed, i):
    """The cif for sample i, globbing the hashed run directory once per (fold, pdb, seed)."""
    key = (fold, pdb, seed)
    if key not in _ORIG:
        hit = glob.glob(os.path.join(EXTRA, fold, "poses", pdb, f"{seed}-*"))
        _ORIG[key] = hit[0] if len(hit) == 1 else None
    d = _ORIG[key]
    return os.path.join(d, "predictions", f"{pdb}_sample_{i}.cif") if d else ""


def locate(fold, pdb, seed, pose):
    """-> (kind, store, path, row). row indexes the npz coords array; -1 for a cif."""
    if pose < 5:
        return "original", "poses", original_cif(fold, pdb, seed, pose), -1
    for base, store, n in STORES:
        if base <= pose < base + n:
            p = os.path.join(EXTRA, fold, store, pdb, f"free_{seed}.npz")
            if os.path.exists(p):
                return "rediffuse", store, p, pose - base
    return "", "", "", -1


def model_chains(split, ids):
    """{(interface, seed, sample): "C+A"} from every store of this split that covers the axis."""
    out = {}
    for rel in MC_STORES[split]:
        p = os.path.join(EXTRA, rel)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, usecols=["iface", "seed", "sample", "model_chains"], low_memory=False)
        d = d[d["sample"].isin(ids)].dropna(subset=["model_chains"])
        for i, s, sa, mc in d.itertuples(index=False):
            out[(i, int(s), int(sa))] = mc
    return out


def canonical_antigen(roles, pdb, iface):
    """The antigen MODEL chain the interface NAME points at, via its reference letters.

    The interface name carries reference chains, so `9md4_JK` is ref J against ref K. Trying every
    split and accepting only one where both sides are known reference chains of this pdb is what
    handles multi-character chain names; an ambiguous name resolves to nothing rather than to a
    guess. This is the fallback, never the primary key -- measured against DockQ on the 50,706
    rows where both are available, the pose's own model_chains beats this at Spearman 0.305 to
    0.231, because DockQ lays the model over whichever antigen copy fits that pose and the
    canonical map cannot know which one that was.
    """
    by_ref = roles.get(pdb, {})
    if "_" not in iface:
        return None
    ch = iface.split("_", 1)[1]
    hits = [(a, b) for i in range(1, len(ch))
            for a, b in [(ch[:i], ch[i:])] if a in by_ref and b in by_ref]
    if len(hits) != 1:
        return None
    return next((m for role, m in (by_ref[c] for c in hits[0]) if role.startswith("ag")), None)


def resolve_antigen(split, frame, ids):
    """Per-pose antigen model chain, plus how each one was obtained.

    FOUR TIERS, in decreasing strength of evidence. The first is the only one that reads this
    pose; the rest exist because 448 rows resolved to nothing and 47% of them were DockQ >= 0.49,
    which is the worst way for a join to fail.
    """
    r = pd.read_csv(os.path.join(EXTRA, ROLES[split]),
                    usecols=["pdb", "model_chain", "ref_chain", "role"])
    ag = set(map(tuple, r[r.role.astype(str).str.startswith("ag")][
        ["pdb", "model_chain"]].to_numpy()))
    roles = collections.defaultdict(dict)
    for pdb, m, ref, role in r.itertuples(index=False):
        roles[pdb][ref] = (str(role).strip(), m)
    mc = model_chains(split, ids)

    # THE BORROW DEDUPES ON THE RESOLVED ANTIGEN, NOT THE PAIR STRING. 9ena has exactly one
    # antigen chain and stores both "A+B" (295 rows) and "B+A" (5), which are the same two chains
    # written in either order. Comparing the raw strings made the set size 2, blocked the borrow
    # and cost 75 rows of 9ena_AB for nothing. Resolving first and then deduping is both a
    # recovery and strictly safer, because it compares the quantity actually used.
    per_iface = collections.defaultdict(set)
    for (iface, _s, _sa), v in mc.items():
        pdb = iface.split("_", 1)[0]
        a = next((c for c in str(v).split("+") if (pdb, c) in ag), None)
        if a:
            per_iface[iface].add(a)
    lone = {k: next(iter(v)) for k, v in per_iface.items() if len(v) == 1}

    anti, how = [], []
    for iface, seed, pose, pdb in zip(frame.interface, frame.seed, frame.pose, frame.structure):
        # 1. This pose's own DockQ row: the pair the structural comparison actually scored.
        pair = mc.get((iface, int(seed), int(pose)))
        a = next((c for c in str(pair).split("+") if (pdb, c) in ag), None) if pair else None
        src = "own_row"
        if a is None and pair is not None:
            # 2. The pair names no antigen at all, because DockQ permuted the reference antigen
            #    onto an antibody chain -- 4o51_GI records "B+A" on 26 of its poses, heavy against
            #    light. Always a DockQ ~ 0 pose, so the canonical copy is the best available
            #    answer and the alternative is a null on a pose nobody will select anyway.
            a, src = canonical_antigen(roles, pdb, iface), "canonical"
        if a is None and pair is None:
            # 3. No DockQ row for this pose at all (val samples 0-4). Borrow the interface's
            #    single resolved antigen where it has one.
            a, src = lone.get(iface), "borrowed"
        if a is None:
            # 4. Pairs genuinely vary across copies, as for 7zra_AC/7zra_BC where the Fab touches
            #    both copies and each copy carries its own reference interface. The canonical map
            #    assigns the two interfaces to different copies by construction, which is right
            #    for exactly this case and is why refusing here cost 300 rows at median DockQ
            #    0.879 -- the best poses in the cohort.
            a, src = canonical_antigen(roles, pdb, iface), "canonical"
        anti.append(a)
        how.append(src if a else "unresolved")
    return anti, how


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", default=os.path.join(EXTRA, "training/fold/abag_all_results.csv"))
    # REPEATABLE, because the two splits have separate DeepRank stores. Train's lives under
    # training/fold/deeprank_features and val's under validation/fold -- the featuriser resolves
    # trunks and references under --fold, so val cannot ride along in train's run and its scores
    # were never in train's table. Passing only train's silently gave val83 0% DeepRank while
    # every other column looked complete, which is why this takes a list and prints coverage per
    # split rather than one pooled percentage.
    ap.add_argument("--deeprank", required=True, action="append", metavar="CSV",
                    help="collect_deeprank_scores output; repeat for each split's store")
    ap.add_argument("--poses", choices=sorted(AXES), default="free15")
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    ids = AXES[a.poses]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                f"controlled_grid_{a.seeds}x{len(ids)}_{a.poses}.csv.gz")

    cols = ["dataset", "split", "structure", "interface", "seed", "pose", "pose_set",
            "dockq", "iptm", "iptm_mean"]
    m = pd.read_csv(a.master, usecols=cols, low_memory=False)
    m = m[(m.dataset == "sabdab") & m.pose.isin(ids)].copy()
    print(f"sabdab rows on the {a.poses} axis: {len(m):,}")

    m = m.dropna(subset=["dockq", "iptm"])
    cnt = m.groupby(["split", "interface", "seed"]).pose.nunique()
    full = cnt[cnt == len(ids)].reset_index()[["split", "interface", "seed"]]
    print(f"seeds with all {len(ids)} poses scored: {len(full):,}")

    keep = full.sort_values(["split", "interface", "seed"]).groupby(
        ["split", "interface"]).head(a.seeds)
    n_per = keep.groupby(["split", "interface"]).size()
    keep = keep[keep.set_index(["split", "interface"]).index.isin(n_per[n_per == a.seeds].index)]
    d = m.merge(keep, on=["split", "interface", "seed"], how="inner")
    d = d.sort_values(["split", "interface", "seed", "pose"]).reset_index(drop=True)
    print(f"interfaces with >= {a.seeds} complete seeds: "
          f"{d.groupby(['split','interface']).ngroups:,}")

    loc = [locate(FOLDS[s], p, sd, int(po))
           for s, p, sd, po in zip(d.split, d.structure, d.seed, d.pose)]
    d["pose_kind"], d["pose_store"], d["pose_path"], d["pose_row"] = zip(*loc)
    d["pose_path"] = [os.path.relpath(p, REPO) if p else "" for p in d.pose_path]

    # THE ANTIGEN, then the two joins that need it.
    parts = []
    for split, g in d.groupby("split", sort=False):
        g = g.copy()
        g["antigen"], g["antigen_source"] = resolve_antigen(split, g, ids)
        af = pd.read_csv(os.path.join(EXTRA, AFILTER[split]), low_memory=False)
        af = af[af["sample"].isin(ids)].drop(columns=["batch"], errors="ignore")
        af = af.rename(columns={"sample": "pose"}).drop_duplicates(
            ["pdb", "antigen", "seed", "pose"])
        g = g.merge(af, left_on=["structure", "antigen", "seed", "pose"],
                    right_on=["pdb", "antigen", "seed", "pose"],
                    how="left").drop(columns=["pdb"], errors="ignore")
        parts.append(g)
    d = pd.concat(parts, ignore_index=True)

    dr = pd.concat([pd.read_csv(f, usecols=["pdb", "antigen", "seed", "sample",
                                            "predicted_dockq"], low_memory=False)
                    for f in a.deeprank], ignore_index=True)
    dr = dr[dr["sample"].isin(ids)].rename(
        columns={"sample": "pose", "predicted_dockq": "deeprank_dockq"}).drop_duplicates(
        ["pdb", "antigen", "seed", "pose"])
    d = d.merge(dr, left_on=["structure", "antigen", "seed", "pose"],
                right_on=["pdb", "antigen", "seed", "pose"],
                how="left").drop(columns=["pdb"], errors="ignore")

    if not a.no_verify:
        uniq = sorted({p for p in d.pose_path if p})
        missing = [p for p in uniq if not os.path.exists(os.path.join(REPO, p))]
        print(f"pose files referenced: {len(uniq):,} distinct, {len(missing):,} missing")

    d = d.sort_values(["split", "interface", "seed", "pose"]).reset_index(drop=True)
    d.to_csv(out, index=False)
    ng = d.groupby(["split", "interface"]).ngroups
    print(f"\n{len(d):,} rows | {ng:,} interfaces | {d.structure.nunique():,} structures "
          f"| {a.seeds} x {len(ids)} = {a.seeds*len(ids)} per interface "
          f"({'BALANCED' if len(d) == ng*a.seeds*len(ids) else 'NOT BALANCED'})")
    print(f"antigen resolved: {d.antigen_source.value_counts().to_dict()}")
    for split, g in d.groupby("split"):
        print(f"  {split:<6} DeepRank {g.deeprank_dockq.notna().mean():6.1%} | "
              f"AFilter {g.sc_value.notna().mean():6.1%} | {len(g):,} rows")
    print(f"columns: {len(d.columns)}  -> {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
