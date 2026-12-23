#!/usr/bin/env python
"""COORDINATE READ-OUTS THAT ARE NOT INTERFACE-LEVEL SUMMARIES, extracted once for reuse.

WHY THIS EXISTS. Every selector tested so far collapses the interface to a handful of numbers:
ipTM is one head's scalar, DeepRank-Ab pools a graph to one predicted DockQ, AFilter reports
per-interface Rosetta energies and InterfaceAnalyzer descriptors. All three rank poses within one
trunk at rho ~ 0.07-0.10 while ranking across trunks at 0.20-0.26. That rules out "each scorer is
individually broken" -- an ipTM head, a GNN and Rosetta do not share a blind spot by accident --
but it does NOT rule out "interface-level summarisation is the wrong RESOLUTION for the thing
that varies inside a trunk", which is fine placement under a fixed binding mode. This script
produces the two read-outs that break that confound, both straight from the coordinates:

  1. ENSEMBLE CENTRALITY. Superpose every pose of a structure onto one reference frame built from
     its ANTIBODY chains, then measure each pose's antigen placement as the RMSD of its antigen
     CA atoms to another pose's, in that shared frame. A pose's centrality is its mean distance to
     the other 14 poses of the comparison set. No scorer, no training, no fitted parameter: it
     asks only whether the rest of the ensemble votes for where this pose put the antigen. The
     full 225 x 225 displacement matrix is written out so the within-seed arm (the 15 poses of one
     trunk) and the across-seed arm (one pose from each of 15 trunks) come from the same numbers.

  2. A PER-RESIDUE CONTACT GEOMETRY VECTOR. Per-interface-residue minimum heavy-atom distance to
     the partner chain, summarised in ways that KEEP the spatial detail instead of averaging it
     away: order statistics of the contact rim, counts of residues inside a ladder of distance
     thresholds, a binned histogram of every cross-chain heavy-atom pair distance under 10 A, and
     each residue's deviation from its own trunk's ensemble mean. Exactly 48 numbers, listed in
     FEATURE_BLOCKS below, so the fit downstream can be checked against what was built.

     Paired with it is SUMMARY_FEATURES: the same quantities averaged to four interface-level
     numbers, EVERY ONE OF THEM ALSO PRESENT IN (or a sum over) the 49 -- a summary that held
     something the high-resolution vector lacked would make the pair a comparison of information
     rather than of resolution. That is the internal control -- the high-resolution vector and its own low-
     resolution summary come from one pass over one set of coordinates, so a gap between them is
     resolution and nothing else.

WHAT IT CONTROLS FOR. The antibody-frame superposition is what makes centrality a statement about
ANTIGEN placement rather than about global drift; the mean post-superposition antibody CA RMSD is
reported per interface so a reader can confirm the frame is rigid (if the Fv itself moved, the
quantity would be contaminated). Both arms are read off one shared frame, so within-seed and
across-seed distances are the same kind of number. Every feature is computed from a pose's own
coordinates alone -- no label, no scorer, no other pose -- except the deviation block, which uses
its own trunk's 15 poses and no DockQ. The frame choice is not load-bearing: centrality is also
emitted with the frame restricted to the interface's own antibody chain.

WHAT WOULD FALSIFY THE HYPOTHESIS THIS SERVES. The hypothesis is that resolution is the limit. It
dies if centrality and the 48-vector rank within-trunk poses no better than ipTM, DeepRank-Ab and
AFilter do (rho ~ 0.08), or if the 48-vector does no better than its own 4-number summary. It
survives only if a read-out that keeps spatial detail ranks within a trunk at |rho| well above
0.08 while its summarised form does not.

COHORT. SAbDab, poses (orig 0-4) + (regen 100-109), interfaces with a complete 15 trunks x 15
poses grid of DockQ, then a FIXED random sample of --n-interfaces of them (default 100) and a
split of their structures into two halves for the stability check. The sample and the halves are
written into the output so the analysis step cannot redraw them.

POSE PLUMBING IS IMPORTED IN SPIRIT, NOT GUESSED. Samples 0-4 are the fold's own sample cifs under
poses/<pdb>/<seed>-*/predictions/; samples 100-109 are coordinates in poses_extra/<pdb>/free_<seed>
.npz (base 100) and poses_extra2 (base 105), in the atom order of that seed's sample_0 cif, which
is the contract run_logging/dockq_poses_extra.substitute relies on and deeprank_features.py drives.
Nothing is written into a cif here: the template is read once per seed for topology and the npz
coordinates are used in memory.
"""
import argparse
import collections
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# ONE THREAD PER PROCESS, SET BEFORE NUMPY IS IMPORTED. The parallelism here is one process per
# structure; a BLAS that also threads would multiply 16 workers by a core count nobody asked for
# on a box that is running a GPU generation job and two scoring loops.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

HERE = Path(__file__).resolve().parent
FOLD = (HERE / "../extra_training/training/fold").resolve()
POSE_IDS = np.array([*range(5), *range(100, 110)])
N = len(POSE_IDS)                      # 15 poses per trunk AND 15 trunks per interface
EXTRA_DIRS = [("poses_extra", 100), ("poses_extra2", 105)]

# ---- the per-residue read-out, written out so the fit can be audited against it ---------------
RIM_K = (1, 2, 3, 5, 8, 12, 20, 30)    # order statistics of the per-residue min distance
COUNT_T = (4.0, 4.5, 5.0, 6.0, 8.0, 10.0)
PAIR_EDGES = (0.0, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0)
DEV_Q = (5, 25, 50, 75, 95)
RIM_N = 30                             # residues used for the deviation block, nearest first
SIDES = ("ab", "ag")
# ab_rim1 and ag_rim1 are THE SAME NUMBER -- the global minimum heavy-atom distance between the
# two chains is reachable from either side -- so the antigen side starts at k=2 and the vector
# carries no duplicated column. The "mean" block exists so SUMMARY-4 below is STRICTLY NESTED in
# this vector: without it the summary carried a chain-wide mean distance that the high-resolution
# vector did not have, and the comparison between them would not have been a comparison of
# resolution at all.
FEATURE_BLOCKS = {
    "rim":   [f"ab_rim{k}" for k in RIM_K]
             + [f"ag_rim{k}" for k in RIM_K if k > 1],               # 15
    "count": [f"{s}_n_lt{t:g}" for s in SIDES for t in COUNT_T],     # 12
    "pair":  [f"pair_{PAIR_EDGES[i]:g}_{PAIR_EDGES[i + 1]:g}"
              for i in range(len(PAIR_EDGES) - 1)],                  # 8
    "dev":   [f"{s}_dev_{tag}" for s in SIDES
              for tag in [f"q{q}" for q in DEV_Q] + ["rms"]],        # 12
    "mean":  [f"{s}_mean_all" for s in SIDES],                       # 2
}
FEATURES = [f for block in FEATURE_BLOCKS.values() for f in block]
SUMMARY_FEATURES = ["sum_mean_ab", "sum_mean_ag", "sum_n_pairs_lt5", "sum_mean_absdev"]


# ----------------------------------------------------------------------------------- cohort

def chain_map(roles_csv):
    """pdb -> (ref_chain -> (role, model_chain)). The iface letters are REF names."""
    # REORDERED EXPLICITLY. usecols hands the columns back in FILE order (pdb, model_chain,
    # ref_chain, role), so unpacking the itertuples in the order they were asked for silently
    # keys the map on the model chain -- which is the permutation this whole mapping exists to
    # undo, and it quietly dropped 768 of 1,087 interfaces before this line was fixed.
    r = pd.read_csv(roles_csv, usecols=["pdb", "ref_chain", "model_chain", "role"])
    r = r[["pdb", "ref_chain", "model_chain", "role"]]
    out = collections.defaultdict(dict)
    for pdb, ref, model, role in r.itertuples(index=False):
        out[pdb][ref] = (str(role).strip(), model)
    return out


def interface_chains(roles, interface):
    """(antibody model chain, antigen model chain, every antibody model chain) or None.

    None for the antigen-antigen contacts (27uh_BC, 7stf_CD, ...) and for anything without
    exactly one antibody and one antigen chain: the antibody frame is undefined there, and
    afilter_within_trunk_resolution drops the same interfaces rather than inventing a role.
    """
    pdb, names = interface.split("_", 1)
    tags = roles.get(pdb, {})
    if any(c not in tags for c in names):
        return None
    ab = [m for c in names if (r := tags[c][0]) in ("H", "L") for m in [tags[c][1]]]
    ag = [tags[c][1] for c in names if tags[c][0].startswith("ag")]
    frame = sorted({m for role, m in tags.values() if role in ("H", "L")})
    if len(ab) != 1 or len(ag) != 1 or not frame:
        return None
    return ab[0], ag[0], frame


def cohort(master_csv, roles_csv, n_interfaces, seed):
    """The fixed sample: 15x15 complete sabdab interfaces, one antibody + one antigen chain."""
    cols = ["dataset", "structure", "interface", "seed", "pose", "pose_set", "dockq",
            "iptm", "deeprank_dockq"]
    m = pd.read_csv(master_csv, usecols=cols)
    keep = m.dataset.eq("sabdab") & (
        (m.pose_set.eq("orig") & m.pose.between(0, 4)) |
        (m.pose_set.eq("regen") & m.pose.between(100, 109)))
    m = m[keep].drop(columns=["dataset", "pose_set"]).dropna(subset=["dockq"])

    full = m.groupby(["interface", "seed"]).pose.transform("nunique").eq(N)
    m = m[full]
    complete = m.groupby("interface").seed.nunique()
    m = m[m.interface.isin(complete[complete >= N].index)]
    first = m.groupby("interface").seed.transform(lambda s: s.isin(np.sort(s.unique())[:N]))
    m = m[first].sort_values(["interface", "seed", "pose"]).reset_index(drop=True)

    roles = chain_map(roles_csv)
    chains = {i: interface_chains(roles, i) for i in sorted(m.interface.unique())}
    dropped = sorted(i for i, v in chains.items() if v is None)
    if dropped:
        print(f"dropping {len(dropped)} interface(s) with no unique antibody/antigen split: "
              f"{', '.join(dropped[:8])}{' ...' if len(dropped) > 8 else ''}")
    m = m[m.interface.isin([i for i, v in chains.items() if v is not None])]

    pool = np.array(sorted(m.interface.unique()))
    rng = np.random.default_rng(seed)
    take = pool if n_interfaces <= 0 or n_interfaces >= len(pool) else np.sort(
        rng.choice(pool, size=n_interfaces, replace=False))
    m = m[m.interface.isin(take)].reset_index(drop=True)
    # HALVES ARE SPLIT BY STRUCTURE, not by interface: two interfaces of one complex share all
    # 225 poses, so an interface-wise split would put the same coordinates in both halves and
    # the "stability check" would be checking a copy against itself.
    structs = np.sort(m.structure.unique())
    # ITS OWN STREAM. Drawing this from `rng` made the A/B assignment depend on whether
    # rng.choice ran, so --n-interfaces 0 and --n-interfaces 100 split the shared structures
    # differently for the same --sample-seed.
    order = np.random.default_rng(seed + 1).permutation(len(structs))
    half = {s: ("A" if k < len(structs) / 2 else "B")
            for k, s in enumerate(structs[order])}
    m["half"] = m.structure.map(half)
    print(f"cohort: {m.interface.nunique():,} interfaces, {m.structure.nunique():,} structures, "
          f"{len(m):,} poses (pool was {len(pool):,} interfaces)")
    assert len(m) == m.interface.nunique() * N * N, "cohort is not a stack of 15x15 grids"
    return m, {i: chains[i] for i in m.interface.unique()}


# ------------------------------------------------------------------------------ coordinates

def seed_dir(fold, pdb, seed):
    hits = sorted(glob.glob(str(Path(fold) / "poses" / pdb / f"{seed}-*")))
    return Path(hits[0]) if hits else None


def load_grid(fold, pdb, seeds):
    """(meta, coords[seed, pose, atom, 3]) for one structure's 15x15 grid.

    meta is a frame of chain / residue index / atom name taken from each seed's sample_0 cif, the
    same template dockq_poses_extra.substitute writes the npz coordinates into. The topology of
    every seed is asserted identical to the first seed's, because the npz carries coordinates
    only: a different atom order would silently mix two structures' atoms.
    """
    import gemmi
    meta = None
    tmpl = None
    coords = None
    for si, sd in enumerate(seeds):
        d = seed_dir(fold, pdb, sd)
        if d is None:
            raise FileNotFoundError(f"{pdb} seed {sd}: no pose directory")
        for p in range(5):
            st = gemmi.read_structure(str(d / "predictions" / f"{pdb}_sample_{p}.cif"))
            st.remove_hydrogens()
            rows = [(ch.name, ri, at.name) for ch in st[0]
                    for ri, res in enumerate(ch) for at in res]
            xyz = np.array([[at.pos.x, at.pos.y, at.pos.z] for ch in st[0]
                            for res in ch for at in res], dtype=np.float32)
            if meta is None:
                tmpl = rows
                meta = pd.DataFrame(rows, columns=["chain", "resi", "atom"])
                coords = np.zeros((len(seeds), N, len(rows), 3), dtype=np.float32)
            elif rows != tmpl:
                raise ValueError(f"{pdb} seed {sd} sample {p}: atom order differs from template")
            coords[si, p] = xyz
        for dirname, base in EXTRA_DIRS:
            z = np.load(Path(fold) / dirname / pdb / f"free_{sd}.npz", allow_pickle=True)["coords"]
            if z.shape[1:] != coords.shape[2:]:
                raise ValueError(f"{pdb} seed {sd} {dirname}: {z.shape} atoms vs {coords.shape}")
            k = int(np.where(POSE_IDS == base)[0][0])
            coords[si, k:k + z.shape[0]] = z
    return meta, coords


def kabsch(x, ref):
    """Rotation+translation of x onto ref minimising RMSD over the rows given (x, ref: [n, 3])."""
    xc, rc = x.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((x - xc).T @ (ref - rc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, rc - rot @ xc


def residue_starts(meta, chain):
    """(atom indices of this chain in file order, offsets of each residue's first atom)."""
    idx = np.where(meta.chain.to_numpy() == chain)[0]
    resi = meta.resi.to_numpy()[idx]
    starts = np.concatenate([[0], np.where(np.diff(resi) != 0)[0] + 1])
    return idx, starts


# --------------------------------------------------------------------- the two read-outs

def centrality_matrix(coords, meta, frame_chains, ag_chain):
    """(D[225, 225] antigen CA RMSD in a shared antibody frame, mean antibody CA RMSD).

    Every pose is superposed onto pose (seed 0, sample 0) on the CA atoms of `frame_chains`, so
    all 225 antigen placements live in ONE frame and a within-trunk distance is the same kind of
    number as an across-trunk one. The second return value is the post-superposition antibody CA
    RMSD averaged over poses: the frame's own rigidity, reported rather than assumed.
    """
    ca = meta.atom.to_numpy() == "CA"
    fit = np.where(ca & np.isin(meta.chain.to_numpy(), list(frame_chains)))[0]
    ag = np.where(ca & (meta.chain.to_numpy() == ag_chain))[0]
    if len(fit) < 3 or len(ag) < 1:
        raise ValueError("fewer than 3 antibody CA or no antigen CA")
    flat = coords.reshape(-1, coords.shape[2], 3).astype(np.float64)
    ref = flat[0][fit]
    moved = np.empty((len(flat), len(ag), 3))
    ab_rmsd = np.empty(len(flat))
    for i, x in enumerate(flat):
        rot, shift = kabsch(x[fit], ref)
        moved[i] = x[ag] @ rot.T + shift
        ab_rmsd[i] = np.sqrt(((x[fit] @ rot.T + shift - ref) ** 2).sum(1).mean())
    # sqeuclidean on the flattened coordinates, divided by the atom count, IS the squared RMSD.
    # Materialising the [225, 225, n_atoms, 3] difference tensor instead costs a few hundred MB
    # per worker for a large antigen, for the same numbers.
    sq = cdist(moved.reshape(len(moved), -1), moved.reshape(len(moved), -1),
               "sqeuclidean") / len(ag)
    return np.sqrt(np.maximum(sq, 0)), float(ab_rmsd.mean())


def contact_features(coords, meta, ab_chain, ag_chain):
    """[225, 48] per-residue contact geometry + [225, 4] its interface-level summary.

    Per pose: D is every heavy-atom distance between the two chains; per-residue minima come from
    np.minimum.reduceat over residue boundaries. The 48 numbers are order statistics of those
    minima (rim), counts under a ladder of thresholds, a histogram of the atom-pair distances
    under 10 A, and -- after all poses are in hand -- each residue's deviation from its own
    trunk's 15-pose mean, read at five quantiles plus an RMS. A chain with fewer residues than an
    order statistic asks for repeats its largest value; nothing is imputed from another pose.
    """
    iab, sab = residue_starts(meta, ab_chain)
    iag, sag = residue_starts(meta, ag_chain)
    flat = coords.reshape(-1, coords.shape[2], 3).astype(np.float64)
    n = len(flat)
    permin = {"ab": np.empty((n, len(sab))), "ag": np.empty((n, len(sag)))}
    pair = np.empty((n, len(PAIR_EDGES) - 1))
    for i, x in enumerate(flat):
        d = cdist(x[iab], x[iag])
        permin["ab"][i] = np.minimum.reduceat(d.min(axis=1), sab)
        permin["ag"][i] = np.minimum.reduceat(d.min(axis=0), sag)
        sub = d[d < PAIR_EDGES[-1]]
        pair[i] = np.histogram(sub, bins=PAIR_EDGES)[0]

    cols = {}
    for side in SIDES:
        v = np.sort(permin[side], axis=1)
        for k in RIM_K:
            cols[f"{side}_rim{k}"] = v[:, min(k, v.shape[1]) - 1]
        for t in COUNT_T:
            cols[f"{side}_n_lt{t:g}"] = np.log1p((permin[side] < t).sum(axis=1))
    for j, name in enumerate(FEATURE_BLOCKS["pair"]):
        cols[name] = np.log1p(pair[:, j])
    for side in SIDES:
        cols[f"{side}_mean_all"] = permin[side].mean(axis=1)
    absdev = []
    for side in SIDES:
        g = permin[side].reshape(coords.shape[0], N, -1)
        dev = (g - g.mean(axis=1, keepdims=True)).reshape(n, -1)
        rim = np.argsort(permin[side].mean(axis=0))[:min(RIM_N, permin[side].shape[1])]
        dv = dev[:, rim]
        for q in DEV_Q:
            cols[f"{side}_dev_q{q}"] = np.percentile(dv, q, axis=1)
        cols[f"{side}_dev_rms"] = np.sqrt((dv ** 2).mean(axis=1))
        absdev.append(np.abs(dv).mean(axis=1))
    feat = np.column_stack([cols[f] for f in FEATURES])
    summary = np.column_stack([permin["ab"].mean(axis=1), permin["ag"].mean(axis=1),
                               np.log1p(pair[:, :PAIR_EDGES.index(5.0)].sum(axis=1)),
                               np.mean(absdev, axis=0)])
    return feat, summary


def do_structure(job):
    """One structure: load its grid once, emit rows for each of its sampled interfaces."""
    fold, pdb, seeds, ifaces = job
    t0 = time.monotonic()
    try:
        meta, coords = load_grid(fold, pdb, seeds)
    except (OSError, ValueError, KeyError) as e:                    # noqa: BLE001
        return pdb, None, None, f"{type(e).__name__}: {e}", time.monotonic() - t0

    rows, dmats, dmats_own, failed = [], {}, {}, []
    for interface, (ab, ag, frame) in ifaces.items():
        try:
            d, ab_rmsd = centrality_matrix(coords, meta, frame, ag)
            d_own, _ = centrality_matrix(coords, meta, [ab], ag)
            feat, summary = contact_features(coords, meta, ab, ag)
        except (ValueError, IndexError) as e:                      # noqa: BLE001
            # ONE interface, not the structure: 8 of these complexes carry two interfaces and a
            # return here would silently drop the healthy one with the broken one.
            failed.append(f"{interface}: {type(e).__name__}: {e}")
            continue
        eye = ~np.eye(N, dtype=bool)
        cw = np.array([d[s * N:(s + 1) * N, s * N:(s + 1) * N][eye].reshape(N, N - 1).mean(1)
                       for s in range(N)]).reshape(-1)
        cw_own = np.array([d_own[s * N:(s + 1) * N, s * N:(s + 1) * N][eye]
                           .reshape(N, N - 1).mean(1) for s in range(N)]).reshape(-1)
        f = pd.DataFrame(feat, columns=FEATURES)
        f[SUMMARY_FEATURES] = summary
        f.insert(0, "interface", interface)
        f.insert(1, "seed", np.repeat(seeds, N))
        f.insert(2, "pose", np.tile(POSE_IDS, len(seeds)))
        # MINUS the mean distance, the sign both docstrings define: larger = more central. The
        # raw mean distance written here instead would read -0.09 where the analysis reads +0.09
        # for anyone who correlated this column directly.
        f.insert(3, "centrality_within", -cw)
        f.insert(4, "centrality_within_abchain", -cw_own)
        f.insert(5, "frame_ab_ca_rmsd", ab_rmsd)
        rows.append(f)
        dmats[interface] = d.astype(np.float32)
        dmats_own[interface] = d_own.astype(np.float32)
    if not rows:
        return pdb, None, None, "; ".join(failed) or "no interface", time.monotonic() - t0
    return (pdb, pd.concat(rows, ignore_index=True), (dmats, dmats_own),
            "ok" if not failed else "ok, dropped " + "; ".join(failed), time.monotonic() - t0)


# ------------------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--master", type=Path, default=FOLD / "abag_all_results.csv")
    ap.add_argument("--roles", type=Path, default=FOLD / "chain_roles_all.csv")
    ap.add_argument("--fold", type=Path, default=FOLD)
    ap.add_argument("--n-interfaces", type=int, default=100)
    ap.add_argument("--sample-seed", type=int, default=20261130)
    ap.add_argument("--jobs", type=int, default=16, help="CEILING 20; the box is shared.")
    ap.add_argument("--stem", default="pose_geometry_readouts")
    a = ap.parse_args()
    a.jobs = min(a.jobs, 20)

    labels, chains = cohort(a.master, a.roles, a.n_interfaces, a.sample_seed)
    by_struct = collections.defaultdict(dict)
    seeds_of = {}
    for (structure, interface), g in labels.groupby(["structure", "interface"]):
        seeds = tuple(np.sort(g.seed.unique()))
        # Two interfaces of one complex are scored on the same trunks; if they ever were not, the
        # grid for one of them would be built from the other's seeds, so this is asserted rather
        # than papered over with a union.
        assert seeds_of.setdefault(structure, seeds) == seeds, f"{structure}: seed sets differ"
        by_struct[structure][interface] = chains[interface]
    jobs = [(str(a.fold), s, np.array(seeds_of[s]), ifaces)
            for s, ifaces in sorted(by_struct.items())]
    print(f"{len(jobs)} structures, {a.jobs} workers")

    out, dmats, dmats_own, bad = [], {}, {}, []
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(do_structure, j): j[1] for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            pdb, frame, dm, status, dt = fut.result()
            if frame is None:
                bad.append((pdb, status))
                print(f"  [{k}/{len(jobs)}] {pdb}: {status}")
                continue
            out.append(frame)
            dmats.update(dm[0])
            dmats_own.update(dm[1])
            if k % 10 == 0 or k == len(jobs):
                print(f"  [{k}/{len(jobs)}] {pdb} {dt:.1f}s  elapsed {time.monotonic() - t0:.0f}s")
    if bad:
        print(f"{len(bad)} structure(s) failed: {bad}")
    rows = pd.concat(out, ignore_index=True)
    rows = labels.merge(rows, on=["interface", "seed", "pose"], how="inner")
    assert len(rows) == rows.interface.nunique() * N * N, "lost rows in the join"
    rows.to_csv(HERE / f"{a.stem}.csv.gz", index=False, float_format="%.6g")
    # TWO FRAMES, TWO FILES. The headline frame is every antibody chain of the complex; the
    # second restricts the superposition to the interface's own antibody chain, so the frame
    # choice can be shown not to carry the result rather than argued about.
    np.savez_compressed(HERE / f"{a.stem}_distance_matrices.npz", **dmats)
    np.savez_compressed(HERE / f"{a.stem}_distance_matrices_abchain.npz", **dmats_own)
    print(f"wrote {a.stem}.csv.gz: {len(rows):,} poses, {rows.interface.nunique()} interfaces, "
          f"{rows.structure.nunique()} structures; halves "
          f"{rows.groupby('half').interface.nunique().to_dict()}")
    print(f"frame antibody CA RMSD after superposition: median "
          f"{rows.groupby('interface').frame_ab_ca_rmsd.first().median():.3f} A, "
          f"90th pct {rows.groupby('interface').frame_ab_ca_rmsd.first().quantile(.9):.3f} A")
    print(f"total {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
