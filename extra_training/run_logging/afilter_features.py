#!/usr/bin/env python
"""AFILTER'S ROSETTA INTERFACE FEATURES FOR EVERY POSE WE HAVE.

WHAT AFILTER DOES (bioRxiv 2026.08.16.745116). Strip hydrogens, rebuild them with Rosetta, find
the interface as any inter-chain heavy-atom pair under 6 A, then take the MEAN per-residue REF2015
energy over the interface residues on the antibody side and again on the antigen side. That gives
two numbers per score term, and the paper's own feature importance puts `Ab_fa_rep` and `Ag_fa_rep`
first by a wide margin -- those two alone reach AUC 0.89 on antibodies. Added on top are the three
InterfaceAnalyzer quantities the paper also reports: shape complementarity, packstat and dG.

WHY NOT DEEPRANK'S `vdw`. DeepRank's edge feature is an UNCAPPED Lennard-Jones term: on a sample
pose its median is -0.079, 78% of edges are attractive and the max is 1.8e9, so no mean of it is
readable and `oracle_clash_cost.py` could only report `frac_out`. REF2015's `fa_rep` is strictly
repulsive AND capped, which is the whole reason AFilter's means behave. This is the feature that
test actually wanted.

NOTHING ABOUT THE POSE PLUMBING IS REIMPLEMENTED. The case enumeration and the chain roles come
from run_logging/deeprank_features.py, and the regenerated poses are substituted into their seed's
template cif by run_logging/dockq_poses_extra.substitute -- both imported, not retyped, so a pose
scored here is byte-for-byte the pose DeepRank was shown.

ONE CSV PER (pdb, antigen, batch), resumable: a case whose csv already exists is skipped, and a
partial csv is extended rather than restarted, because 147k poses do not fit in one sitting.

RUN IT WITH THE AFILTER VENV, which is the only interpreter on the box that has pyrosetta:
  training/runs/afilter/.venv/bin/python -I run_logging/afilter_features.py ...
"""
import argparse
import collections
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))

# The box is shared and the user's ceiling is 90 cores for every CPU job COMBINED. Rosetta is
# single-threaded per pose, so jobs == cores, and a flag over the ceiling is clamped, not honoured.
MAX_CORES = 64

# REF2015's terms with a nonzero weight. The paper says 18; this is the full set of 19, a superset,
# so whichever 18 they used is in here -- including fa_rep, their top feature.
TERMS = ("fa_atr", "fa_rep", "fa_sol", "fa_intra_rep", "fa_intra_sol_xover4", "lk_ball_wtd",
         "fa_elec", "pro_close", "hbond_sr_bb", "hbond_lr_bb", "hbond_bb_sc", "hbond_sc",
         "dslf_fa13", "omega", "fa_dun", "p_aa_pp", "yhh_planarity", "ref", "rama_prepro")

IFACE_CUTOFF = 6.0          # AFilter's interface definition: heavy-atom pair under 6 A

# The 20 canonical amino acids. Anything else in a pose -- UNK above all -- is dropped, both
# because AFilter drops non-amino-acid components and because Rosetta's packer cannot task UNK.
AA3 = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL"
                .split())
COLS = (["pdb", "antigen", "seed", "sample", "n_ab_iface", "n_ag_iface", "total_score"]
        + [f"Ab_{t}" for t in TERMS] + [f"Ag_{t}" for t in TERMS]
        + ["sc_value", "packstat", "dG_separated", "dSASA_int", "nres_int", "delta_unsatHbonds"])

_SF = [None]
_IAM = {}


def init_rosetta():
    import pyrosetta
    if _SF[0] is None:
        # -no_optH false would run optH during pose_from_pdb; the explicit optimizeH below is
        # the paper's step, so the load stays plain and the two cannot disagree.
        pyrosetta.init("-mute all -ignore_unrecognized_res -ignore_zero_occupancy false",
                       silent=True)
        _SF[0] = pyrosetta.get_score_function()        # ref2015
    return _SF[0]


def pose_pdb(src_cif, chains, out_pdb):
    """`src_cif` restricted to `chains`, written as a single-model PDB. write_ensemble, unrolled."""
    import gemmi
    st = gemmi.read_structure(str(src_cif))
    st.setup_entities()
    # AFilter'S PREPROCESSING, both halves of it: ligands, waters and ions are removed, and every
    # hydrogen is stripped so that optimizeH rebuilds all of them under one protonation convention.
    # Our poses carry no hydrogens and usually no heteroatoms, so both are normally no-ops -- they
    # are here because a pose that DOES carry a glycan would otherwise be scored differently from
    # the paper, and because a no-op is cheaper than finding out later which poses had one.
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    model = st[0]
    # UNK IS WHY THE PACKER DIED. Protenix emits UNK for a residue it could not type, and Rosetta
    # DOES recognise UNK -- so -ignore_unrecognized_res leaves it in, and then `optimizeH` exits
    # with `! found_aa_difference` at ResidueLevelTask_.cc:1131 because UNK's allowed types span
    # more than one amino acid. It is also not an amino acid, so AFilter's own preprocessing
    # ("remove non-amino-acid components") drops it. 452 residues of 2brr_C pose500000s0, 13 of
    # them UNK atoms, is the case this was found on.
    for ch in model:
        for i in range(len(ch) - 1, -1, -1):
            if ch[i].name not in AA3:
                del ch[i]
    for i in range(len(model) - 1, -1, -1):
        if len(model[i]) == 0:
            del model[i]
    names = {c.name for c in model}
    if not set(chains) <= names:
        raise ValueError(f"{src_cif} is missing {set(chains) - names}")
    for i in range(len(model) - 1, -1, -1):
        if model[i].name not in chains:
            del model[i]
    with open(out_pdb, "w") as fh:
        for line in st.make_pdb_string().splitlines():
            if line.startswith(("ATOM", "HETATM", "TER")):
                fh.write(line + "\n")
        fh.write("END\n")


def interface_residues(pose, ab_chains, ag_chains):
    """Residue indices whose heavy atoms come within IFACE_CUTOFF of the other side.

    AFilter's definition exactly: any inter-chain heavy-atom distance under 6 A. Heavy atoms only,
    so the hydrogens rebuilt a moment ago cannot change which residues are called interface.
    """
    import numpy as np
    info = pose.pdb_info()
    side, xyz = {}, {}
    for i in range(1, pose.total_residue() + 1):
        ch = info.chain(i)
        if ch in ab_chains:
            s = "ab"
        elif ch in ag_chains:
            s = "ag"
        else:
            continue
        r = pose.residue(i)
        pts = [[r.xyz(j).x, r.xyz(j).y, r.xyz(j).z]
               for j in range(1, r.natoms() + 1) if not r.atom_is_hydrogen(j)]
        if not pts:
            continue
        side[i] = s
        xyz[i] = np.asarray(pts, dtype=np.float64)

    ab = [i for i, s in side.items() if s == "ab"]
    ag = [i for i, s in side.items() if s == "ag"]
    if not ab or not ag:
        return [], []
    # Residue centroids first, so the all-atom distance is only computed for plausible pairs. A
    # residue's atoms lie within ~12 A of its centroid, so 6 + 12 + 12 can never miss a contact.
    cen_ab = np.stack([xyz[i].mean(0) for i in ab])
    cen_ag = np.stack([xyz[i].mean(0) for i in ag])
    rad_ab = np.array([np.linalg.norm(xyz[i] - xyz[i].mean(0), axis=1).max() for i in ab])
    rad_ag = np.array([np.linalg.norm(xyz[i] - xyz[i].mean(0), axis=1).max() for i in ag])
    d = np.linalg.norm(cen_ab[:, None, :] - cen_ag[None, :, :], axis=-1)
    near = d <= (rad_ab[:, None] + rad_ag[None, :] + IFACE_CUTOFF)

    hit_ab, hit_ag = set(), set()
    for a, b in zip(*np.nonzero(near)):
        ia, ib = ab[a], ag[b]
        if ia in hit_ab and ib in hit_ag:
            continue
        if np.linalg.norm(xyz[ia][:, None, :] - xyz[ib][None, :, :], axis=-1).min() \
                <= IFACE_CUTOFF:
            hit_ab.add(ia)
            hit_ag.add(ib)
    return sorted(hit_ab), sorted(hit_ag)


def score_pose(pdb_path, ab_chains, ag_chains):
    """AFilter's 2 x len(TERMS) means plus the three InterfaceAnalyzer quantities."""
    import pyrosetta
    from pyrosetta.rosetta.core.scoring import ScoreType
    from pyrosetta.rosetta.core.pack import optimizeH
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

    sf = init_rosetta()
    pose = pyrosetta.pose_from_pdb(str(pdb_path))
    # THE HYDROGEN REBUILD. pose_from_pdb places ideal hydrogens; optimizeH then picks the proton
    # and hydroxyl orientations that the score function prefers, which is AFilter's "hydrogen
    # packing" step and the reason their fa_rep is not dominated by arbitrary OH rotamers.
    optimizeH(pose, sf)
    total = float(sf(pose))

    ab_i, ag_i = interface_residues(pose, ab_chains, ag_chains)
    out = {"n_ab_iface": len(ab_i), "n_ag_iface": len(ag_i), "total_score": total}
    energies = pose.energies()
    st = {t: getattr(ScoreType, t) for t in TERMS}
    for tag, idx in (("Ab", ab_i), ("Ag", ag_i)):
        if not idx:
            for t in TERMS:
                out[f"{tag}_{t}"] = ""
            continue
        acc = dict.fromkeys(TERMS, 0.0)
        for i in idx:
            emap = energies.residue_total_energies(i)
            for t in TERMS:
                acc[t] += float(emap[st[t]])
        for t in TERMS:
            out[f"{tag}_{t}"] = acc[t] / len(idx)

    iam = _IAM.get("m")
    if iam is None:
        iam = _IAM["m"] = InterfaceAnalyzerMover()
        iam.set_compute_packstat(True)
        iam.set_pack_separated(True)
        iam.set_scorefunction(sf)
    iam.set_interface(f"{''.join(sorted(ab_chains))}_{''.join(sorted(ag_chains))}")
    iam.apply(pose)
    d = iam.get_all_data()
    out["sc_value"] = float(d.sc_value)
    out["packstat"] = float(d.packstat)
    out["dG_separated"] = float(iam.get_separated_interface_energy())
    out["dSASA_int"] = float(iam.get_interface_delta_sasa())
    out["nres_int"] = int(iam.get_num_interface_residues())
    out["delta_unsatHbonds"] = float(iam.get_interface_delta_hbond_unsat())
    return out


def build_case(job):
    """One (pdb, antigen) case, every requested sample of every seed, appended to its own csv."""
    import tempfile
    import numpy as np
    import deeprank_features as DF
    import dockq_poses_extra as DQE

    (case, fold, extra_dirs, samples, out_dir, tag) = job
    pdb, ag, h, l, _nag, rows = case
    ab_chains = [c for c in (h, l) if c]
    prefix = f"{pdb}_{ag}__{tag}"
    out_csv = os.path.join(out_dir, f"{prefix}_afilter.csv")
    started = time.monotonic()
    seeds = {int(r["seed"]) for r in rows}

    have = set()
    if os.path.exists(out_csv):
        with open(out_csv) as fh:
            for r in csv.DictReader(fh):
                try:
                    have.add((int(r["seed"]), int(r["sample"])))
                except (KeyError, TypeError, ValueError):
                    continue

    log = os.path.join(out_dir, "logs", f"{prefix}.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    try:
        orig = DF.orig_cifs(fold, pdb, seeds)
        extra = DF.extra_sources(extra_dirs, pdb) if any(s >= 100 for s in samples) else {}
        tmpl = {seed: p for (seed, s), p in sorted(orig.items()) if s == 0}

        todo = []
        for seed in sorted(seeds):
            for s in samples:
                if (seed, s) in have:
                    continue
                if s < 100:
                    if (seed, s) in orig:
                        todo.append((seed, s, orig[(seed, s)], None))
                elif (seed, s) in extra and seed in tmpl:
                    todo.append((seed, s, tmpl[seed], extra[(seed, s)]))
        if not todo:
            return prefix, 0, len(have), time.monotonic() - started, "cached"

        init_rosetta()
        os.makedirs(out_dir, exist_ok=True)
        new = 0
        with tempfile.TemporaryDirectory(prefix=f"{prefix}-") as td:
            fresh = not os.path.exists(out_csv)
            with open(out_csv, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(COLS))
                if fresh:
                    w.writeheader()
                for seed, s, src, npz in todo:
                    cif = os.path.join(td, f"{pdb}_{seed}_{s}.cif")
                    if npz is None:
                        cif = str(src)
                    else:
                        path, idx = npz
                        DQE.substitute(str(src), np.load(path, allow_pickle=True)["coords"][idx],
                                       cif)
                    pdb_path = os.path.join(td, f"{pdb}_{seed}_{s}.pdb")
                    try:
                        pose_pdb(cif, ab_chains + [ag], pdb_path)
                        rec = score_pose(pdb_path, ab_chains, [ag])
                    except (OSError, ValueError, RuntimeError) as e:
                        # ROSETTA'S STATE IS SUSPECT AFTER A UtilityExitException. The failures
                        # cluster inside a case rather than attaching to particular poses -- a
                        # pose that dies in the pool scores fine on its own in a fresh process --
                        # so the score function and the InterfaceAnalyzer are rebuilt and the pose
                        # tried once more before it is given up on.
                        _SF[0] = None
                        _IAM.clear()
                        try:
                            rec = score_pose(pdb_path, ab_chains, [ag])
                        except (OSError, ValueError, RuntimeError) as e2:
                            with open(log, "a") as lf:
                                lf.write(f"pose{seed}s{s}: {type(e).__name__}: {e} | "
                                         f"retry {type(e2).__name__}: {e2}\n")
                            continue
                    rec.update(pdb=pdb, antigen=ag, seed=seed, sample=s)
                    w.writerow(rec)
                    new += 1
                    if new % 25 == 0:
                        fh.flush()
        return prefix, new, len(have) + new, time.monotonic() - started, "ok"
    except (OSError, ValueError, RuntimeError) as e:
        with open(log, "a") as lf:
            lf.write(f"\n{type(e).__name__}: {e}\n")
        return prefix, 0, len(have), time.monotonic() - started, "failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--roles", default="", help="defaults to <fold>/chain_roles_all.csv")
    ap.add_argument("--results", default="", help="defaults to <fold>/results_with_trunks.csv")
    ap.add_argument("--extra", action="append", default=[],
                    help="DIR:SAMPLE_BASE of a regenerated pose set, repeatable")
    ap.add_argument("--samples", default="0-4")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-dir", default=f"{ROOT}/training/fold/afilter_features")
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-every", type=int, default=10)
    a = ap.parse_args()

    import deeprank_features as DF
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if a.jobs > MAX_CORES:
        print(f"  --jobs {a.jobs} is over the {MAX_CORES} core ceiling; jobs -> {MAX_CORES}")
        a.jobs = MAX_CORES
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"

    samples = DF.parse_samples(a.samples)
    tag = a.tag or a.samples.replace(",", "_")
    extra_dirs = []
    for spec in a.extra:
        d, _, b = spec.rpartition(":")
        extra_dirs.append((d if d else spec, int(b) if b.isdigit() else 100))

    cases = list(DF.enumerate_cases(a.roles or f"{a.fold}/chain_roles_all.csv",
                                    a.results or f"{a.fold}/results_with_trunks.csv"))
    if a.limit:
        cases = cases[:a.limit]
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"{len(cases)} (pdb, antigen) case(s), samples {samples[0]}-{samples[-1]} "
          f"({len(samples)}), tag {tag}, {a.jobs} job(s) -> {a.out_dir}")

    jobs = [(c, a.fold, extra_dirs, samples, a.out_dir, tag) for c in cases]
    done = collections.Counter()
    poses = 0
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = {ex.submit(build_case, j): j[0][0] for j in jobs}
        for n, f in enumerate(as_completed(futs), 1):
            prefix, new, total, dt, status = f.result()
            done[status] += 1
            poses += new
            if n % a.report_every == 0 or status == "failed":
                el = time.monotonic() - t0
                print(f"  [{n}/{len(jobs)}] {prefix} {status} +{new} (={total}) {dt:.0f}s | "
                      f"{poses} pose(s) in {el / 60:.1f} min = {poses / max(el, 1) * 3600:.0f}/h "
                      f"| {dict(done)}", flush=True)
    print(f"DONE {poses} new pose(s) over {len(jobs)} case(s) in "
          f"{(time.monotonic() - t0) / 60:.1f} min  {dict(done)}")


if __name__ == "__main__":
    main()
