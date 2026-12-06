"""Pose-to-pose DockQ matrices for the controlled grid, on the GPU, with the three components.

WHAT THIS PRODUCES. One npz per (split, interface, seed): a 15 x 15 matrix of DockQ, fnat, iRMSD
and LRMSD between every pair of that seed's 15 poses, plus the pose ids and the chain pair each
pose was compared at. 1,088 interfaces x 15 seeds = 16,320 matrices on the free axis.

WHY POSE-TO-POSE AND NOT A GEOMETRIC SPREAD. The question is how much the 15 poses of one seed
disagree with each other, measured independently of the reference structure. DockQ between two
POSES never touches the reference, so it is independent of true DockQ by construction, and it is
the same metric as the target -- "these two poses agree at 0.8" needs no translation, and it needs
no choice of which atoms to measure because DockQ already defines the interface. The alternative,
mean pairwise antibody-frame RMSD, needs that choice and does not share the target's scale.

THE MATRIX IS DIRECTIONAL AND IS STORED THAT WAY. fnat divides by the REFERENCE's contact count
and iRMSD's interface comes from the reference, so M[i, j] != M[j, i]. Symmetrising here would
throw away the one diagnostic that distinguishes "these poses genuinely differ" from "the chain
mapping is wrong": a pair whose two directions disagree wildly is usually the latter. Symmetrise
downstream, where the choice is visible.

THE CHAIN PAIR IS PER POSE, which is the whole reason this is not a one-liner. DockQ lays the
model over whichever copy of a multi-copy antigen fits each pose, so pose 3 of a seed may be
scored at chains A+B and pose 7 at A+C. The grid's `antigen` column already carries that
resolution per pose (four tiers, see build_controlled_grid.py), and the antibody side is the other
half of that pose's model_chains. load_poses asserts that every pose yields the same residue and
atom counts, which is the guard that catches a mapping that silently points at a different
molecule.

POSES ARE MATERIALISED AS CIFS because dockq_torch reads structures with gemmi. Samples 0-4 are
real cifs already on disk; samples 100+ are rows of a coords array in an npz, so they are written
into a copy of that seed's sample_0 cif -- the template supplies topology only and every
coordinate is overwritten, which is exactly what run_logging/dockq_poses_extra.py does for the
DockQ-to-reference pass. Scratch cifs go under --scratch (on /, not the home quota) and are
deleted per seed unless --keep-cifs.

CPU IS THE RIGHT DEVICE HERE, WHICH IS NOT WHAT THE GPU SCRIPT WAS WRITTEN FOR. dockq_torch
exists because the reference DockQ package takes ~13.8 ms per pair and an N = 5,125 matrix is
~100 core-hours; batching that onto a card turns it into minutes. At N = 15 the matmuls are tiny
and the cost is elsewhere entirely. MEASURED, per (interface, seed) unit: 0.272 s materialising
the 15 pose cifs and 0.371 s in load_poses plus the whole matrix on CPU -- both dominated by
gemmi parsing, neither helped by a card. 0.64 s x 16,320 units is 2.9 h single-threaded and about
four minutes at --jobs 40, so the free axis does not need the GPU and nothing has to be paused to
run it. --device cuda still works and is the right choice if this is ever pointed at a pool of
thousands of poses.
"""
import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO = HERE.parent
EXTRA = REPO / "extra_training"


def template_cif(fold, pdb, seed, source_root=REPO):
    """sample_0's cif for this seed -- topology only; every coordinate is overwritten."""
    hits = sorted((source_root / "extra_training" / fold / "poses" / pdb).glob(f"{seed}-*"))
    if len(hits) != 1:
        return None
    p = hits[0] / "predictions" / f"{pdb}_sample_0.cif"
    return p if p.is_file() else None


def write_pose(row, fold, scratch, source_root=REPO):
    """-> a cif path for this pose. Samples 0-4 are already cifs; 100+ live in an npz."""
    src = source_root / row.pose_path
    if row.pose_kind == "original":
        return src if src.is_file() else None
    tmpl = template_cif(fold, row.structure, int(row.seed), source_root=source_root)
    if tmpl is None or not src.is_file():
        return None
    import gemmi
    coords = np.load(src)["coords"][int(row.pose_row)]
    st = gemmi.read_structure(str(tmpl))
    k = 0
    for ch in st[0]:
        for res in ch:
            for at in res:
                if k >= len(coords):
                    return None
                at.pos = gemmi.Position(*(float(x) for x in coords[k]))
                k += 1
    if k != len(coords):
        return None
    out = scratch / f"{row.structure}_{int(row.seed)}_{int(row.pose)}.cif"
    st.make_mmcif_document().write_file(str(out))
    return out


def antibody_chain(antigen, pair):
    """The other half of this pose's model_chains -- whichever side is not the antigen."""
    if not isinstance(pair, str) or "+" not in pair:
        return None
    a, b = pair.split("+", 1)
    return b if a == antigen else (a if b == antigen else None)


def one_unit(job):
    """One (split, interface, seed) -> (key, status). Runs in a worker process."""
    split, iface, seed, pdb, ab, rows, fold, dst, scratch_root, device, keep = job
    # ONE TORCH THREAD PER WORKER. The default is one thread per core in EVERY worker, so 40
    # workers would each try to take the whole box and spend their time in the scheduler.
    import torch
    torch.set_num_threads(1)
    from dockq_torch import dockq_matrix
    work = Path(scratch_root) / f"{split}_{iface}_{int(seed)}"
    work.mkdir(parents=True, exist_ok=True)
    items, poses = [], []
    try:
        for row in rows.itertuples(index=False):
            cif = write_pose(row, fold, work)
            if cif is None:
                continue
            items.append((str(cif), ab, str(row.antigen)))
            poses.append(int(row.pose))
        if len(items) < 2:
            return (split, iface, seed), f"only {len(items)} pose(s) materialised"
        M = dockq_matrix(items, device=device, verbose=False, components=True)
        np.savez_compressed(
            dst, poses=np.asarray(poses), antibody=ab,
            antigens=np.asarray([i[2] for i in items]),
            dockq_true=rows.sort_values("pose").dockq.to_numpy(),
            **{k: (v if v.dtype == bool else v.astype(np.float32)) for k, v in M.items()})
        return (split, iface, seed), "ok"
    except Exception as e:                                       # noqa: BLE001
        return (split, iface, seed), f"{type(e).__name__}: {e}"
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=HERE / "controlled_grid_15x15_free15.csv.gz")
    ap.add_argument("--out", default=HERE / "pose_pair_matrices_free15",
                    help="directory of npz files, one per (split, interface, seed)")
    ap.add_argument("--scratch", default="/tmp/pose_pair_cifs",
                    help="where pose cifs are materialised; on / , not the home quota")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="first N (interface, seed) units only")
    ap.add_argument("--interfaces", default="", help="comma-separated subset")
    ap.add_argument("--keep-cifs", action="store_true")
    ap.add_argument("--jobs", type=int, default=1,
                    help="worker processes. The work is gemmi parsing, so this scales almost "
                         "linearly; keep it inside the box's core budget.")
    ap.add_argument("--report-every", type=int, default=25)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(a.scratch); scratch_root.mkdir(parents=True, exist_ok=True)

    from dockq_torch import dockq_matrix

    d = pd.read_csv(a.grid, usecols=["split", "structure", "interface", "seed", "pose",
                                     "pose_kind", "pose_path", "pose_row", "antigen", "dockq"])
    # model_chains is not in the grid, so the antibody side is recovered from the roles file the
    # same way the grid resolved the antigen: the pose's pair minus its antigen. The grid stores
    # only the antigen, so the antibody is taken as the structure's H chain -- the pair DockQ
    # scored is (antibody, antigen) and the antibody chain does not vary across copies.
    roles = pd.concat([pd.read_csv(EXTRA / p, usecols=["pdb", "model_chain", "role"])
                       for p in ("training/fold/chain_roles_all.csv",
                                 "validation/fold/chain_roles_all83.csv")], ignore_index=True)
    heavy = {p: m for p, m, r in roles.itertuples(index=False) if str(r).strip() == "H"}
    if a.interfaces:
        d = d[d.interface.isin(a.interfaces.split(","))]
    folds = {"train": "training/fold", "val83": "validation/fold"}

    units = list(d.groupby(["split", "interface", "seed"], sort=True))
    if a.limit:
        units = units[:a.limit]
    print(f"{len(units):,} (split, interface, seed) unit(s) -> {out}", flush=True)

    jobs = []
    for (split, iface, seed), g in units:
        dst = out / f"{split}__{iface}__{int(seed)}.npz"
        if dst.exists():                                         # resumable: a done unit is skipped
            continue
        g = g.sort_values("pose")
        ab = heavy.get(g.structure.iloc[0])
        if ab is None or g.antigen.isna().any():
            continue
        jobs.append((split, iface, int(seed), g.structure.iloc[0], ab, g, folds[split],
                     str(dst), str(scratch_root), a.device, a.keep_cifs))
    print(f"{len(jobs):,} to compute, {len(units) - len(jobs):,} already done or unresolvable",
          flush=True)

    done, bad, t0 = 0, 0, time.time()
    with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        futs = [ex.submit(one_unit, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            key, status = f.result()
            if status == "ok":
                done += 1
            else:
                bad += 1
                print(f"  SKIP {key[0]}/{key[1]}/{key[2]}: {status}", flush=True)
            if n % a.report_every == 0:
                el = time.time() - t0
                print(f"  [{n}/{len(jobs)}] {done} written, {bad} skipped | {el/60:.1f} min "
                      f"| eta {(el/n)*(len(jobs)-n)/60:.1f} min", flush=True)
    print(f"DONE {done} written, {bad} skipped in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
