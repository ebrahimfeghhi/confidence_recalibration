#!/usr/bin/env python3
"""Refresh Figure 2 native scores and the agreement matrices whose model pairs changed."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
import sys
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohort import ADDITIONAL, COHORT, ORIGINAL, read_paper_table
from pose_files import template_cif, write_pose


POSES = (0, 1, 2, 3, 4, *range(100, 110))
KEY = ["structure", "interface", "seed", "pose"]
UNIT = KEY[:-1]
FOLD = Path("training/fold")
SCORE_COLUMNS = ["dockq", "iptm", "dockq_chains", "iptm_chains"]
GEOMETRY_VERSION = 1


@dataclass(frozen=True)
class Pose:
    structure: str
    seed: int
    pose: int
    pose_kind: str
    pose_path: str
    pose_row: int


def agreement(matrix):
    diagonal = np.diag(matrix)
    return ((matrix.sum(1) - diagonal) + (matrix.sum(0) - diagonal)) / (2 * (len(matrix) - 1))


def matrix_name(interface, seed):
    return f"train__{interface}__{seed}.npz"


def ordered_pairs(rows, roles):
    pairs = []
    for row in rows.itertuples(index=False):
        model_pair = row.dockq_chains.split("+")
        if len(set(model_pair)) != 2 or sorted(model_pair) != sorted(row.iptm_chains.split("+")):
            raise ValueError(f"Native DockQ and ipTM model pairs disagree for {row.interface}/{row.seed}/{row.pose}")
        antigens = [c for c in model_pair if roles.get((row.structure, c), "").startswith("ag")]
        if len(antigens) != 1 or any((row.structure, c) not in roles for c in model_pair):
            raise ValueError(f"No unique antigen in {model_pair} for {row.interface}/{row.seed}/{row.pose}")
        antigen = antigens[0]
        antibody = next(c for c in model_pair if c != antigen)
        pairs.append((antibody, antigen))
    return np.asarray(pairs)


def read_cached(path):
    with np.load(path, allow_pickle=False) as data:
        poses = data["poses"]
        pairs = np.column_stack((np.repeat(data["antibody"].item(), len(poses)), data["antigens"]))
        matrix = data["dockq"]
    expected = (len(POSES), len(POSES))
    if matrix.shape != expected or sorted(poses.tolist()) != list(POSES) or not np.isfinite(matrix).all():
        raise ValueError(f"Invalid cached agreement matrix {path}")
    order = np.argsort(poses)
    return pairs[order], matrix[np.ix_(order, order)]


def verify_pose_path(pose):
    path = Path(pose.pose_path)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative coordinate path {path}")
    if pose.pose < 5:
        root = Path("extra_training") / FOLD / "poses" / pose.structure
        seed_dir = path.parent.parent
        ok = (pose.pose_kind == "original" and pose.pose_row == -1 and seed_dir.parent == root
              and seed_dir.name.startswith(f"{pose.seed}-") and path.parent.name == "predictions"
              and path.name == f"{pose.structure}_sample_{pose.pose}.cif")
    else:
        base, bank = (100, "poses_extra") if pose.pose < 105 else (105, "poses_extra2")
        expected = Path("extra_training") / FOLD / bank / pose.structure / f"free_{pose.seed}.npz"
        ok = pose.pose_kind == "rediffuse" and pose.pose_row == pose.pose - base and path == expected
    if not ok:
        raise ValueError(f"Coordinate path or row does not match the sample ID: {pose}")


def cpu_worker():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def recover_matrix(job):
    source, path, poses, pairs = job
    from dockq_torch import dockq_matrix

    coords_paths = {source / pose.pose_path for pose in poses}
    template = template_cif(FOLD, poses[0].structure, poses[0].seed, source_root=source)
    if template is None:
        raise ValueError(f"No unique coordinate template for {poses[0].structure}/{poses[0].seed}")
    coords_paths.add(template)
    stats = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(coords_paths)]
    fingerprint = sha256(repr((GEOMETRY_VERSION, poses, pairs.tolist(), stats)).encode()).hexdigest()
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if saved["fingerprint"].item() == fingerprint:
                matrix = saved["dockq"]
                if matrix.shape != (len(POSES), len(POSES)) or not np.isfinite(matrix).all():
                    raise ValueError(f"Invalid previously recomputed matrix {path}")
                return agreement(matrix)

    with tempfile.TemporaryDirectory(prefix="pose-cifs-", dir=path.parent) as scratch:
        items = []
        for pose, (antibody, antigen) in zip(poses, pairs, strict=True):
            cif = write_pose(pose, FOLD, Path(scratch), source_root=source)
            if cif is None:
                raise ValueError(f"Cannot materialize {pose}")
            items.append((cif, antibody, antigen))
        matrix = dockq_matrix(items, device="cpu", verbose=False, check_layout=True, distance_chunk=4)
        if matrix.shape != (len(POSES), len(POSES)) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid recomputed agreement matrix {path}")
        temporary = Path(scratch) / "matrix.npz"
        np.savez_compressed(temporary, poses=POSES, model_pairs=pairs, dockq=matrix, fingerprint=fingerprint)
        temporary.replace(path)
    return agreement(matrix)


def load_tables(source, scores_path, unit_filters):
    paper = read_paper_table(source / "paper_v2/pose_agreement_free15_fig2.csv.gz", float_precision="round_trip")
    if unit_filters:
        names = paper.interface + "/" + paper.seed.astype(str)
        missing = set(unit_filters) - set(names)
        if missing:
            raise ValueError(f"Unknown Figure 2 units: {sorted(missing)}")
        paper = paper[names.isin(unit_filters)].reset_index(drop=True)

    grid = read_paper_table(source / "paper_v2/controlled_grid_15x15_free15_final.csv.gz", usecols=[
        *KEY, COHORT, "pose_kind", "pose_path", "pose_row",
    ])
    grid = grid[grid[COHORT] == ORIGINAL].drop(columns=COHORT)
    native = pd.read_csv(scores_path, usecols=[*KEY, *SCORE_COLUMNS], float_precision="round_trip")
    native = native.rename(columns={"dockq": "dockq_new", "iptm": "iptm_new"})

    original = paper.loc[paper[COHORT] == ORIGINAL, [*KEY, "agreement"]].reset_index(names="paper_row")
    original = original.merge(native, on=KEY, how="left", validate="1:1")
    original = original.merge(grid, on=KEY, how="left", validate="1:1")
    missing = original[original.isna().any(axis=1)]
    if len(missing):
        raise ValueError(f"{len(missing)} original-cohort rows lack scores, model pairs or coordinates: "
                         f"{missing[KEY].head().to_dict('records')}")
    if not np.isfinite(original[["dockq_new", "iptm_new"]].to_numpy()).all():
        raise ValueError("Corrected Figure 2 scores must be finite")
    return paper, original


def rebuild(source, scores_path, out, workers, units):
    with scores_path.open("rb") as handle:
        scores_hash = file_digest(handle, "sha256").hexdigest()
    paper, original = load_tables(source, scores_path, units)
    paper.loc[original.paper_row, ["dockq", "iptm"]] = original[["dockq_new", "iptm_new"]].to_numpy()
    paper["model_chains"] = pd.Series(pd.NA, index=paper.index, dtype="string")
    paper["agreement_source"] = np.where(paper[COHORT] == ORIGINAL, "verified_cached_pair", "retained_additional")

    role_path = source / "extra_training" / FOLD / "chain_roles_all.csv"
    roles = {(pdb, chain): role.strip().lower() for pdb, chain, role in
             pd.read_csv(role_path, usecols=["pdb", "model_chain", "role"]).itertuples(index=False, name=None)}
    existing = source / "paper_v2/pose_pair_matrices_free15"
    fresh = out / "changed_matrices"
    fresh.mkdir(parents=True, exist_ok=True)

    jobs, row_indexes = [], []
    unchanged = 0
    for (_, interface, seed), group in original.groupby(UNIT, sort=True):
        name = matrix_name(interface, seed)
        rows = group.sort_values("pose")
        positions = rows.paper_row.to_numpy()
        if tuple(rows.pose) != POSES:
            raise ValueError(f"Incomplete Figure 2 pose set for {interface}/{seed}")
        pairs = ordered_pairs(rows, roles)
        paper.loc[positions, "model_chains"] = ["+".join(pair) for pair in pairs]
        cached_pairs, cached = read_cached(existing / name)
        if not np.allclose(agreement(cached), rows.agreement, atol=1e-6, rtol=0):
            raise ValueError(f"Figure 2 agreement no longer matches its cached matrix: {interface}/{seed}")
        if np.array_equal(cached_pairs, pairs):
            unchanged += 1
            continue

        poses = [Pose(*values) for values in rows[list(Pose.__dataclass_fields__)].itertuples(index=False, name=None)]
        for pose in poses:
            verify_pose_path(pose)
        jobs.append((source, fresh / name, poses, pairs))
        row_indexes.append(positions)

    print(f"{unchanged:,} original-cohort matrices reusable; {len(jobs):,} need checked CPU geometry; "
          f"{int((paper[COHORT] == ADDITIONAL).sum()):,} additional-cohort rows retained", flush=True)
    if jobs:
        batch = 16 * workers
        with ProcessPoolExecutor(max_workers=workers, initializer=cpu_worker) as pool:
            for first in range(0, len(jobs), batch):
                last = min(first + batch, len(jobs))
                for index, values in zip(row_indexes[first:last], pool.map(recover_matrix, jobs[first:last]),
                                         strict=True):
                    paper.loc[index, "agreement"] = values
                    paper.loc[index, "agreement_source"] = "recomputed_model_pair"
                if first // batch % 2 == 0 or last == len(jobs):
                    print(f"{last:,}/{len(jobs):,} changed matrices ready", flush=True)

    with scores_path.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != scores_hash:
            raise ValueError("Corrected scores changed during the rebuild")
    destination = out / "pose_agreement_free15_fig2.csv.gz"
    with tempfile.TemporaryDirectory(prefix="figure2-output-", dir=out) as temp:
        temporary = Path(temp) / destination.name
        paper.to_csv(temporary, index=False, compression="gzip")
        manifest = {
            "scores_path": str(scores_path),
            "source_root": str(source),
            "scores_sha256": scores_hash,
            "matrices_reused": unchanged,
            "matrices_recomputed": len(jobs),
            "rows": paper.agreement_source.value_counts().to_dict(),
        }
        temporary.replace(destination)
        (Path(temp) / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (Path(temp) / "summary.json").replace(out / "summary.json")
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="checkout with the original paper inputs")
    parser.add_argument("--corrected-scores", type=Path, required=True, help="sequence-verified score export")
    parser.add_argument("--output-dir", type=Path, required=True, help="directory outside the source checkout")
    parser.add_argument("--workers", type=int, default=2, help="single-thread CPU workers")
    parser.add_argument("--unit", action="append", help="restrict a canary run to an INTERFACE/SEED")
    args = parser.parse_args()

    source, scores, out = (p.resolve() for p in (args.source_root, args.corrected_scores, args.output_dir))
    if out.is_relative_to(source):
        parser.error("use an output directory outside the source checkout")
    if args.workers < 1:
        parser.error("--workers must be positive")
    rebuild(source, scores, out, args.workers, args.unit)


if __name__ == "__main__":
    main()
