#!/usr/bin/env python3
"""Select the Figure 3 cases and calculate their verified cross-blueprint agreement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohort import COHORT, ORIGINAL, read_paper_table
from pose_files import write_pose
from rebuild_figure2 import FOLD, KEY, POSES, Pose, agreement, cpu_worker, verify_pose_path


@dataclass(frozen=True)
class Case:
    structure: str
    interface: str
    source_seed: int
    target_seed: int
    poses: tuple
    pairs: tuple
    source_iptm: tuple
    target_agreement: tuple


def select_cases(source, agreement_path):
    """Use one case per structure, maximizing the source siblings' native DockQ gap."""
    data = read_paper_table(agreement_path, float_precision="round_trip", dtype={"structure": str})
    data = data[data[COHORT].eq(ORIGINAL)]
    trunks = source / "extra_training" / FOLD / "trunks"
    cases = []
    for structure, target in data.groupby("structure", sort=True):
        best = None
        best_gap = -1.0
        for interface, interface_rows in target.groupby("interface", sort=True):
            candidate = []
            for seed, rows in interface_rows.groupby("seed", sort=True):
                if set(rows.pose) != set(POSES):
                    continue
                if not (trunks / structure / f"free_{seed}.npz").exists():
                    continue
                rows = rows.sort_values("pose")
                candidate.append((seed, rows, rows.agreement.mean(), rows.dockq.mean()))
            for src, siblings, src_agreement, src_quality in candidate:
                h = siblings.loc[siblings.dockq.idxmax()]
                w = siblings.loc[siblings.dockq.idxmin()]
                gap = h.dockq - w.dockq
                if not (src_agreement < .23 and h.dockq > .49 and w.dockq <= .23
                        and gap > best_gap):
                    continue
                for target_seed, target_siblings, target_agreement, target_quality in candidate:
                    if target_seed != src and target_agreement > .49 and target_quality > .49:
                        best = dict(example=structure, group_pair=interface, source_cohort=ORIGINAL,
                                    S=src, T=target_seed, H=int(h.pose), W=int(w.pose),
                                    quality_H=h.dockq, quality_W=w.dockq, quality_gap=gap,
                                    agreement_H_in_S=h.agreement, agreement_W_in_S=w.agreement,
                                    mean_agreement_S=src_agreement,
                                    mean_agreement_T=target_agreement,
                                    mean_quality_S=src_quality, mean_quality_T=target_quality,
                                    score_H_in_S=h.iptm, score_W_in_S=w.iptm,
                                    mean_score_T=target_siblings.iptm.mean())
                        best_gap = gap
                        break
        if best:
            cases.append(best)
    return pd.DataFrame(cases).round(4)


def load_cases(source, case_path, agreement_path, chosen):
    cases = read_paper_table(case_path, dtype={"example": str}, float_precision="round_trip")
    if chosen:
        cases = cases[cases.example.isin(chosen)].reset_index(drop=True)
    if not len(cases) or cases.example.duplicated().any() or not cases[COHORT].eq(ORIGINAL).all():
        raise ValueError("Figure 3 needs one case per example with verified training model pairs")
    grid = read_paper_table(source / "paper_v2/controlled_grid_15x15_free15_final.csv.gz", usecols=[
        *KEY, COHORT, "pose_kind", "pose_path", "pose_row",
    ])
    scores = read_paper_table(agreement_path, float_precision="round_trip")
    idx = [COHORT, *KEY]
    table = scores.merge(grid, on=idx, how="left", validate="1:1").set_index(idx).sort_index()

    jobs = []
    for rec in cases.to_dict("records"):
        structure, interface, S, T, H, W = (rec[k] for k in ("example", "group_pair", "S", "T", "H", "W"))
        if S == T or H == W:
            raise ValueError(f"Figure 3 case has repeated source/target or H/W for {structure}/{interface}")
        source_keys = [(ORIGINAL, structure, interface, S, p) for p in (H, W)]
        target_keys = [(ORIGINAL, structure, interface, T, p) for p in POSES]
        rows = table.loc[source_keys + target_keys].reset_index()
        if rows[["pose_path", "model_chains", "agreement", "iptm"]].isna().any().any():
            raise ValueError(f"Missing verified pose input for {structure}/{interface}")
        poses = tuple(Pose(*v) for v in rows[list(Pose.__dataclass_fields__)].itertuples(index=False, name=None))
        for pose in poses:
            verify_pose_path(pose)
        pairs = tuple(tuple(pair.split("+")) for pair in rows.model_chains)
        if any(len(pair) != 2 or len(set(pair)) != 2 for pair in pairs):
            raise ValueError(f"Invalid model pair for {structure}/{interface}")
        jobs.append(Case(structure, interface, S, T, poses, pairs, tuple(rows.iptm.iloc[:2]),
                         tuple(rows.agreement.iloc[2:])))
    return cases, jobs


def cross_agreement(matrix, expected):
    n = len(POSES) + 2
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError("Cross-agreement matrix must contain both source poses and all 15 target siblings")
    target = agreement(matrix[2:, 2:])
    error = float(np.max(np.abs(target - expected)))
    if error > 1e-5:
        raise ValueError(f"Target sibling agreement differs from Figure 2 by {error:.6g}")
    cross = (matrix[:2, 2:] + matrix[2:, :2].T).mean(1) / 2
    return {
        "cross_agreement_H_T": float(cross[0]),
        "cross_agreement_W_T": float(cross[1]),
        "within_T_agreement_recomputed": float(target.mean()),
        "n_target_poses": len(target),
        "within_T_max_agreement_delta": error,
    }


def one_case(job):
    source, out, case = job
    from dockq_torch import dockq_matrix

    with tempfile.TemporaryDirectory(prefix="case-cifs-", dir=out) as scratch:
        items = []
        for pose, pair in zip(case.poses, case.pairs, strict=True):
            cif = write_pose(pose, FOLD, Path(scratch), source_root=source)
            if cif is None:
                raise ValueError(f"Cannot materialize Figure 3 pose {pose}")
            items.append((cif, *pair))
        matrix = dockq_matrix(items, device="cpu", verbose=False, check_layout=True, distance_chunk=4)
        result = cross_agreement(matrix, case.target_agreement)
    return result


def write_csv(frame, path):
    with tempfile.TemporaryDirectory(prefix="figure3-output-", dir=path.parent) as scratch:
        draft = Path(scratch) / path.name
        frame.to_csv(draft, index=False)
        draft.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="checkout producing the archived scores")
    parser.add_argument("--cases", type=Path, help="existing Figure 3 selection to reproduce")
    parser.add_argument("--agreement", type=Path, required=True, help="the revised Figure 2 agreement table")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2, help="single-thread CPU workers")
    parser.add_argument("--case", action="append", help="example name for a canary run")
    args = parser.parse_args()

    source, out = args.source_root.resolve(), args.output_dir.resolve()
    if out.is_relative_to(source):
        parser.error("use an output directory outside the source checkout")
    if args.workers < 1:
        parser.error("--workers must be positive")
    out.mkdir(parents=True, exist_ok=True)
    case_path = args.cases
    if case_path is None:
        case_path = out / "figure3_cases_selected.csv"
        write_csv(select_cases(source, args.agreement), case_path)
    cases, jobs = load_cases(source, case_path, args.agreement, args.case)
    print(f"{len(jobs)} Figure 3 cases to align", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers, initializer=cpu_worker) as pool:
        geometry = list(pool.map(one_case, ((source, out, case) for case in jobs)))
    agreement_columns = pd.DataFrame(geometry)
    for key in agreement_columns:
        cases[key] = agreement_columns[key]
    write_csv(cases, out / "figure3_cases_xagree.csv")
    summary = {
        "cases": len(cases),
        "target_agreement_max_delta": float(agreement_columns.within_T_max_agreement_delta.max()),
        "agreement_table": str(args.agreement.resolve()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
