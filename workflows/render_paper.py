#!/usr/bin/env python3
"""Render manuscript Figures 1–3 from the corrected paper_v2 inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from paper.cohort import COHORT, ORIGINAL, source_cohort


REPO = Path(__file__).resolve().parents[1]
INPUTS = {
    1: {"--grid": "paper_v2/controlled_grid_15x15_free15_fig1.csv.gz"},
    2: {"--table": "paper_v2/pose_agreement_free15_verified.csv.gz"},
    3: {
        "--cases": "results/figure3_cases.csv",
        "--scores": "results/figure3_scores.csv",
    },
}
FORMATS = {"pdf": b"%PDF-", "png": b"\x89PNG\r\n\x1a\n"}


def verified_figure1_grid(grid, scores, out):
    """Replace the original cohort scores with verified scores for the same poses."""
    index_cols = ("structure", "interface", "seed", "pose")
    fields = (COHORT, *index_cols, "dockq", "iptm")

    def key(row):
        return tuple(row[column] for column in index_cols)

    with scores.open(newline="") as fh:
        verified = {}
        for row in csv.DictReader(fh):
            k = key(row)
            if int(row["pose"]) < 200:
                if k in verified:
                    raise ValueError(f"Duplicate verified score row: {k}")
                verified[k] = row

    seen, counts = set(), Counter()
    grids = defaultdict(lambda: defaultdict(set))
    with gzip.open(grid, "rt", newline="") as src, gzip.open(out, "wt", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in csv.DictReader(src):
            row[COHORT] = source_cohort(row.get(COHORT, row.get("split")))
            k = key(row)
            record_key = (row[COHORT], *k)
            if record_key in seen:
                raise ValueError(f"Duplicate Figure 1 grid row: {record_key}")
            seen.add(record_key)
            if row[COHORT] == ORIGINAL:
                structure, _, seed, sample = k
                fixed = verified.get(k)
                if fixed is None:
                    raise ValueError(f"Figure 1 original-cohort pose is missing from the verified CSV: {k}")
                pose = int(sample)
                path = Path(row["pose_path"])
                if pose < 5:
                    expected = f"{structure}_sample_{pose}.cif"
                    if (path.name != expected or not path.parent.parent.name.startswith(seed + "-")
                            or row["pose_store"] != "poses"):
                        raise ValueError(f"Wrong original pose in Figure 1 grid: {k}")
                    if fixed["iptm_status"] == "verified_original_matrix":
                        summary = path.with_name(f"{structure}_summary_confidence_sample_{pose}.json")
                        if not fixed["iptm_source"].endswith("/" + str(summary)):
                            raise ValueError(f"Figure 1 and verified ipTM use different predictions: {k}")
                else:
                    store, start = ("poses_extra", 100) if pose < 105 else ("poses_extra2", 105)
                    if (row["pose_store"] != store or not 0 <= pose - start < 5
                            or tuple(path.parts[-3:]) != (store, structure, f"free_{seed}.npz")
                            or int(row["pose_row"]) != pose - start):
                        raise ValueError(f"Wrong extra pose in Figure 1 grid: {k}")
                if fixed["iptm_status"] == "no_native_interface":
                    counts["excluded"] += 1
                    continue
                if (not all(0 <= float(fixed[name]) <= 1 for name in ("dockq", "iptm"))
                        or not fixed["dockq_chains"]
                        or fixed["dockq_chains"] != fixed["iptm_chains"]):
                    raise ValueError(f"Figure 1 has no verified score pair: {k}")
                for name in ("dockq", "iptm"):
                    row[name] = fixed[name]
                counts["verified original"] += 1
            else:
                counts["additional"] += 1
            grids[row[COHORT], row["interface"]][row["seed"]].add(int(row["pose"]))
            writer.writerow(row)
    expected_poses = {*range(5), *range(100, 110)}
    if not counts["verified original"]:
        raise ValueError("Figure 1 grid has no original-cohort rows")
    for key, seeds in grids.items():
        if len(seeds) != 15 or any(poses != expected_poses for poses in seeds.values()):
            raise ValueError(f"{key} must retain a complete 15-by-15 pose grid")
    print(f"Figure 1: {counts['verified original']:,} verified original rows, "
          f"{counts['additional']:,} additional-cohort rows, "
          f"{counts['excluded']:,} no-native-interface rows excluded", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="checkout containing the corrected grids and case files")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="directory for rendered PNG and PDF files")
    parser.add_argument("--figures", type=int, nargs="+", choices=INPUTS, default=list(INPUTS),
                        help="figure numbers to render (default: all three)")
    parser.add_argument("--fig1-verified-scores", type=Path,
                        help="use the verified ipTM and DockQ CSV for original-cohort Figure 1 rows")
    parser.add_argument("--fig2-agreement", type=Path,
                        help="rebuilt Figure 2 pose agreement table")
    parser.add_argument("--fig3-cases", type=Path, help="checked cross-agreement case table")
    parser.add_argument("--fig3-scores", type=Path, help="checked cross-blueprint ipTM table")
    parser.add_argument("--draws", type=int, default=1000,
                        help="Figure 1 sampling draws (manuscript default: 1000)")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")

    source = args.source_root.resolve()
    figures = sorted(set(args.figures))
    overrides = {(3, flag): REPO / path for flag, path in INPUTS[3].items()}
    if args.fig2_agreement:
        overrides[2, "--table"] = args.fig2_agreement.resolve()
    if bool(args.fig3_cases) != bool(args.fig3_scores):
        parser.error("use both --fig3-cases and --fig3-scores together")
    if args.fig3_cases:
        overrides[3, "--cases"] = args.fig3_cases.resolve()
        overrides[3, "--scores"] = args.fig3_scores.resolve()
    required = {overrides.get((figure, flag), source / path)
                for figure in figures for flag, path in INPUTS[figure].items()}
    score_path = (args.fig1_verified_scores or
                  REPO / "results/results459_chain_pair_iptm.csv").resolve()
    if 1 in figures or 3 in figures:
        required.add(score_path)
    missing = [str(path) for path in sorted(required) if not path.is_file() or not path.stat().st_size]
    if missing:
        parser.error("missing or empty figure input(s):\n  " + "\n  ".join(missing))

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper-render-", dir=out_dir) as directory:
        staging = Path(directory)
        env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(staging / "matplotlib"))
        products = []
        for figure in figures:
            stem = f"figure{figure}"
            script = REPO / "workflows" / "paper" / f"{stem}.py"
            command = [sys.executable, "-I", "-B", str(script), "--stem", str(staging / stem)]
            for flag, path in INPUTS[figure].items():
                input_path = overrides.get((figure, flag), source / path)
                if figure == 1 and flag == "--grid" and score_path:
                    updated_grid = staging / "figure1_verified_grid.csv.gz"
                    verified_figure1_grid(input_path, score_path, updated_grid)
                    input_path = updated_grid
                command.extend([flag, str(input_path)])
            if figure == 1:
                command.extend(["--draws", str(args.draws)])
            if figure == 3:
                command.extend(["--verified-scores", str(score_path)])
            result = subprocess.run(command, cwd=staging, env=env)
            if result.returncode:
                raise SystemExit(f"Figure {figure} failed with exit status {result.returncode}")
            for suffix, signature in FORMATS.items():
                product = staging / f"{stem}.{suffix}"
                with product.open("rb") as handle:
                    if handle.read(len(signature)) != signature:
                        raise SystemExit(f"Invalid {suffix.upper()} render: {product}")
                products.append(product)

        for product in products:
            destination = out_dir / product.name
            product.replace(destination)
            print(destination)


if __name__ == "__main__":
    main()
