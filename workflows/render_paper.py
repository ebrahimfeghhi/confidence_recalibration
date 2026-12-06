#!/usr/bin/env python3
"""Render manuscript Figures 1–3 from the corrected paper_v2 inputs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
INPUTS = {
    1: {"--grid": "paper_v2/controlled_grid_15x15_free15_fig1.csv.gz"},
    2: {"--table": "paper_v2/pose_agreement_free15_fig2.csv.gz"},
    3: {
        "--cases": "extra_training/docs/cross_blueprint_cases_xagree.csv",
        "--scores": "extra_training/docs/cross_blueprint_case_scores.csv",
        "--roles": "extra_training/training/fold/chain_roles_all.csv",
        "--dockq-store": "extra_training/training/fold/dockq_components.csv",
    },
}
FORMATS = {"pdf": b"%PDF-", "png": b"\x89PNG\r\n\x1a\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="checkout containing the corrected grids and case files")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="directory for rendered PNG and PDF files")
    parser.add_argument("--figures", type=int, nargs="+", choices=INPUTS, default=list(INPUTS),
                        help="figure numbers to render (default: all three)")
    parser.add_argument("--draws", type=int, default=1000,
                        help="Figure 1 sampling draws (manuscript default: 1000)")
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")

    source = args.source_root.resolve()
    figures = sorted(set(args.figures))
    required = {source / path for figure in figures for path in INPUTS[figure].values()}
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
            script = REPO / "paper_v2" / f"{stem}.py"
            command = [sys.executable, "-I", "-B", str(script), "--stem", str(staging / stem)]
            for flag, path in INPUTS[figure].items():
                command.extend([flag, str(source / path)])
            if figure == 1:
                command.extend(["--draws", str(args.draws)])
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
