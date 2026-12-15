"""Tiny synthetic end-to-end model selection and refit test."""

import tempfile
from pathlib import Path

import numpy as np

from run import train
from test_pose_rank import example


def test_workflow():
    rng = np.random.default_rng(38)
    ids = [f"x{i}" for i in range(28)]
    group = {k: k for k in ids}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for i, k in enumerate(ids):
            x = rng.random((5, 30))
            d = rng.uniform(2.0, 8.0, size=(5, 30))
            y = 0.3 * x + 0.7 * (d < 5)
            if i == len(ids) - 1:
                y[:] = np.nan
            np.savez(
                root / (k + ".npz"),
                **example(x, d),
                target=y,
                threshold=np.stack([y > 0.23, y > 0.49]),
                split="train" if i < 24 else "val",
            )
        train(
            root, ids[:24], ids[24:], group, root / "out", "cpu", 4, random500=ids[:4]
        )
        assert (root / "out/val_metrics.json").exists()
        assert (root / "out/train500_metrics.json").exists()
        with np.load(root / "out/val_scores.npz") as f:
            assert f["corrected"].shape == (4, 5, 30)
            assert np.isfinite(f["corrected"]).all()
        assert len((root / "out/val_by_input.csv").read_text().splitlines()) == 4
    print("Synthetic workflow passed.")


if __name__ == "__main__":
    test_workflow()
