"""Check full-Train updates, both reports and checkpoints on every epoch."""

import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run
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
        # Confirm exactly one fit call with all inputs. Monitor optimizer batches only.
        batches = []
        import fit as trainer

        collate = trainer.collate

        def tracking(pools, *args, **kwargs):
            if len(pools) > 1:
                batches.extend(float(x["iptm"][0, 0]) for x in pools)
            return collate(pools, *args, **kwargs)

        with (
            patch.object(run, "fit", wraps=run.fit) as spy,
            patch.object(trainer, "collate", side_effect=tracking),
        ):
            train(
                root,
                ids[:24],
                ids[24:],
                group,
                root / "out",
                "cpu",
                4,
                random500=ids[:4],
            )
            assert spy.call_count == 1 and spy.call_args.args[0].ids == ids[:24]
        assert len(batches) == 12 * 24
        expected = sorted(float(x["iptm"][0, 0]) for x in run.Pools(root, ids[:24]))
        for i in range(12):
            assert sorted(batches[24 * i : 24 * i + 24]) == expected
        out = root / "out"
        history = list(csv.DictReader((out / "history.csv").read_text().splitlines()))
        assert len(history) == 12
        for n in range(1, 13):
            folder = out / f"epoch_{n:02d}"
            for k in ("val", "train500"):
                assert (folder / f"{k}_metrics.json").is_file()
                with np.load(folder / f"{k}_scores.npz") as f:
                    assert f["corrected"].shape == (4, 5, 30)
                    assert np.isfinite(f["corrected"]).all()
            assert (folder / "model.pt").is_file()
            assert len((folder / "val_by_input.csv").read_text().splitlines()) == 4
        best = int(
            max(history, key=lambda row: float(row["val_pooled_dockq"]))["epoch"]
        )
        assert json.loads((out / "decision.json").read_text())["best_epoch"] == best
        assert (out / "best.pt").read_bytes() == (
            out / f"epoch_{best:02d}" / "model.pt"
        ).read_bytes()
    print("Synthetic workflow passed.")


if __name__ == "__main__":
    test_workflow()
