"""Synthetic test of cache parsing, duplicate-copy handling and scoring."""

import csv
import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np

from preflight import extract


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(tmp):
    roles = {"A": "heavy", "B": "antigen", "C": "antigen"}
    inp = tmp / "msa_only_jobs/protenix"
    inp.mkdir(parents=True)
    (inp / "x-final-updated.json").write_text(
        json.dumps(
            [
                {
                    "sequences": [
                        {"proteinChain": {"id": [c], "sequence": "A"}} for c in roles
                    ]
                }
            ]
        )
    )
    summary = json.dumps(
        {
            "chain_pair_iptm_chain_ids": ["C", "A", "B"],
            "chain_pair_iptm": [[1, 0.6, 0.9], [0.6, 1, 0.5], [0.9, 0.5, 1]],
        }
    ).encode()
    headers = "data_demo\nloop_\n" + "".join(
        "_atom_site." + s + "\n"
        for s in [
            "label_asym_id",
            "label_seq_id",
            "label_atom_id",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ]
    )
    cif = (
        headers
        + "".join(
            f"{c} 1 N {x} 1 0\n{c} 1 CA {x} 0 0\n{c} 1 C {x + 1} 0 0\n"
            for c, x in [("A", 0), ("B", 5), ("C", -5)]
        )
    ).encode()
    buf = io.BytesIO()
    poses = []
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for i in range(30):
            poses.append(
                {
                    "sample_id": i,
                    "pose_cif": f"{i}.cif",
                    "summary_confidences": f"{i}.json",
                }
            )
            for name, data in [(f"{i}.cif", cif), (f"{i}.json", summary)]:
                item = tarfile.TarInfo(name)
                item.size = len(data)
                tar.addfile(item, io.BytesIO(data))
    zstd = subprocess.check_output(["zstd", "-qc"], input=buf.getvalue())
    gs = []
    for seed in range(500000, 500005):
        dest = tmp / "train_generation/cache" / f"x-s{seed}"
        dest.mkdir(parents=True)
        (dest / "poses.tar.zst").write_bytes(zstd)
        (dest / "verified.json").write_text(
            json.dumps(
                {"input_id": "x", "seed": seed, "pose_archive_sha256": sha(zstd)}
            )
        )
        (dest / "trunk.json").write_text(json.dumps({"poses": poses, "seed": seed}))
        f = io.StringIO()
        w = csv.writer(f)
        w.writerow(
            [
                "seed",
                "instance",
                "ref_chain1",
                "ref_chain2",
                "sample_id",
                "status",
                "dockq",
            ]
        )
        for j in range(30):
            w.writerow([seed, "r1", "A", "B", j, "scored", 0.2])
            w.writerow([seed, "r1", "A", "C", j, "scored", 0.6])
            w.writerow([seed, "r2", "A", "C", j, "scored", 0.8])
            w.writerow([seed, "r2", "A", "B", j, "no_native_contact", ""])
        data = f.getvalue().encode()
        (dest / "interface_scores.csv").write_bytes(data)
        gs.append(
            {
                "input_id": "x",
                "seed": seed,
                "score_sha256": sha(data),
                "split": "train",
                "instances": ["r1", "r2"],
            }
        )
    extract((tmp, gs, roles, tmp))
    with np.load(tmp / "x.npz") as f:
        np.testing.assert_allclose(f["target"], 0.6)
        np.testing.assert_allclose(f["threshold"], 0.75)
        np.testing.assert_allclose(f["iptm"], 0.6)
        assert f["geom"].shape == (300, 10)
        np.testing.assert_allclose(f["geom"][:, 8:], 1)
    print(
        "Archive test passed for 150 synthetic poses, two references, and two identical copies."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        run(Path(td))
