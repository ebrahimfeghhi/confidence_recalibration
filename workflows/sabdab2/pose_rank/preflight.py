"""Read-only adapter for frozen SAbDab2 bundles. Default run caches four Train inputs."""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import gemmi
import numpy as np

from contacts import contacts, make_pool

AA = "ACDEFGHIKLMNPQRSTVWYX"
SEEDS = list(range(500000, 500005))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_cif(blob, roles, seqs):
    tab = gemmi.cif.read_string(blob.decode()).sole_block()
    cols = tab.find(
        "_atom_site.",
        [
            "label_asym_id",
            "label_seq_id",
            "label_atom_id",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
        ],
    )
    el = tab.find_values("_atom_site.type_symbol")
    # Chain names and per-chain sequence positions define a stable order.
    points = {}
    for i, row in enumerate(cols):
        chain = gemmi.cif.as_string(row[0])
        atom = gemmi.cif.as_string(row[2])
        elem = el[i] if len(el) else atom.lstrip("0123456789")[:1]
        if elem.upper() in ("H", "D"):
            continue
        key = (chain, int(row[1]) - 1)
        residue = points.setdefault(key, {})
        check(atom not in residue, "Repeated atom in prediction")
        residue[atom] = [float(row[k]) for k in (3, 4, 5)]
    ordered = [(ch, k) for ch in sorted(seqs) for k in range(len(seqs[ch]))]
    check(set(ordered) == set(points), "Check CIF positions against input sequences")
    atom_arrays = [np.array([points[r][a] for r in ordered]) for a in ("N", "CA", "C")]
    heavy = np.array([xyz for k in ordered for xyz in points[k].values()])
    owner = np.repeat(np.arange(len(ordered)), [len(points[r]) for r in ordered])
    ab = np.array([roles[c] != "antigen" for c, _ in ordered])
    aa = np.array(
        [AA.index(seqs[c][k]) if seqs[c][k] in AA else 20 for c, k in ordered]
    )
    equiv = {}
    ids = np.array(
        [equiv.setdefault((roles[c], seqs[c], k), len(equiv)) for c, k in ordered]
    )
    return contacts(*atom_arrays, heavy, owner, ab, aa, ids)


def read_scores(blob, roles):
    summary = json.loads(blob)
    axis = summary["chain_pair_iptm_chain_ids"]
    check(
        len(set(axis)) == len(axis) and set(axis) == set(roles),
        "Confidence axes differ",
    )
    a = np.array([roles[c] != "antigen" for c in axis])
    m = np.asarray(summary["chain_pair_iptm"], float)
    check(m.shape == (len(a), len(a)) and np.isfinite(m).all(), "Invalid ipTM matrix")
    return np.max(m[np.ix_(a, ~a)])


def read_bundle(folder, group, roles, seqs):
    meta = json.loads((folder / "trunk.json").read_text())
    receipt = json.loads((folder / "verified.json").read_text())
    check(
        receipt["input_id"] == group["input_id"]
        and receipt["seed"] == meta["seed"] == group["seed"],
        "Bundle mismatch",
    )
    names = {
        r[k]: (int(r["sample_id"]), k)
        for r in meta["poses"]
        for k in ("pose_cif", "summary_confidences")
    }
    check(
        len(names) == 60 and {v[0] for v in names.values()} == set(range(30)),
        "Incomplete pose grid",
    )
    arc = folder / "poses.tar.zst"
    with arc.open("rb") as f:
        check(
            hashlib.file_digest(f, "sha256").hexdigest()
            == receipt["pose_archive_sha256"],
            "Pose hash mismatch",
        )
    records = [None] * 30
    scores = np.full(30, np.nan)
    with subprocess.Popen(["zstd", "-qdc", str(arc)], stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for entry in tar:
                    if entry.name not in names:
                        continue
                    i, field = names.pop(entry.name)
                    payload = tar.extractfile(entry).read()
                    if field == "pose_cif":
                        records[i] = read_cif(payload, roles, seqs)
                    else:
                        scores[i] = read_scores(payload, roles)
            proc.stdout.read()
        except BaseException:
            proc.kill()
            raise
        check(proc.wait() == 0 and not names, "Incomplete archive")
    return scores, records


def labels(folder, g):
    raw = (folder / "interface_scores.csv").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == g["score_sha256"], "Labels changed")
    allowed = set(g["instances"])
    vals = defaultdict(dict)
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode())):
        if row["instance"] not in allowed:
            continue
        check(
            int(row["seed"]) == g["seed"]
            and row.get("input_id", g["input_id"]) == g["input_id"],
            "Label provenance",
        )
        seen.add(row["instance"])
        if row["status"] == "no_native_contact":
            continue
        check(row["status"] == "scored", "Bad label status")
        k = (row["instance"], row["ref_chain1"], row["ref_chain2"])
        j = int(row["sample_id"])
        check(j not in vals[k], "Duplicate target")
        vals[k][j] = float(row["dockq"])
        check(0 <= vals[k][j] <= 1, "DockQ outside [0,1]")
    check(seen == allowed, "Missing labels")
    for v in vals.values():
        check(set(v) == set(range(30)), "Incomplete labels")
    return {k: np.array([v[j] for j in range(30)]) for k, v in vals.items()}


def extract(job):
    prep, gs, roles, out = job
    name = gs[0]["input_id"]
    path = out / (name + ".npz")
    if path.is_file():
        return
    cache = prep / "train_generation/cache"
    file = prep / "msa_only_jobs/protenix" / (name + "-final-updated.json")
    (data,) = json.loads(file.read_bytes())
    seqs = {
        s["proteinChain"]["id"][0]: s["proteinChain"]["sequence"]
        for s in data["sequences"]
    }
    check(
        set(roles) == set(seqs)
        and set(roles.values()) <= {"heavy", "light", "antigen"},
        "Chain role mismatch",
    )
    scores = []
    records = []
    ys = []
    for g in gs:
        folder = cache / f"{name}-s{g['seed']}"
        iptm, features = read_bundle(folder, g, roles, seqs)
        scores.append(iptm)
        records.extend(features)
        ys.append(labels(folder, g))
    check(all(y.keys() == ys[0].keys() for y in ys), "Interfaces vary across seeds")
    refs = sorted({k[0] for k in ys[0]})
    target = np.full((5, 30), np.nan)
    threshold = np.full((2, 5, 30), np.nan)
    if refs:
        # Threshold success is computed BEFORE averaging scores over interfaces.
        for t, cutoff in enumerate((0.23, 0.49)):
            for i, y in enumerate(ys):
                threshold[t, i] = np.mean(
                    [
                        np.mean([y[k] > cutoff for k in y if k[0] == ref], axis=0)
                        for ref in refs
                    ],
                    axis=0,
                )
        target = np.stack(
            [
                np.mean(
                    [np.mean([y[k] for k in y if k[0] == ref], axis=0) for ref in refs],
                    axis=0,
                )
                for y in ys
            ]
        )
        check(
            np.isfinite(target).all() and target.min() >= 0 and target.max() <= 1,
            "Invalid target",
        )
    elif gs[0]["split"] == "train":
        raise ValueError("Unscored fitting input")
    pool = make_pool(np.stack(scores), records)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f, **pool, target=target, threshold=threshold, split=gs[0]["split"]
        )
    os.replace(tmp, path)


def jobs(manifest, out, full):
    raw = manifest.read_bytes()
    check(
        hashlib.sha256(raw).hexdigest()
        == "fa98b5c78a91b36be84d937306c526f3dcef84bb19a37b902e57e86b3d09da2e",
        "Wrong first-run manifest SHA-256",
    )
    m = json.loads(raw)
    prep = Path(m["release"]) / "fold_preflight"
    groups = defaultdict(list)
    for g in m["groups"]:
        check(g["split"] in ("train", "val"), "Unexpected split")
        groups[g["input_id"]].append(g)
    check(
        len(groups) == 2499
        and sum(gs[0]["split"] == "val" for gs in groups.values()) == 364,
        "Unexpected cohort",
    )
    ids = (
        sorted(groups)
        if full
        else sorted(k for k, g in groups.items() if g[0]["split"] == "train")[:4]
    )
    rolemap = defaultdict(dict)
    with (prep / "msa_only_jobs/chain_roles.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["input_id"] not in groups:
                continue
            d = rolemap[r["input_id"]]
            check(
                d.setdefault(r["model_chain"], r["role"]) == r["role"],
                "Conflicting roles",
            )
    code = b"".join(
        Path(__file__).with_name(f).read_bytes()
        for f in ["preflight.py", "contacts.py", "pose_rank.py"]
    )
    tag = hashlib.sha256(raw + code).hexdigest()[:16]
    dest = out / tag
    dest.mkdir(exist_ok=True, parents=True)
    print("Destination", dest, flush=True)
    result = []
    for i in ids:
        gs = sorted(groups[i], key=lambda g: g["seed"])
        check(
            [g["seed"] for g in gs] == SEEDS and len({g["split"] for g in gs}) == 1,
            "Unexpected seed/split grouping",
        )
        check(
            all(set(g["instances"]) == set(gs[0]["instances"]) for g in gs),
            "Reference disagreement",
        )
        result.append((prep, gs, rolemap[i], dest))
    return result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--manifest", required=True, type=Path)
    a.add_argument("--out", type=Path, default=Path("geometry_cache"))
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--full", action="store_true")
    args = a.parse_args()
    tasks = jobs(args.manifest, args.out, args.full)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, _ in enumerate(pool.map(extract, tasks), 1):
            if i % 50 == 0 or i == len(tasks):
                print(
                    i,
                    "cached or reused",
                    round(time.perf_counter() - start, 1),
                    "seconds",
                    flush=True,
                )
