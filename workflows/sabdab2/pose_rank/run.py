"""Select a residual strength on inner Train, refit and evaluate frozen Val once."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

from fit import fit, score
from preflight import check, jobs
from reports import detailed_report


def groups(tasks):
    prep = tasks[0][0]
    links = {}
    with (prep / "msa_only_jobs/instances.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                links[row["instance"]] = (row["ab_ag_cluster"], row["pdb_id"])
    parent = {}

    def root(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    result = {}
    for _, gs, _, _ in tasks:
        g = gs[0]
        a = ("input", g["input_id"])
        for name in g["instances"]:
            k, p = links[name]
            check(k and p, "Missing source identity")
            for b in [("cluster", k), ("pdb", p)]:
                ra, rb = root(a), root(b)
                parent[max(ra, rb)] = min(ra, rb)
        result[g["input_id"]] = a
    return {k: str(root(x)) for k, x in result.items()}


def partition(ids, group):
    # Deterministic inner validation on whole groups, excluding very large groups.
    sizes = Counter(group[k] for k in ids)
    options = sorted(k for k, v in sizes.items() if v <= len(ids) * 0.10)
    rng = np.random.default_rng(42)
    rng.shuffle(options)
    held = set()
    for k in options:
        held.add(k)
        if sum(sizes[g] for g in held) >= len(ids) * 0.12:
            break
    check(len(held) > 0 and len(held) < len(sizes), "Check group partition")
    return [k for k in ids if group[k] not in held], [
        k for k in ids if group[k] in held
    ]


class Pools:
    def __init__(self, cache, ids):
        self.cache, self.ids = cache, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with np.load(self.cache / (self.ids[index] + ".npz"), allow_pickle=False) as f:
            return {key: f[key] for key in ["index", "geom", "aa", "iptm"]}


def labels(cache, ids, split):
    out = []
    for i in ids:
        with np.load(cache / (i + ".npz"), allow_pickle=False) as f:
            check(str(f["split"]) == split, "Split changed")
            out.append(f["target"])
    return np.stack(out)


def metrics(pred, y):
    check(
        pred.shape == y.shape and np.isfinite(pred).all() and np.isfinite(y).all(),
        "Invalid score or label array",
    )
    n = len(pred)
    selected = y.reshape(n, -1)[np.arange(n), pred.reshape(n, -1).argmax(1)]
    by_seed = np.take_along_axis(y, pred.argmax(2, keepdims=True), axis=2).mean((1, 2))
    a, b = [rankdata(t, axis=2) - (pred.shape[2] + 1) / 2 for t in (pred, y)]
    d = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
    rho = (a * b).sum(2) / np.where(d > 0, d, np.nan)
    count = np.isfinite(rho).sum(1)
    return np.stack(
        [selected, by_seed, np.nansum(rho, axis=1) / np.where(count, count, np.nan)],
        axis=1,
    )


def evaluate(base, pred, y, group, folder, ids):
    check(np.isfinite(base).all() and np.isfinite(pred).all(), "Invalid scores")
    mask = np.isfinite(y).all((1, 2))
    check(
        mask.sum() == len(y) - 1 and np.isnan(y[~mask]).all(),
        "Expected one unscored Val input",
    )
    names = np.array(ids)[mask]
    a, b = metrics(base[mask], y[mask]), metrics(pred[mask], y[mask])
    np.savez_compressed(
        folder / "val_scores.npz",
        inputs=np.array(ids),
        baseline=base,
        corrected=pred,
        target=y,
    )
    with (folder / "val_by_input.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "input_id",
                "cluster",
                "base_top1",
                "base_within_top1",
                "base_within_rho",
                "new_top1",
                "new_within_top1",
                "new_within_rho",
            ]
        )
        for i, x, z in zip(names, a, b, strict=True):
            w.writerow([i, group[i], *x, *z])
    print("Pooled top-1, within-seed top-1, within-seed rho (150-pose context)")
    print("Anchor", np.nanmean(a, 0), "Corrected", np.nanmean(b, 0))
    g, ix = np.unique([group[k] for k in names], return_inverse=True)
    ix = ix.reshape(-1)
    rng = np.random.default_rng(42)
    d = b[:, 0] - a[:, 0]
    values = np.bincount(ix, weights=d)
    counts = np.bincount(ix)
    draws = rng.integers(0, len(g), size=(10000, len(g)))
    interval = np.quantile(values[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975])
    print("Paired pooled gain", d.mean(), "cluster bootstrap 95% interval", interval)


def train(
    cache,
    train_ids,
    val_ids,
    group,
    out,
    device,
    batch_size,
    use_support=True,
    random500=None,
):
    check(
        not ({group[k] for k in train_ids} & {group[k] for k in val_ids}),
        "Shared Train/Val group",
    )
    inner, dev = partition(train_ids, group)
    out.mkdir(parents=True, exist_ok=False)

    def run(ids):
        return fit(
            Pools(cache, ids),
            labels(cache, ids, "train"),
            [group[i] for i in ids],
            device=device,
            batch_size=batch_size,
            use_support=use_support,
        )

    y = labels(cache, dev, "train")
    grid = (0.0, 0.25, 0.5, 1.0)
    history = []
    print("Inner Fit/Dev", len(inner), len(dev), flush=True)
    for epoch, model, loss in run(inner):
        print("Fit", epoch, loss, flush=True)
        if epoch not in (4, 8, 12):
            continue
        torch.save(model.state_dict(), out / f"inner_e{epoch:02d}.pt")
        s = float(model.slope.cpu())
        base = []
        pred = []
        for pool in Pools(cache, dev):
            base.append(pool["iptm"] * s)
            pred.append(score(model, pool))
        base = np.stack(base)
        pred = np.stack(pred)
        for strength in grid:
            p = base + strength * (pred - base)
            perf = float(metrics(p, y)[:, 0].mean())
            history.append([perf, strength, epoch])
            print("Dev", epoch, strength, perf, flush=True)
    _, strength, chosen = max(history, key=lambda t: (t[0], -t[1], -t[2]))
    decision = {
        "epochs": chosen,
        "strength": strength,
        "dev": dev,
        "dev_grid": history,
        "use_support": use_support,
        "batch_size": batch_size,
        "seed": 42,
        "cache": str(cache.resolve()),
        "torch": str(torch.__version__),
        "device": str(device),
    }
    (out / "decision.json").write_text(json.dumps(decision, indent=2))
    print("Selected epoch and multiplier", chosen, strength, flush=True)
    # Preserve the 12-epoch schedule during refit. Only take the chosen checkpoint.
    for epoch, model, loss in run(train_ids):
        print("Refit", epoch, loss, flush=True)
        if epoch == chosen:
            break
    torch.save(
        {"state": model.state_dict(), "strength": strength, "use_support": use_support},
        out / "model.pt",
    )
    base = []
    pred = []
    for pool in Pools(cache, val_ids):
        base.append(pool["iptm"])
        pred.append(score(model, pool, strength))
    y = labels(cache, val_ids, "val")
    evaluate(np.stack(base), np.stack(pred), y, group, out, val_ids)
    detailed_report(
        cache, val_ids, np.stack(base), np.stack(pred), y, group, out, "val"
    )
    if random500 is not None:
        anchor, corrected = [], []
        for pool in Pools(cache, random500):
            anchor.append(pool["iptm"])
            corrected.append(score(model, pool, strength))
        train_y = labels(cache, random500, "train")
        detailed_report(
            cache,
            random500,
            np.stack(anchor),
            np.stack(corrected),
            train_y,
            group,
            out,
            "train500",
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("geometry_cache"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--train500",
        type=Path,
        help="Frozen random-500 JSON for a final fitting diagnostic",
    )
    ap.add_argument("--no-support", action="store_true")
    args = ap.parse_args()
    tasks = jobs(args.manifest, args.cache, True)
    group = groups(tasks)
    cache = tasks[0][-1]

    def split(name):
        return [t[1][0]["input_id"] for t in tasks if t[1][0]["split"] == name]

    check(
        all((cache / (i + ".npz")).is_file() for i in group),
        "Run preflight.py --full first",
    )
    random500 = None
    if args.train500:
        import hashlib

        cohort = json.loads(args.train500.read_text())
        random500 = sorted(set(cohort["input_ids"]))
        check(
            cohort["source_manifest_sha256"]
            == hashlib.sha256(args.manifest.read_bytes()).hexdigest()
            and len(random500) == 500
            and set(random500) <= set(split("train")),
            "Invalid random-500 plan",
        )
        check(
            {
                ref
                for t in tasks
                if t[1][0]["input_id"] in set(random500)
                for ref in t[1][0]["instances"]
            }
            == set(cohort["instances"]),
            "Train references disagree",
        )
    train(
        cache,
        split("train"),
        split("val"),
        group,
        args.output,
        args.device,
        args.batch_size,
        not args.no_support,
        random500=random500,
    )
