"""Fit the entire frozen Train split once and evaluate Val and random-500 Train every epoch."""

import argparse
import csv
import json
import shutil
from pathlib import Path
from time import monotonic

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
    check(
        len(set(train_ids)) == len(train_ids) and len(set(val_ids)) == len(val_ids),
        "Duplicate inputs",
    )
    check(
        random500 is not None
        and set(random500) <= set(train_ids)
        and len(set(random500)) == len(random500) > 0,
        "Invalid diagnostic inputs",
    )
    out.mkdir(parents=True, exist_ok=False)
    t = labels(cache, train_ids, "train")
    val_y = labels(cache, val_ids, "val")
    diag_y = labels(cache, random500, "train")
    print(
        "Train / Val / Train diagnostic",
        len(train_ids),
        len(val_ids),
        len(random500),
        flush=True,
    )
    schedule = fit(
        Pools(cache, train_ids),
        t,
        [group[i] for i in train_ids],
        device=device,
        batch_size=batch_size,
        use_support=use_support,
        epochs=12,
    )
    history = []
    best = -np.inf
    began = monotonic()
    for epoch, model, loss in schedule:
        fit_s = monotonic() - began
        print("Fit", epoch, loss, "seconds", round(fit_s, 2), flush=True)
        folder = out / f"epoch_{epoch:02d}"
        folder.mkdir()
        torch.save(
            {
                "state": model.state_dict(),
                "strength": 1.0,
                "use_support": use_support,
                "epoch": epoch,
            },
            folder / "model.pt",
        )
        row = {"epoch": epoch, "train_loss": loss, "fit_seconds": fit_s}
        for prefix, ids, y in [
            ("val", val_ids, val_y),
            ("train500", random500, diag_y),
        ]:
            start = monotonic()
            base, pred = [], []
            for pool in Pools(cache, ids):
                base.append(pool["iptm"])
                pred.append(score(model, pool))
            base, pred = np.stack(base), np.stack(pred)
            if prefix == "val":
                evaluate(base, pred, y, group, folder, ids)
            else:
                np.savez_compressed(
                    folder / "train500_scores.npz",
                    inputs=np.array(ids),
                    baseline=base,
                    corrected=pred,
                    target=y,
                )
            detailed_report(cache, ids, base, pred, y, group, folder, prefix)
            report = json.loads((folder / f"{prefix}_metrics.json").read_text())
            row[prefix + "_seconds"] = monotonic() - start
            for key in (
                "pooled_dockq",
                "within_dockq",
                "pooled_rho",
                "within_rho",
                "pooled_gt23",
                "pooled_gt49",
                "within_gt23",
                "within_gt49",
            ):
                row[prefix + "_" + key] = report[key].get("reranked")
            row[prefix + "_anchor"] = report["pooled_dockq"]["anchor"]
        history.append(row)
        with (out / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if row["val_pooled_dockq"] > best:
            best = row["val_pooled_dockq"]
            chosen = epoch
            shutil.copyfile(folder / "model.pt", out / "best.pt")
        decision = {
            "completed_epochs": epoch,
            "best_epoch": chosen,
            "best_val_top1": best,
            "anchor_val_top1": row["val_anchor"],
            "strength": 1.0,
            "slope": float(model.slope.cpu()),
            "seed": 42,
            "use_support": use_support,
            "batch_size": batch_size,
            "cache": str(cache.resolve()),
            "torch": str(torch.__version__),
            "device": str(device),
            "train_inputs": len(train_ids),
            "val_inputs": len(val_ids),
            "diagnostic_inputs": len(random500),
        }
        (out / "decision.json").write_text(
            json.dumps(decision, indent=2, allow_nan=False) + "\n"
        )
        print(
            "Completed",
            epoch,
            "best Val epoch",
            chosen,
            "pooled top-1",
            best,
            flush=True,
        )
        began = monotonic()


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
        required=True,
        help="Frozen random-500 JSON checked every epoch",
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
