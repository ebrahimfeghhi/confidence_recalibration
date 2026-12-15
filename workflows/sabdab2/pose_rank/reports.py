"""One-winner summaries on frozen scores. No model or epoch selection here."""

import csv
import json

import numpy as np
from scipy.stats import rankdata


def correlation(x, y):
    a, b = [rankdata(t, axis=-1) - (t.shape[-1] + 1) / 2 for t in (x, y)]
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return (a * b).sum(-1) / np.where(denom > 0, denom, np.nan)


def per_input(scores, y, hits):
    if not (
        np.isfinite(scores).all() and np.isfinite(y).all() and np.isfinite(hits).all()
    ):
        raise ValueError("Nonfinite matched scores")
    out = {}
    n = len(y)
    for scope, width in [("pooled", 150), ("within", 30)]:
        x = scores.reshape(-1, width)
        q = y.reshape(-1, width)
        idx = (np.arange(len(x)), x.argmax(1))

        def mean(v):
            return v.reshape(n, -1).mean(1)

        out[scope + "_dockq"] = mean(q[idx])
        for k, cut in enumerate(["23", "49"]):
            out[scope + "_gt" + cut] = mean(hits[:, k].reshape(-1, width)[idx])
        rho = correlation(x, q).reshape(n, -1)
        count = np.isfinite(rho).sum(1)
        out[scope + "_rho"] = np.nansum(rho, 1) / np.where(count, count, np.nan)
    return out


def detailed_report(cache, ids, base, pred, y, group, out, prefix):
    keep = np.isfinite(y).all((1, 2))
    ids = np.array(ids)[keep]
    base, pred, y = base[keep], pred[keep], y[keep]
    grids = []
    for i in ids:
        with np.load(cache / (i + ".npz"), allow_pickle=False) as f:
            grids.append(f["threshold"])
    hits = np.stack(grids)
    a = per_input(base, y, hits)
    b = per_input(pred, y, hits)
    summary = {
        "scored_inputs": len(ids),
        "random_dockq": float(y.mean()),
        "pooled_oracle_dockq": float(y.max((1, 2)).mean()),
        "within_oracle_dockq": float(y.max(2).mean()),
        "changed_winners": int(
            (
                base.reshape(len(y), -1).argmax(1) != pred.reshape(len(y), -1).argmax(1)
            ).sum()
        ),
        "improved": int((b["pooled_dockq"] > a["pooled_dockq"]).sum()),
        "worsened": int((b["pooled_dockq"] < a["pooled_dockq"]).sum()),
    }
    cluster, ix = np.unique([group[i] for i in ids], return_inverse=True)
    summary["groups"] = len(cluster)
    ix = ix.reshape(-1)
    draws = np.random.default_rng(42).integers(
        0, len(cluster), size=(10000, len(cluster))
    )
    for key, x in a.items():
        z = b[key]
        mask = np.isfinite(x) & np.isfinite(z)
        rec = {"n": int(mask.sum())}
        if mask.any():
            delta = z[mask] - x[mask]
            values = np.bincount(ix[mask], weights=delta, minlength=len(cluster))[
                draws
            ].sum(1)
            counts = np.bincount(ix[mask], minlength=len(cluster))[draws].sum(1)
            ci = np.quantile(values[counts > 0] / counts[counts > 0], [0.025, 0.975])
            rec.update(
                anchor=float(x[mask].mean()),
                reranked=float(z[mask].mean()),
                delta=float(delta.mean()),
                ci95=ci.tolist(),
            )
        summary[key] = rec
    with (out / (prefix + "_metrics.csv")).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["input_id", "group"]
            + [arm + "_" + k for arm in ("anchor", "reranked") for k in a]
        )
        for j, i in enumerate(ids):
            w.writerow([i, group[i]] + [arm[k][j] for arm in (a, b) for k in a])
    (out / (prefix + "_metrics.json")).write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(prefix, summary["pooled_dockq"], flush=True)
