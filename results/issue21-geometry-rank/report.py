"""Analyze the saved geometry-ranker predictions without additional model inference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


METRICS = ("pooled_dockq", "pooled_gt23", "pooled_gt49", "pooled_rho",
           "within_dockq", "within_gt23", "within_gt49", "within_rho")


def read_json(path):
    return json.loads(path.read_text())


def bootstrap(x, group):
    valid = np.isfinite(x)
    if not valid.any():
        return None
    _, inverse = np.unique(group, return_inverse=True)
    n_groups = inverse.max() + 1
    sums = np.bincount(inverse[valid], weights=x[valid], minlength=n_groups)
    counts = np.bincount(inverse[valid], minlength=n_groups)
    draws = np.random.default_rng(42).integers(0, n_groups, (10_000, n_groups))
    denom = counts[draws].sum(1)
    sampled = sums[draws].sum(1)[denom > 0] / denom[denom > 0]
    return [float(v) for v in np.quantile(sampled, [.025, .975])]


def correlation(x, y):
    a, b = (rankdata(values, axis=-1, method="average") - (values.shape[-1] + 1) / 2
            for values in (x, y))
    denom = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a * b).sum(axis=-1), denom, out=np.full_like(denom, np.nan), where=denom > 0)


def seed_average(x):
    n = np.isfinite(x).sum(1)
    return np.divide(np.nansum(x, axis=1), n, out=np.full(len(x), np.nan), where=n > 0)


def score_set(folder, stem):
    prefix = "val" if stem == "val" else "train500"
    with np.load(folder / f"{prefix}_scores.npz", allow_pickle=False) as archive:
        ids, a, b, y = (archive[key] for key in ("inputs", "baseline", "corrected", "target"))
        if prefix == "train500":
            epoch = int(archive["epoch"])
        else:
            epoch = int(folder.name.split("_")[-1])
    if len(set(ids)) != len(ids) or a.shape != b.shape or b.shape != y.shape or a.shape[1:] != (5, 30):
        raise ValueError(f"Invalid candidate grid for {folder}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Nonfinite predictions for {folder}")
    valid = np.isfinite(y).all((1, 2))
    n = 363 if prefix == "val" else 500
    if (len(ids) != (364 if prefix == "val" else 500) or valid.sum() != n
            or not np.isnan(y[~valid]).all()):
        raise ValueError(f"Unexpected label exclusions for {folder}")
    report = read_json(folder / f"{prefix}_metrics.json")
    with (folder / f"{prefix}_metrics.csv").open() as f:
        groups = {r["input_id"]: r["group"] for r in csv.DictReader(f)}
    group = np.array([groups[key] for key in ids[valid]])
    if len(groups) != n or report["groups"] != len(set(group)):
        raise ValueError("Group counts disagree")
    return epoch, ids[valid], a[valid], b[valid], y[valid], group, report


def mse(scores, labels):
    diff = np.asarray(scores, dtype=np.float64) - labels
    diff -= diff.mean(axis=(1, 2), keepdims=True)
    return (diff**2).mean(axis=(1, 2))


def diagnostic(dataset, output, label):
    epoch, ids, a, b, y, group, report = dataset
    index = np.arange(len(y))
    ay, by, yy = (v.reshape(len(v), 150) for v in (a, b, y))
    sa, sb = ay.argmax(1), by.argmax(1)
    delta = yy[index, sb] - yy[index, sa]
    changed = sa != sb
    same_seed = changed & (sa // 30 == sb // 30)
    other_seed = changed & ~same_seed
    np.testing.assert_allclose(delta.mean(), report["pooled_dockq"]["delta"], atol=1e-12)

    def switches(mask):
        return dict(count=int(mask.sum()), mean_delta=float(delta[mask].mean()) if mask.any() else None,
                    contribution=float(delta[mask].sum() / len(delta)))

    arm_rho_a, arm_rho_b = correlation(a, y), correlation(b, y)
    valid_a, valid_b = np.isfinite(arm_rho_a), np.isfinite(arm_rho_b)
    common = valid_a & valid_b
    common_a = seed_average(np.where(common, arm_rho_a, np.nan))
    common_b = seed_average(np.where(common, arm_rho_b, np.nan))
    paired_seeds = dict(mismatched_seed_groups=int(np.count_nonzero(valid_a ^ valid_b)),
                        common_valid_seed_groups=int(common.sum()),
                        matched_inputs=int(np.isfinite(common_a).sum()),
                        anchor_undefined=int((~valid_a).sum()), reranked_undefined=int((~valid_b).sum()),
                        anchor_pooled_undefined=int(np.count_nonzero(~np.isfinite(correlation(ay, yy)))),
                        reranked_pooled_undefined=int(np.count_nonzero(~np.isfinite(correlation(by, yy)))))
    if np.isfinite(common_a).any():
        paired_seeds.update(anchor=float(np.nanmean(common_a)), reranked=float(np.nanmean(common_b)),
                            delta=float(np.nanmean(common_b-common_a)),
                            ci95=bootstrap(common_b-common_a, group))

    clusters, ix = np.unique(group, return_inverse=True)
    sums = np.bincount(ix, weights=delta)
    counts = np.bincount(ix)
    loo = (delta.sum() - sums) / (len(delta) - counts)
    summary = dict(epoch=epoch, scored=len(ids), groups=len(clusters),
                   winner=dict(changed=int(changed.sum()), unchanged=int((~changed).sum()),
                               improved=int((delta > 0).sum()), worsened=int((delta < 0).sum()),
                               changed_equal=int((changed & (delta == 0)).sum()),
                               same_seed=switches(same_seed), different_seed=switches(other_seed)),
                   undefined_correlations=paired_seeds,
                   cluster_sensitivity=dict(equal_cluster=float((sums/counts).mean()),
                                            leave_one_min=float(loo.min()), leave_one_max=float(loo.max())))
    baselines = []
    for scope in ("pooled", "within"):
        axis = report[f"{scope}_dockq"]
        oracle = report[scope + "_oracle_dockq"]
        gap = oracle - axis["anchor"]
        baselines.append(dict(scope=scope, random=report["random_dockq"], anchor=axis["anchor"],
                              reranked=axis["reranked"], oracle=oracle, headroom=gap,
                              percent_headroom=100 * axis["delta"] / gap if gap > 0 else None))
    summary["baselines"] = baselines
    with (output / f"{label}-per-input.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["input_id", "merged_group", "anchor_seed", "anchor_sample", "reranked_seed",
                         "reranked_sample", "anchor_dockq", "reranked_dockq", "dockq_delta"])
        for i in range(len(ids)):
            writer.writerow([ids[i], group[i], 500000 + sa[i]//30, sa[i]%30,
                             500000 + sb[i]//30, sb[i]%30, yy[i, sa[i]], yy[i, sb[i]], delta[i]])
    return summary, delta


def online_anchor(cache, manifest):
    groups, targets, scores = {}, [], []
    m = read_json(manifest)
    for row in m["groups"]:
        if row["split"] == "train":
            groups[row["input_id"]] = None
    for key in groups:
        with np.load(cache / f"{key}.npz", allow_pickle=False) as pool:
            scores.append(pool["iptm"])
            targets.append(pool["target"])
    x, y = np.stack(scores), np.stack(targets)
    xflat, yflat = x.reshape(len(x), -1), y.reshape(len(x), -1)
    return dict(pooled_dockq=float(yflat[np.arange(len(y)), xflat.argmax(1)].mean()),
                within_dockq=float(np.take_along_axis(y, x.argmax(2, keepdims=True), axis=2).mean()),
                pooled_rho=float(np.nanmean(correlation(xflat, yflat))),
                within_rho=float(np.nanmean(seed_average(correlation(x, y)))))


def figures(output, trajectory, anchors, distributions, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = np.arange(1, 13)
    layers = ("pooled_dockq", "within_dockq", "pooled_rho", "within_rho")
    titles = ("Pooled top-1 DockQ", "Within-seed top-1 DockQ", "Pooled Spearman", "Within-seed Spearman")
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.7), sharex=True)
    for row, (source, cohort, color) in enumerate(
            (("online_train_", "Online Train", "#39748C"), ("val_", "Val", "#5A3889"))):
        for col, (key, title) in enumerate(zip(layers, titles, strict=True)):
            panel = ax[row, col]
            values = [item[source + key] for item in trajectory]
            panel.plot(epochs, values, color=color, marker="o", markersize=4, label=cohort)
            panel.axhline(anchors[row][key], color="#4F5660", linestyle="--", lw=1, label="Native iPTM")
            panel.axvline(best, color="#B2AE9D", lw=1.2, label="Selected epoch")
            panel.scatter([best, 12], [values[best - 1], values[-1]], s=45,
                          facecolors="white", edgecolors=color, linewidths=1.5, zorder=5)
            panel.spines[["right", "top"]].set_visible(False)
            panel.grid(axis="y", alpha=.15)
            if row == 0:
                panel.set_title(title, loc="left", fontsize=11)
            if col == 0:
                panel.set_ylabel(cohort)
            panel.set_xticks([1, 3, 5, 7, 9, 12])
    handles, labels = ax[1, 0].get_legend_handles_labels()
    fig.legend(handles[1:], labels[1:], loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(.97, .97))
    fig.suptitle("Geometry reranker through 12 epochs", x=.058, y=.96, ha="left", fontweight="bold")
    fig.supxlabel("Epoch")
    fig.text(.058, .028, "Within-seed ranking selects among 30 poses using features from all 150.",
             fontsize=9, color="#444B55")
    fig.subplots_adjust(left=.06, right=.98, top=.87, bottom=.14, wspace=.34, hspace=.26)
    fig.savefig(output / "training-and-validation.png", dpi=170, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    ax[0].plot(epochs, [r["train_loss"] for r in trajectory], color="#39748C", marker="o", ms=3)
    ax[0].set_title("Online Train · weighted loss", loc="left")
    ax[1].plot(epochs, [r["val_centered_mse"] for r in trajectory], color="#5A3889",
               marker="o", ms=3, label="Reranked")
    ax[1].axhline(trajectory[0]["val_anchor_centered_mse"], linestyle="--", color="#4F5660",
                  label="Calibrated iPTM")
    ax[1].set_title("Val · unweighted centered MSE", loc="left")
    ax[1].legend(loc="best", frameon=False, fontsize=8)
    for panel in ax:
        panel.axvline(best, color="#B2AE9D", lw=1.2)
        panel.set_xticks([1, 4, 8, 12])
        panel.set_xlabel("Epoch")
        panel.spines[["right", "top"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output / "centered-loss.png", dpi=170, facecolor="white")
    plt.close(fig)

    fig, axs = plt.subplots(1, len(distributions), figsize=(5.4 * len(distributions), 3.9),
                            sharex=True, sharey=True, squeeze=False)
    span = max(max(abs(v)) for _, v in distributions)
    bins = np.linspace(-max(span, .02), max(span, .02), 32)
    for ax, (epoch, values) in zip(axs[0], distributions, strict=True):
        ax.hist(values, bins=bins, weights=np.full(len(values), 100/len(values)), color="#8166A1")
        ax.axvline(0, color="#4F5660", linestyle="--", linewidth=1)
        ax.axvline(values.mean(), color="#341D51", linewidth=1.5, label=f"Mean {values.mean():+.4f}")
        ax.set_title(f"Val epoch {epoch}")
        ax.set_xlabel("Reranked minus anchor top-1 DockQ")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["right", "top"]].set_visible(False)
    axs[0, 0].set_ylabel("Scored inputs (%)")
    fig.tight_layout()
    fig.savefig(output / "paired-val-dockq-changes.png", dpi=170, facecolor="white")
    plt.close(fig)


def run(run_dir, ready, out):
    out.mkdir(parents=True, exist_ok=True)
    decision = read_json(run_dir / "decision.json")
    fit = read_json(run_dir.parent / "fit-complete.json")
    if decision["completed_epochs"] != 12 or decision["train500_epoch"] != decision["best_epoch"]:
        raise ValueError("Selection or Train diagnostic epoch is inconsistent")
    with (run_dir / "history.csv").open() as file:
        trajectory = [{key: (int(value) if key == "epoch" else float(value)) if value else None for key, value in r.items()}
                      for r in csv.DictReader(file)]
    if [int(r["epoch"]) for r in trajectory] != list(range(1, 13)):
        raise ValueError("Expected exactly twelve completed epochs")
    best = decision["best_epoch"]
    data = [score_set(run_dir / f"epoch_{i:02d}", "val") for i in range(1, 13)]
    val_top1 = [item[-1]["pooled_dockq"]["reranked"] for item in data]
    if best != int(np.argmax(val_top1)) + 1:
        raise ValueError("Saved best is not the earliest maximum of unrounded Val pooled top-1")
    val_ids, baseline, labels = (data[0][i] for i in (1, 2, 4))
    for row, dataset in zip(trajectory, data, strict=True):
        _, ids, a, b, y, _, report = dataset
        if not np.array_equal(ids, val_ids) or not np.array_equal(a, baseline) or not np.array_equal(y, labels):
            raise ValueError("Val identities, anchor or targets changed across checkpoints")
        row["val_centered_mse"] = float(mse(b, y).mean())
        row["val_anchor_centered_mse"] = float(mse(a * decision["slope"], y).mean())
    selected = [("val-best", data[best-1])]
    if best != 12:
        selected.append(("val-final", data[-1]))
    train = score_set(run_dir / "best_train500", "train500")
    if train[0] != best:
        raise ValueError("Random-500 epoch differs from the selected Val epoch")
    selected.append(("train500-best", train))
    summaries, scorecard, distributions = {}, [], []
    for name, dataset in selected:
        summary, change = diagnostic(dataset, out, name)
        summaries[name] = summary
        if name.startswith("val"):
            distributions.append((summary["epoch"], change))
        for key in METRICS:
            scorecard.append(dict(cohort=name, epoch=summary["epoch"], metric=key, **dataset[-1][key]))
    for rows, filename in ((trajectory, "trajectory.csv"), (scorecard, "scorecard.csv")):
        with (out / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    cache_report = read_json(run_dir.parent / "ready.json")
    val_anchor = {key: data[0][-1][key]["anchor"] for key in
                  ("pooled_dockq", "within_dockq", "pooled_rho", "within_rho")}
    train_anchor = online_anchor(Path(decision["cache"]), ready / "first-run/manifest.json")
    figures(out, trajectory, (train_anchor, val_anchor), distributions, best)
    summary = dict(decision=decision, fit=fit, cache=cache_report, validation=summaries,
                   train_minus_val_gain=float(train[-1]["pooled_dockq"]["delta"] -
                                              data[best-1][-1]["pooled_dockq"]["delta"]),
                   median_fit_seconds=float(np.median([r["fit_seconds"] for r in trajectory])),
                   median_val_seconds=float(np.median([r["val_seconds"] for r in trajectory])))
    (out / "analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"epochs": 12, "best": best, "best_pooled": data[best-1][-1]["pooled_dockq"],
                      "final_pooled": data[-1][-1]["pooled_dockq"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "ready", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.run, args.ready, args.output)
