"""Measure Val ranking gains by screened Train antigen similarity from saved predictions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REF = ["input_id", "instance"]
INTERFACE = REF + ["ref_chain1", "ref_chain2"]
SEED = INTERFACE + ["seed"]
POSE = SEED + ["sample_id"]
SIMILARITY = "best_screened_antigen_TM_min"
BINS = ("<0.5", "[0.5,0.7)", "≥0.7")
METRICS = ("rho_gain", "within_gain", "pooled_gain")
CHECKPOINTS = ("Full head 1e-3 e4", "Full head 1e-4 e2", "Triangle LoRA e1")
SCORE_COLUMNS = ("dockq", "cached_shipped_iptm", "iptm")
IDENTITY = POSE + ["model_chain1", "model_chain2", "status", "mapping_method",
                   "dockq", "cached_shipped_iptm"]
SEEDS = tuple(range(500000, 500005))


def frozen_val(manifest, neighbors):
    records = json.loads(manifest.read_text())["groups"]
    val = [record for record in records if record["split"] == "val"]
    keys = pd.DataFrame([(row["input_id"], ref, int(row["seed"]))
                         for row in val for ref in row["instances"]],
                        columns=REF + ["seed"])
    if keys.duplicated().any() or len(keys) != 2510:
        raise ValueError("Unexpected frozen Val reference/seed coverage")
    coverage = keys.groupby(REF)["seed"].agg(lambda x: tuple(sorted(x)))
    if not coverage.map(lambda x: x == SEEDS).all():
        raise ValueError("A frozen reference does not have all five expected seeds")
    ref_map = keys[REF].drop_duplicates()
    if len(ref_map) != 502 or not ref_map.instance.is_unique or ref_map.input_id.nunique() != 364:
        raise ValueError("Expected one mapping for 502 Oxford references and 364 model inputs")
    neighbor = pd.read_csv(neighbors, dtype={"INSTANCE": str, "ab_ag_cluster": str})
    if len(neighbor) != 502 or not neighbor.INSTANCE.is_unique:
        raise ValueError("Expected 502 unique Oxford references in the Issue 20 CSV")
    merged = ref_map.merge(neighbor.rename(columns={"INSTANCE": "instance"}), on="instance",
                           validate="one_to_one", how="outer", indicator=True)
    if not merged["_merge"].eq("both").all():
        raise ValueError("Issue 20 references differ from the frozen Val manifest")
    properties = ["ab_ag_cluster", SIMILARITY]
    if not merged.groupby("input_id")[properties].nunique(dropna=False).eq(1).all().all():
        raise ValueError("A Val input maps to multiple clusters or TM-scores")
    inputs = merged[["input_id", *properties]].drop_duplicates().set_index("input_id").sort_index()
    if inputs.ab_ag_cluster.nunique() != 82 or inputs[properties].isna().any().any():
        raise ValueError("Expected 82 published Oxford clusters")
    inputs["tm_bin"] = pd.cut(inputs[SIMILARITY], [-np.inf, .5, .7, np.inf],
                               labels=BINS, right=False).astype(str)
    if inputs.tm_bin.value_counts().reindex(BINS).tolist() != [190, 136, 38]:
        raise ValueError("Input bin counts differ from the expected 190 / 136 / 38")
    return keys, inputs


def read_checkpoint(path, keys):
    frame = pd.read_csv(path, keep_default_na=False,
                        na_values={column: [""] for column in SCORE_COLUMNS},
                        usecols=[*IDENTITY, "iptm"])
    if frame.duplicated(POSE).any():
        raise ValueError(f"Duplicate pose/interface keys in {path}")
    distinct = frame[REF + ["seed", "sample_id"]].drop_duplicates()
    present = distinct.groupby(REF + ["seed"])["sample_id"].agg(lambda x: tuple(sorted(x)))
    expected = pd.MultiIndex.from_frame(keys).sort_values()
    if (len(distinct) != 75300 or not present.sort_index().index.equals(expected)
            or not present.map(lambda x: x == tuple(range(30))).all()):
        raise ValueError(f"Frozen reference, seed or pose coverage differs in {path}")
    return frame.sort_values(POSE).reset_index(drop=True)


def average_inputs(frame):
    return (frame.groupby(level=INTERFACE).mean()
            .groupby(level=REF).mean()
            .groupby(level="input_id").mean())


def selected(frame, mode):
    group = SEED if mode == "within" else INTERFACE
    tiebreak = ["sample_id"] if mode == "within" else ["seed", "sample_id"]
    metrics = frame.groupby(group).dockq.agg(random="mean", oracle="max")
    expect = 30 if mode == "within" else 150
    if not frame.groupby(group).size().eq(expect).all():
        raise ValueError(f"Scored interface groups must contain {expect} candidates")
    for label, score in (("shipped", "cached_shipped_iptm"), ("fine", "iptm")):
        order = frame.sort_values([*group, score, *tiebreak],
                                  ascending=[True] * len(group) + [False] + [True] * len(tiebreak))
        metrics[label] = order.drop_duplicates(group).set_index(group).dockq
    metrics["gain"] = metrics.fine - metrics.shipped
    metrics["headroom"] = metrics.oracle - metrics.shipped
    return average_inputs(metrics).add_prefix(mode + "_")


def paired_rho(frame):
    columns = ["dockq", "cached_shipped_iptm", "iptm"]
    grouping = [frame[column] for column in SEED]
    ranks = frame.groupby(SEED, sort=False)[columns].rank(method="average")
    centered = ranks - ranks.groupby(grouping, sort=False).transform("mean")
    squares = centered.pow(2).groupby(grouping, sort=False).sum()
    outputs = {}
    for label, score in (("shipped", "cached_shipped_iptm"), ("fine", "iptm")):
        numerator = (centered.dockq * centered[score]).groupby(grouping, sort=False).sum()
        denom = (squares.dockq * squares[score]).pow(.5)
        outputs[label] = numerator / denom.where(denom > 0)
    rho = pd.DataFrame(outputs)
    status = rho.assign(
        dockq_constant=squares.dockq.eq(0),
        shipped_undefined=rho.shipped.isna(),
        fine_undefined=rho.fine.isna(),
    )
    status["paired_undefined"] = status.shipped_undefined | status.fine_undefined
    counts = status[["dockq_constant", "shipped_undefined", "fine_undefined", "paired_undefined"]]
    counts = counts.assign(seed_groups=1).groupby(level="input_id").sum()
    common = rho.dropna().assign(gain=lambda x: x.fine - x.shipped)
    return average_inputs(common).add_prefix("rho_"), counts


def cluster_bootstrap(data, metric, clusters, weights):
    # Each shared draw carries a cluster's contributions to every bin.
    eligible = data.dropna(subset=[metric])
    aggregates = eligible.groupby(["ab_ag_cluster", "tm_bin"])[metric].agg(["sum", "size"])
    full = pd.MultiIndex.from_product([clusters, BINS], names=["ab_ag_cluster", "tm_bin"])
    groups = aggregates.reindex(full, fill_value=0)
    values = groups["sum"].to_numpy().reshape(-1, len(BINS))
    counts = groups["size"].to_numpy().reshape(-1, len(BINS))
    present = counts > 0
    means = np.divide(values, counts, out=np.zeros_like(values), where=present)

    result = {}
    for name, numerator, denominator in (("equal_input", values, counts),
                                         ("equal_cluster", means, present.astype(int))):
        overall = numerator.sum(axis=0) / denominator.sum(axis=0)
        numer = weights @ numerator
        denom = weights @ denominator
        draws = np.divide(numer, denom, out=np.full_like(numer, np.nan), where=denom > 0)
        contrast = draws[:, 2] - draws[:, 0]
        valid = np.isfinite(contrast)
        lower, upper = np.quantile(contrast[valid], [.025, .975])
        leave_n = numerator.sum(axis=0) - numerator
        leave_d = denominator.sum(axis=0) - denominator
        leave = leave_n / leave_d
        jackknife = leave[:, 2] - leave[:, 0]
        result[name] = {"estimate": float(overall[2] - overall[0]), "low": float(lower),
                        "high": float(upper), "draws": int(valid.sum()), "means": overall.tolist(),
                        "leave_one_cluster_min": float(jackknife.min()),
                        "leave_one_cluster_max": float(jackknife.max())}
    return result


def run(args):
    keys, inputs = frozen_val(args.manifest, args.neighbors)
    paths = dict(zip(CHECKPOINTS, (args.full_1e3, args.full_1e4, args.lora), strict=True))
    clusters = sorted(inputs.ab_ag_cluster.unique())
    rng = np.random.default_rng(args.seed)
    weights = rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)),
                              size=args.replicates)
    all_inputs, bin_rows, contrast_rows = [], [], []
    source = None
    missing = []
    for label, path in paths.items():
        if not path.is_file():
            missing.append(label)
            continue
        frame = read_checkpoint(path, keys)
        identity = frame[IDENTITY]
        if source is None:
            source = identity.copy()
        elif not identity.equals(source):
            raise ValueError(f"Pose assignments, DockQ or shipped scores differ in {path}")
        scorable = frame.loc[frame.status.eq("scored")]
        if scorable.input_id.nunique() != 363:
            raise ValueError(f"Expected 363 DockQ-scorable inputs in {path}")
        scored = scorable.loc[np.isfinite(scorable[list(SCORE_COLUMNS)]).all(axis=1)]
        # A partial surviving pool changes the top-1 decision and is not eligible.
        if len(scored) != len(scorable):
            incomplete = scorable.loc[~scorable.index.isin(scored.index), INTERFACE].drop_duplicates()
            ineligible = pd.MultiIndex.from_frame(incomplete)
            scored = scored[~pd.MultiIndex.from_frame(scored[INTERFACE]).isin(ineligible)]
        ranked_inputs = pd.Index(scored.input_id.unique())
        within, pooled = selected(scored, "within"), selected(scored, "pooled")
        rho, rho_counts = paired_rho(scored)
        data = inputs.join([within, pooled, rho, rho_counts])
        data["scored_before_checkpoint_exclusions"] = data.index.isin(scorable.input_id)
        data["scored"] = data.index.isin(ranked_inputs)
        data["checkpoint"] = label
        all_inputs.append(data.reset_index())

        low_match = data.loc[data.scored]
        for category in BINS:
            sub = data.loc[data.tm_bin.eq(category)]
            ranked = sub.loc[sub.scored]
            valid_rho = sub.loc[sub.rho_gain.notna()]
            means = ranked.select_dtypes(include="number").mean()
            bin_rows.append({"checkpoint": label, "tm_bin": category, "all_inputs": len(sub),
                "scored_inputs": len(ranked), "scored_clusters": ranked.ab_ag_cluster.nunique(),
                "rho_inputs": len(valid_rho), "rho_clusters": valid_rho.ab_ag_cluster.nunique(),
                "largest_cluster_share": float(ranked.ab_ag_cluster.value_counts(normalize=True).max()),
                **{key: int(ranked[key].sum()) for key in rho_counts},
                **{key: means[key] for key in data.columns
                   if key.startswith(("within_", "pooled_", "rho_")) and key in means}})
        for metric in METRICS:
            for weighting, result in cluster_bootstrap(low_match, metric, clusters, weights).items():
                contrast_rows.append({"checkpoint": label, "metric": metric, "weighting": weighting,
                                      **{key: value for key, value in result.items() if key != "means"}})
        full_scores = data.loc[data.scored]
        expected_file = path.with_suffix(".json")
        if expected_file.is_file() and len(scored) == len(scorable):
            expected = json.loads(expected_file.read_text())
            for side, name in (("shipped", "shipped"), ("fine", "fine_tuned")):
                if not np.isclose(full_scores[f"pooled_{side}"].mean(),
                                  expected[name]["selected_mean_dockq"], rtol=0, atol=1e-12):
                    raise ValueError(f"Pooled top-1 disagrees with the saved scorer in {path}")
    if not all_inputs:
        raise FileNotFoundError("No saved checkpoints")
    args.output.mkdir(parents=True, exist_ok=True)
    pd.concat(all_inputs, ignore_index=True).to_csv(args.output / "per-input.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(args.output / "bin-summary.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(args.output / "cluster-bootstrap.csv", index=False)
    (args.output / "analysis.json").write_text(json.dumps({
        "bootstrap_draws": args.replicates, "bootstrap_seed": args.seed, "oxford_clusters": len(clusters),
        "missing_checkpoints": missing,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "input_counts_before_scoring": inputs.tm_bin.value_counts().reindex(BINS).to_dict(),
        "prediction_files": {key: val.name for key, val in paths.items() if val.is_file()},
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "neighbors", "full-1e3", "full-1e4", "lora", "output"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261215)
    run(parser.parse_args())
