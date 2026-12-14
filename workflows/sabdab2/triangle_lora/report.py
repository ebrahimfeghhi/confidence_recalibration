"""Add matched within-seed metrics to the standard uncropped pooled summary."""

import json

from eval_metrics import INTERFACE, read_scores, summarize

from train_triangles import write_json


def within_seed_metrics(scored, score):
    keys = [*INTERFACE, "seed"]
    ordered = scored.sort_values([*keys, score, "sample_id"],
                                 ascending=[True] * len(keys) + [False, True])
    ranks = ordered.groupby(keys, sort=False).cumcount() + 1
    first = ordered.loc[ordered["dockq"] > .23, keys].copy()
    first["first_acceptable_rank"] = ranks.loc[first.index]
    winners = ordered.loc[ranks == 1, [*keys, "dockq"]].set_index(keys)
    winners = winners.rename(columns={"dockq": "selected_mean_dockq"})
    winners["fraction_above_dockq_0.23"] = winners["selected_mean_dockq"] > .23
    winners["fraction_above_dockq_0.49"] = winners["selected_mean_dockq"] > .49
    winners["first_acceptable_rank"] = first.drop_duplicates(keys).set_index(keys)["first_acceptable_rank"]
    ranked = scored.groupby(keys, sort=False)[["dockq", score]].rank(method="average")
    grouping = [scored[key] for key in keys]
    deviations = ranked - ranked.groupby(grouping, sort=False).transform("mean")
    totals = deviations.assign(product=deviations["dockq"] * deviations[score],
                               quality_sq=deviations["dockq"] ** 2,
                               score_sq=deviations[score] ** 2)
    moment = totals.groupby(grouping, sort=False)[["product", "quality_sq", "score_sq"]].sum()
    winners["within_seed_spearman"] = moment["product"] / (moment["quality_sq"] * moment["score_sq"]) ** .5
    inputs = scored[["instance", "input_id"]].drop_duplicates().set_index("instance")["input_id"]
    per_reference = winners.groupby(level=INTERFACE).mean().groupby(level="instance").mean()
    means = per_reference.groupby(inputs, sort=False).mean()
    return {
        **{metric: float(means[metric].mean()) if means[metric].notna().any() else None
           for metric in means},
        "scored_inputs": int(len(means)),
        "scored_references": int(len(per_reference)),
        "scored_interface_seed_groups": int(len(winners)),
        "groups_with_acceptable_pose": int(winners["first_acceptable_rank"].notna().sum()),
        "groups_with_defined_spearman": int(winners["within_seed_spearman"].notna().sum()),
    }


def summarize_checkpoint(path, expected):
    summarize(path)
    report = path.with_suffix(".json")
    result = json.loads(report.read_text())
    actual = tuple(result[key] for key in ("distinct_inputs", "examples", "pose_rows"))
    if actual != expected:
        raise ValueError(f"Expected uncropped counts {expected}, received {actual}")
    scores = read_scores(path, ["input_id", *INTERFACE, "seed", "sample_id",
                               "status", "dockq", "iptm", "cached_shipped_iptm"])
    scores = scores.loc[scores["status"] == "scored"]
    keys = [*INTERFACE, "seed"]
    if scores.duplicated([*keys, "sample_id"]).any() or (
        not scores.groupby(keys, sort=False).size().eq(30).all()
    ):
        raise ValueError("A scored interface and seed lacks 30 distinct uncropped poses")
    result["within_seed"] = {name: within_seed_metrics(scores, score) for name, score in
                             (("shipped", "cached_shipped_iptm"), ("fine_tuned", "iptm"))}
    result["primary_pooled_top1_dockq_delta"] = (
        result["fine_tuned"]["selected_mean_dockq"] - result["shipped"]["selected_mean_dockq"]
    )
    write_json(report, result)
    return result
