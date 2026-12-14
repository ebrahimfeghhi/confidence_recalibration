"""Coverage and matched ranking metrics for the full ground-truth iTM table."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get('GT_ITM_RUN_DIR', Path(__file__).resolve().parent)).expanduser().resolve()
INTERFACE = ["input_id", "instance", "ref_chain1", "ref_chain2"]
SCORERS = {"mean_true_itm": "gt_itm_mean", "max_true_itm": "gt_itm_max",
           "median_true_itm": "gt_itm_median", "shipped_iptm": "iptm"}


def selection_metrics(scored, score, *, within_seed):
    groups = [*INTERFACE, "seed"] if within_seed else INTERFACE
    order_columns = ["sample_id"] if within_seed else ["seed", "sample_id"]
    ordered = scored.sort_values([*groups, score, *order_columns],
                                 ascending=[True] * len(groups) + [False] + [True] * len(order_columns))
    top = ordered.drop_duplicates(groups).set_index(groups)["dockq"]
    ranks = scored.groupby(groups, sort=False)[["dockq", score]].rank(method="average")
    keys = [scored[g] for g in groups]
    centered = ranks - ranks.groupby(keys).transform("mean")
    rho = ((centered["dockq"] * centered[score]).groupby(keys).sum() /
           np.sqrt(centered["dockq"].pow(2).groupby(keys).sum() *
                   centered[score].pow(2).groupby(keys).sum()))
    metrics = pd.DataFrame({
        "spearman": rho,
        "mean_top1_dockq": top,
        "fraction_top1_over_0_23": top.gt(.23),
        "fraction_top1_over_0_49": top.gt(.49),
    })
    return (metrics.groupby(level=INTERFACE).mean().groupby(level=INTERFACE[:2]).mean()
            .groupby(level="input_id").mean().mean().to_dict())


def main():
    coverage = json.loads((WORK/"coverage.json").read_text())
    rows = pd.read_csv(coverage["file"], keep_default_na=False)
    if rows.duplicated([*INTERFACE, "seed", "sample_id"]).any():
        raise ValueError("Duplicate pose–interface rows in the combined iTM table")
    if set(rows["split"]) != {"train", "val"}:
        raise ValueError("Unexpected split in the combined iTM table")
    results = {}
    for split, entries in rows.groupby("split"):
        meta = coverage["splits"][split]
        poses = entries[["input_id","seed","sample_id"]].drop_duplicates()
        references = entries["instance"].nunique()
        if len(poses) != meta["bundles"]*30 or len(entries) != meta["rows"]:
            raise ValueError(f"Incomplete frozen input or row coverage for {split}")
        scoped = entries.loc[entries["gt_itm_status"]=="scored"].copy()
        numeric = [*SCORERS.values(), "dockq", "observed_pair_fraction"]
        scoped[numeric] = scoped[numeric].astype(float)
        if len(scoped) != meta["scored"] or not np.isfinite(scoped[numeric]).all().all():
            raise ValueError(f"Incomplete numeric scoring for {split}")
        size = scoped.groupby(INTERFACE).size().rename("candidate_count")
        matched = scoped.join(size,on=INTERFACE)
        matched = matched.loc[matched["candidate_count"].eq(150)]
        if not matched.groupby([*INTERFACE,"seed"]).size().eq(30).all():
            raise ValueError(f"Pose counts within seed differ from the benchmark for {split}")
        results[split] = {
            **meta, "distinct_saved_poses":len(poses), "references":references,
            "matched_interfaces":int(size.eq(150).sum()),
            "incomplete_scored_interfaces":int(size.ne(150).sum()),
            "mean_observed_pair_fraction":float(scoped["observed_pair_fraction"].mean()),
            "within_seed":{tag:selection_metrics(matched,column,within_seed=True)
                           for tag,column in SCORERS.items()},
            "pooled_seeds":{tag:selection_metrics(matched,column,within_seed=False)
                            for tag,column in SCORERS.items()},
        }
    destination = WORK/"ranking-summary.json"
    temporary = destination.with_suffix(".part")
    temporary.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    temporary.replace(destination)
    print(destination.read_text(), flush=True)


if __name__ == "__main__":
    main()
