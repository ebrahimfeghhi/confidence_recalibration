# SAbDab2 ground-truth iTM

This workflow scores all saved poses for the frozen Train and Val references. Train has 2,135 inputs, 3,662 references, and 10,675 seed bundles. Val has 364 inputs, 502 references, and 1,820 bundles. Each bundle contains 30 poses. Inputs shared by multiple references are scored against each reference.

For each pose and reference interface, the scorer uses the chain pair assigned by OpenStructure. It computes true alignment errors for observed cross-chain frame–residue pairs, maps them to the Protenix PAE bins, then applies the TM weight using the uncropped chain-pair token count. Each frame receives the mean of its valid cross-chain weights. The final three scores are the mean, maximum, and median of those same frame scores. The median averages the two middle values when the frame count is even. A score is undefined if there are no observed cross-chain pairs.

The archived mmCIF poses match the geometry used for DockQ. The pilot compared all pose coordinates from four saved seeds against the raw cache, with maximum coordinate difference below 0.00051 Å. It also compared all three reductions against a dense calculation using `PAELoss.calculate_label` on the same exported coordinates.

[Train and Val results](RESULTS.md)

## Reproduce

Use a Git clone with history, the original frozen data, and the [Protenix environment](../README.md#inputs). The manifest is `first-run/manifest.json` under the training-ready directory and determines the complete input, seed, and reference lists. The launcher restores the exact shared data loader from the original DockQ run revision. Scores and pose archives are checked against their frozen hashes.

```bash
export SABDAB2_TRAIN_READY=/path/to/SAbDab2_v0.3.0/fold_preflight/training_ready
export GT_ITM_RUN_DIR=/path/to/ground-truth-itm-run

bash workflows/sabdab2/ground_truth_itm/run.sh --pilot
bash workflows/sabdab2/ground_truth_itm/run.sh --workers 12
```

The launcher uses one CPU thread per worker, a job-wide cap of 12 cores, and 24 GiB soft and 40 GiB hard host-memory limits. Running the same command again resumes the completed per-input shards that match the manifest and scorer hashes.

## Files

| File | Purpose |
| --- | --- |
| [score.py](score.py) | Verified pose and reference loading, ground-truth alignment errors, three pooling rules, and resumable CSV generation. |
| [verify_and_summarize.py](verify_and_summarize.py) | Check complete input and pose coverage, then compare ranking with shipped iPTM on matched 30-pose within-seed and 150-pose pooled candidate sets. |
| [run.sh](run.sh) | Restore the pinned loader and launch CPU scoring and verification. |

The run writes `sabdab2_ground_truth_itm_train_val.csv.gz`, `coverage.json`, `ranking-summary.json`, and `provenance.json`. The row schema keeps the original DockQ and shipped iPTM, both chain IDs for the saved assignment, the three ground-truth iTM scores, observed-pair coverage, and scoring status. The provenance records the input manifest hash, code and library hashes, bin settings, and package versions. Ranking metrics give each distinct model input equal weight after averaging reference interfaces.

The Alderaan run writes under `~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/ground-truth-itm-train-val/`.
