# Train greedy diversity shortlists

[Issue #28](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/28). Retrospective CPU-only evaluation on the immutable 15-seed Train snapshot from #26, using the existing complete directional pose-to-pose DockQ cache. No pose generation, GPU work or new matrix scoring is needed beyond a small reference validation.

`verify_reference.py` checks a deterministic sample of 12 pose pairs against the independent OpenStructure `ost.mol.alg.dockq.DockQ` implementation, mapping each pose's verified pair to the same canonical chain order and preserving its atom policy. It includes a near-threshold pair, a pose-specific equivalent-copy mapping change, and an undefined reference direction. OST reports rounded values; reference-contact count is checked separately when a direction is undefined.

`evaluate.py` verifies the exact Train score snapshot, every per-input plan hash, all 450 pose axes, interface identity, pose-specific model pair and native score/iPTM alignment. Greedy selection receives only the score order, directional matrix and no-contact flags. Use the mean of the two stored directions in float64 arithmetic and a strict `<0.23` cutoff against each previously accepted leader. The first pose is always kept; no backfill. The main analysis requires the comparison to be defined. A separate explicit sensitivity uses the existing cache's zero-row convention for undefined reference directions, retaining the flags. Both use identical selection order, reference correspondence and cohort weights. Native DockQ is used only for evaluation after selection. The per-interface #26 baseline is checked exactly.

`REPORT.md` contains the full primary and matched-size results, the zero-row sensitivity, coverage and oracle. `metrics.csv`, `gains.csv`, `coverage.csv`, `selection_audit.csv.gz`, `per_interface.csv.gz` and `leader_ids.csv.gz` expose all numerical details and selected identities. The raw directional matrices remain in the existing server cache.

## Run

Set `FOLD_ROOT` to the existing fold-preflight dataset root; `AGREEMENT` is `training_ready/pose-to-pose-dockq-15seeds` beneath it, `OUTPUT` is a separate analysis directory, and `SNAPSHOT` is the original frozen Train-only `train15_scores.csv.gz` from #26. Use the existing Protenix Python and OST environment. The analysis is single-process, with one numerical thread and CUDA hidden; the account/host RAM guard is checked every 50 inputs.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUTPUT"
python verify_reference.py "$FOLD_ROOT" "$AGREEMENT" "$OUTPUT"
python evaluate.py "$AGREEMENT" "$SNAPSHOT" ../train_shortlists "$OUTPUT" --benchmark 30
python evaluate.py "$AGREEMENT" "$SNAPSHOT" ../train_shortlists "$OUTPUT"
```

## Similarity threshold sweep

`sweep.py` reuses the verified matrix loader and greedy selector to compare strict cutoffs 0.23, 0.35, 0.49, 0.60, 0.70, 0.80, and 0.90. It evaluates the same K values, includes matched-size iPTM controls, and verifies the shipped and 0.23 results per interface against the original issue #28 run. Numerical tables, coverage and gain heatmaps are in `threshold_sweep/`.

```bash
python sweep.py "$AGREEMENT" "$SNAPSHOT" "$OUTPUT" "$OUTPUT/threshold_sweep"
```
