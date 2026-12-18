# Shipped Protenix v2 shortlist performance on the complete SAbDab2 Train set

Issue [#26](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/26). CPU-only analysis of the immutable completed 15-seed Train snapshot. No new structural generation, model inference, or GPU work. The BioEmu2 and folding queues were left untouched.

![Shipped Protenix Train shortlist performance](train_shortlist_performance.png)

## Coverage and weighting

The source is the completed Train 15-seed receipt and the immutable Train-only CSV snapshot, originally frozen for issue #25 **before** selecting its 100-complex subset. The analysis reads all 3,365,100 Train rows, not the selected pairs. Its uncompressed SHA-256 is `8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4`. Snapshot metadata, including inventory SHA-256, is in `coverage.json`. The source generation branch revision is `ca4e8d2389f33565ab36a0b3103f6a60f44ec269`.

| Coverage | Count |
|---|---:|
| Train model inputs | 2,135 |
| Distinct predictions (15 × 30 per input) | 960,750 |
| Inputs with the exact 450-pose grid | 2,135 |
| Reference instances | 3,662 |
| Reference-interface groups (including noncontacting pairs) | 7,478 |
| Scored native interfaces | 6,784 |
| Scored interface-pose rows | 3,052,800 |
| Noncontacting native interface groups excluded from metrics | 694 |
| Expected blank rows for noncontacting native pairs | 312,300 |
| Missing native-interface scores, missing pose identities, duplicate rows, conflicting chain maps | 0 |
| Scored native interfaces excluded | 0 |

All 6,784 scored reference interfaces have the exact 15-seed × 30-pose grid and finite in-range DockQ and shipped chain-pair iPTM. Every Train model input has at least one scored interface. Coverage is checked from the full score identity grid plus the completed-stage receipt; raw coordinates were not reread. Model chain assignments were audited against the allowed sequence correspondences and one-to-one global assignment within each reference and pose, as in the original [`publish_interface_scores.py`](../generation/publish_interface_scores.py) validation. The 19,800 older scored rows with blank `mapping_method` were retained because their chain identities pass these checks and none require ambiguous equivalent-chain provenance. For equivalent chains, the validator requires `max_total_dockq`, which passed. All 694 noncontacting native pairs have the expected blank scores and are excluded from performance metrics. No Val or Test records enter the analysis.

For each scored reference interface, the same 450 poses are ranked once by descending shipped iPTM, then ascending seed and sample ID for exact ties. The stored scores are parsed at their available precision. DockQ is inspected after ranking to compute the best pose in each prefix. Success@K means at least one of the first K poses has DockQ **≥** the threshold. The oracle uses the maximum DockQ across all 450. We average interface metrics within each reference instance, then reference instances within their model input, giving every distinct input equal weight. This follows the established [`ground_truth_itm/verify_and_summarize.py`](../ground_truth_itm/verify_and_summarize.py) pooled scoring convention. An equal-interface-weighted sensitivity table is also provided.

## Results

| K | Success ≥0.23 | Success ≥0.49 | Success ≥0.80 | Mean best DockQ |
|---:|---:|---:|---:|---:|
| 1 | 62.58% | 57.05% | 40.50% | 0.5085 |
| 5 | 64.91% | 59.21% | 45.72% | 0.5399 |
| 10 | 66.56% | 59.95% | 46.78% | 0.5532 |
| 15 | 67.90% | 60.57% | 47.25% | 0.5621 |
| Oracle (450) | 85.86% | 76.75% | 54.39% | 0.7010 |

### Success gains (percentage points)

| Prefix expansion | ≥0.23 | ≥0.49 | ≥0.80 | Mean best DockQ gain |
|---|---:|---:|---:|---:|
| 1 → 5 | +2.33 | +2.17 | +5.23 | +0.0314 |
| 5 → 10 | +1.64 | +0.74 | +1.05 | +0.0134 |
| 10 → 15 | +1.34 | +0.62 | +0.47 | +0.0089 |

The top-15 shortlist raises success above DockQ 0.23 by 5.32 percentage points relative to top-1, while the 450-pose oracle is still 17.95 percentage points higher than top-15. For DockQ ≥0.80 the top-1 to top-15 gain is 6.76 points, with a remaining oracle gap of 7.14 points. The mean best DockQ rises from 0.5085 to 0.5621, with a remaining 0.1389 gap to the oracle. These are **shortlist metrics**: they measure whether a good pose appears anywhere among the retained candidates and the quality of the best candidate. Selecting that best candidate would require an independent reranking criterion.

Every per-interface prefix and every aggregate is nondecreasing with K, and no prefix exceeds its full-pool oracle. Numerical results are saved with full precision in `shortlist_metrics.csv`, `shortlist_gains.csv`, `interface_weighted_sensitivity.csv`, and `interface_metrics.csv.gz` (one compact row per scored interface). The supplied PNG/PDF use the primary equal-input weighting. `cpu_tests.txt` records synthetic testing of the exact inclusive threshold, deterministic tie-break, nested prefixes and hierarchical averaging.

## Reproduce

Use the existing Protenix Python environment with pandas, NumPy and Matplotlib; only CPU code is imported. Set the snapshot, metadata and inventory paths to their local locations. No raw dataset artifacts are committed here.

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m unittest -v test_shortlists
python analyze_shortlists.py "$TRAIN_SNAPSHOT" "$SNAPSHOT_METADATA" "$TRAIN_VAL_INVENTORY" .
```
