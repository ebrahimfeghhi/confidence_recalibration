# Train-only greedy diversity shortlists

All 2,135 Train model inputs and 6,784 scored reference interfaces, with 450 poses each (960,750 distinct poses), were evaluated from the exact #26 snapshot and complete cached directional matrices. No Val or Test data or new inference was used. The greedy order uses shipped iPTM, ascending seed/sample tie-breaking, and the average of the two directional DockQ scores in float64 arithmetic. Retain the first candidate; certify every subsequent pair at a strict similarity <0.23 against all previously retained leaders; stop at 100 or exhaustion. Reference-native DockQ is used only after selection. Prefixes are nested and top-1 picks identical.

## Undefined directional scores

A pose with zero predicted 5 Å contacts has undefined DockQ when used as reference. The cache explicitly flags that row and stores 0. The main analysis rejects an uncertifiable candidate when a comparison requiring an undefined direction is encountered (including an undefined comparison with the always-kept first leader). This preserves the original evaluation denominator. The separate zero-row sensitivity follows the legacy cache convention explicitly and reports every visited flagged pair. No missing numerical values were found. There is no #27 contact filter or backfill.

## Main comparison: plain iPTM vs greedy diversity

Each cell is control → diversity (gain in percentage points for success, absolute gain for mean DockQ).

| K | DockQ ≥0.23 | DockQ ≥0.49 | DockQ ≥0.80 | Mean best DockQ |
|---:|---:|---:|---:|---:|
| 1 | 62.58% → 62.58% (+0.00) | 57.05% → 57.05% (+0.00) | 40.50% → 40.50% (+0.00) | 0.5085 → 0.5085 (+0.0000) |
| 5 | 64.91% → 69.03% (+4.11) | 59.21% → 59.44% (+0.23) | 45.72% → 41.01% (-4.71) | 0.5399 → 0.5441 (+0.0042) |
| 10 | 66.56% → 73.70% (+7.14) | 59.95% → 61.15% (+1.20) | 46.78% → 41.06% (-5.72) | 0.5532 → 0.5665 (+0.0133) |
| 20 | 69.74% → 78.39% (+8.66) | 61.24% → 63.37% (+2.13) | 47.64% → 41.08% (-6.56) | 0.5718 → 0.5891 (+0.0173) |
| 50 | 74.42% → 82.24% (+7.82) | 65.41% → 65.59% (+0.18) | 50.08% → 41.24% (-8.84) | 0.6089 → 0.6084 (-0.0005) |
| 100 | 76.69% → 83.06% (+6.37) | 69.50% → 65.97% (-3.54) | 51.43% → 41.24% (-10.19) | 0.6348 → 0.6119 (-0.0228) |

Full 450-pose oracle: ≥0.23 **85.86%**, ≥0.49 **76.75%**, ≥0.80 **54.39%**, mean best DockQ **0.7010**.

## Matched-size sensitivity: strict

Each cell is control → diversity (gain in percentage points for success, absolute gain for mean DockQ).

| K | DockQ ≥0.23 | DockQ ≥0.49 | DockQ ≥0.80 | Mean best DockQ |
|---:|---:|---:|---:|---:|
| 1 | 62.58% → 62.58% (+0.00) | 57.05% → 57.05% (+0.00) | 40.50% → 40.50% (+0.00) | 0.5085 → 0.5085 (+0.0000) |
| 5 | 64.88% → 69.03% (+4.15) | 58.82% → 59.44% (+0.62) | 42.99% → 41.01% (-1.98) | 0.5300 → 0.5441 (+0.0140) |
| 10 | 66.52% → 73.70% (+7.18) | 59.44% → 61.15% (+1.71) | 43.36% → 41.06% (-2.31) | 0.5399 → 0.5665 (+0.0266) |
| 20 | 69.64% → 78.39% (+8.76) | 60.72% → 63.37% (+2.65) | 43.73% → 41.08% (-2.65) | 0.5554 → 0.5891 (+0.0337) |
| 50 | 73.54% → 82.24% (+8.70) | 64.41% → 65.59% (+1.18) | 44.46% → 41.24% (-3.22) | 0.5829 → 0.6084 (+0.0255) |
| 100 | 74.57% → 83.06% (+8.49) | 67.54% → 65.97% (-1.57) | 44.83% → 41.24% (-3.59) | 0.5978 → 0.6119 (+0.0141) |

## Zero-row convention sensitivity: plain iPTM vs diversity

Each cell is control → diversity (gain in percentage points for success, absolute gain for mean DockQ).

| K | DockQ ≥0.23 | DockQ ≥0.49 | DockQ ≥0.80 | Mean best DockQ |
|---:|---:|---:|---:|---:|
| 1 | 62.58% → 62.58% (+0.00) | 57.05% → 57.05% (+0.00) | 40.50% → 40.50% (+0.00) | 0.5085 → 0.5085 (+0.0000) |
| 5 | 64.91% → 69.00% (+4.09) | 59.21% → 59.40% (+0.18) | 45.72% → 41.00% (-4.72) | 0.5399 → 0.5436 (+0.0038) |
| 10 | 66.56% → 73.55% (+7.00) | 59.95% → 61.01% (+1.05) | 46.78% → 41.06% (-5.72) | 0.5532 → 0.5656 (+0.0124) |
| 20 | 69.74% → 78.19% (+8.45) | 61.24% → 63.23% (+1.99) | 47.64% → 41.08% (-6.56) | 0.5718 → 0.5877 (+0.0160) |
| 50 | 74.42% → 82.00% (+7.57) | 65.41% → 65.48% (+0.07) | 50.08% → 41.25% (-8.83) | 0.6089 → 0.6075 (-0.0014) |
| 100 | 76.69% → 83.00% (+6.31) | 69.50% → 65.94% (-3.56) | 51.43% → 41.25% (-10.18) | 0.6348 → 0.6121 (-0.0226) |

## Matched-size sensitivity: zero-row convention

Each cell is control → diversity (gain in percentage points for success, absolute gain for mean DockQ).

| K | DockQ ≥0.23 | DockQ ≥0.49 | DockQ ≥0.80 | Mean best DockQ |
|---:|---:|---:|---:|---:|
| 1 | 62.58% → 62.58% (+0.00) | 57.05% → 57.05% (+0.00) | 40.50% → 40.50% (+0.00) | 0.5085 → 0.5085 (+0.0000) |
| 5 | 64.91% → 69.00% (+4.09) | 58.83% → 59.40% (+0.56) | 43.00% → 41.00% (-2.00) | 0.5303 → 0.5436 (+0.0134) |
| 10 | 66.56% → 73.55% (+7.00) | 59.46% → 61.01% (+1.55) | 43.39% → 41.06% (-2.33) | 0.5402 → 0.5656 (+0.0254) |
| 20 | 69.69% → 78.19% (+8.50) | 60.74% → 63.23% (+2.49) | 43.79% → 41.08% (-2.71) | 0.5559 → 0.5877 (+0.0319) |
| 50 | 73.72% → 82.00% (+8.28) | 64.47% → 65.48% (+1.01) | 44.63% → 41.25% (-3.38) | 0.5843 → 0.6075 (+0.0233) |
| 100 | 75.01% → 83.00% (+7.99) | 67.75% → 65.94% (-1.81) | 45.03% → 41.25% (-3.78) | 0.6007 → 0.6121 (+0.0114) |

## Shortlist coverage

Fractions and sizes give each scored reference interface equal weight. Plain iPTM reaches every K. The metric tables retain the #26 hierarchical equal-input weighting.

| Method | K | Reaching K | Mean actual size | Underfilled interfaces |
|---|---:|---:|---:|---:|
| Greedy diversity (strict defined scores) | 1 | 100.00% | 1.00 | 0 |
| Greedy diversity (strict defined scores) | 5 | 61.60% | 3.55 | 2,605 |
| Greedy diversity (strict defined scores) | 10 | 56.66% | 6.50 | 2,940 |
| Greedy diversity (strict defined scores) | 20 | 45.65% | 11.51 | 3,687 |
| Greedy diversity (strict defined scores) | 50 | 26.18% | 21.90 | 5,008 |
| Greedy diversity (strict defined scores) | 100 | 10.63% | 31.32 | 6,063 |
| Greedy diversity (explicit cache-zero convention) | 1 | 100.00% | 1.00 | 0 |
| Greedy diversity (explicit cache-zero convention) | 5 | 64.25% | 3.65 | 2,425 |
| Greedy diversity (explicit cache-zero convention) | 10 | 59.61% | 6.74 | 2,740 |
| Greedy diversity (explicit cache-zero convention) | 20 | 49.78% | 12.09 | 3,407 |
| Greedy diversity (explicit cache-zero convention) | 50 | 33.67% | 24.29 | 4,500 |
| Greedy diversity (explicit cache-zero convention) | 100 | 19.60% | 37.79 | 5,454 |

## Coverage and exact checks

Maximum absolute difference from every overlapping #26 per-interface baseline metric: 0.0. The two leader lists use the verified model chain pair for each pose in the same reference-chain order for both directions. Equivalent chain-copy changes are recorded in the existing matrix and validated against the scorer. Every retained pair satisfied the exact strict threshold under its stated mask policy. All prefix metrics are monotone and bounded by the oracle. No missing matrix values, coordinates or mappings were encountered.

- Greedy diversity (strict defined scores): 104,575 scored pose–interface rows have no 5 Å contacts, spanning 1,914 interfaces; 102 original winners have no contacts. 46,954,175 directional non-self scores are flagged. Of 21,140,813 pairs visited by the greedy scan, 121,742 had a flagged direction, with 121,742 unresolved candidate rejections; 721 interfaces reached the cap.
- Greedy diversity (explicit cache-zero convention): 104,575 scored pose–interface rows have no 5 Å contacts, spanning 1,914 interfaces; 102 original winners have no contacts. 46,954,175 directional non-self scores are flagged. Of 23,904,353 pairs visited by the greedy scan, 3,882,084 had a flagged direction, with 0 unresolved candidate rejections; 1,330 interfaces reached the cap.

See `reference_validation.json` for the independent OST comparison and `audit.json` for timing and unresolved counts. `leader_ids.csv.gz` preserves all selected pose identities. Mean best DockQ and success rates are **best within shortlist**, with no native-reference information used for selecting leaders.

Reference validation: 12 sampled pairs including a changing equivalent-chain assignment and one undefined reference direction. The 23 defined OST directions agreed to maximum absolute difference 0.000495 (OST rounds to 0.001); the undefined direction had zero reference contacts. All archive SHA-256 checks for reference validation passed. The 30-input timing sample required 1.40 s and predicted 100 s for the CPU sweep. Actual full evaluation took 78.2 s, with account RAM peaking at 107.9 GB and host-available RAM at least 714.5 GB.
