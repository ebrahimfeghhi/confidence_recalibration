# Issue #34: full Train five-fold feature comparison

All original 2,135 Train inputs, 960,750 poses, 6,784 scored reference interfaces, 3,052,800 pose–interface rows. All 2,135 raw feature cache shards completed. Shipped iPTM reproduced #26 exactly on every interface and all reported top-K metrics. Prior 50-complex C and R reproduced exactly on all 22,500 poses. No Val, Test, later seeds, GPU work or altered folding. See README for feature definitions and cache paths.

## All Train inputs, all 450 candidates

| Model | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 |
|---|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 0.5085 | 62.58% | 57.05% | 40.50% | 64.91% | 66.56% |
| iPTM + C + R | 0.4941 | 59.86% | 54.42% | 40.52% | 66.68% | 70.13% |
| Four-feature baseline | 0.4936 | 59.99% | 54.43% | 40.57% | 66.32% | 69.85% |
| + all-pose mean agreement | 0.4973 | 63.58% | 52.28% | 39.37% | 65.81% | 66.71% |
| + within-seed mean agreement | 0.5137 | 64.78% | 54.64% | 41.68% | 68.20% | 69.56% |
| + both agreement means | 0.5005 | 63.98% | 52.65% | 39.58% | 66.34% | 67.11% |
| + maximum agreement | 0.5064 | 63.83% | 53.98% | 41.20% | 68.00% | 70.07% |
| + top-10 mean agreement | 0.5114 | 64.75% | 54.33% | 41.40% | 67.72% | 69.60% |
| + agreement SD | 0.5064 | 64.97% | 53.78% | 39.66% | 67.43% | 68.50% |
| + other-seed support ≥0.70 | 0.4870 | 62.15% | 51.76% | 38.67% | 65.36% | 66.40% |
| + top-10 and seed support | 0.5104 | 64.66% | 54.19% | 41.29% | 67.39% | 69.02% |
| + interface residues 5 Å | 0.4920 | 59.48% | 54.37% | 40.60% | 65.91% | 69.52% |
| + contact pairs 10 Å | 0.4928 | 59.81% | 54.35% | 40.45% | 66.17% | 69.85% |
| + atom clashes <2 Å | 0.4924 | 60.15% | 54.13% | 40.41% | 67.71% | 70.80% |
| + minimum interchain distance | 0.4973 | 61.06% | 54.40% | 40.89% | 68.03% | 70.44% |
| + four extra geometry features | 0.4952 | 60.43% | 54.37% | 40.99% | 68.10% | 70.84% |
| + seed mean iPTM | 0.5005 | 61.75% | 54.72% | 40.45% | 68.01% | 70.49% |
| + seed iPTM SD | 0.4999 | 60.07% | 55.79% | 41.41% | 66.43% | 69.65% |
| + both seed confidence features | 0.5070 | 62.11% | 55.89% | 41.64% | 68.37% | 70.57% |
| + all six agreement features | 0.5027 | 64.36% | 53.05% | 39.74% | 66.29% | 67.38% |
| + all extra features | 0.5111 | 65.56% | 54.15% | 40.86% | 67.29% | 67.90% |

**Interpretation.** All-feature Ridge raises acceptable top-1 from 62.58% to 65.56%, with only +0.00263 mean DockQ and a decline at ≥0.49. Within-seed agreement and top-10 agreement achieve similar acceptable gains with somewhat higher mean DockQ. The original four-feature model itself underperforms shipped on top-1. The new seed-support feature does not improve shipped. All results are out-of-fold and no feature model or threshold was tuned.

## Paired top-1 vs shipped and four-feature baseline

Raw rescues/losses count reference interfaces. Changes and 95% intervals reflect input/reference/interface weights and merged-group resampling.

| Model | Baseline | Acceptable change (pp) [95% CI] | Rescues / losses | Mean DockQ change [95% CI] |
|---|---|---:|---:|---:|
| Four-feature baseline | Shipped iPTM | -2.60 [-3.82, -0.72] | 187 / 334 | -0.0149 [-0.0209, -0.0002] |
| + all-pose mean agreement | Shipped iPTM | +1.00 [-6.46, +14.81] | 595 / 447 | -0.0111 [-0.0409, +0.0394] |
| + all-pose mean agreement | Four-feature baseline | +3.60 [-2.91, +15.77] | 551 / 256 | +0.0038 [-0.0228, +0.0497] |
| + within-seed mean agreement | Shipped iPTM | +2.19 [-3.64, +13.06] | 500 / 285 | +0.0052 [-0.0163, +0.0418] |
| + within-seed mean agreement | Four-feature baseline | +4.79 [-0.43, +14.15] | 467 / 105 | +0.0201 [-0.0001, +0.0528] |
| + both agreement means | Shipped iPTM | +1.40 [-5.91, +14.98] | 593 / 397 | -0.0079 [-0.0368, +0.0411] |
| + both agreement means | Four-feature baseline | +4.00 [-2.39, +15.98] | 558 / 215 | +0.0070 [-0.0185, +0.0516] |
| + top-10 mean agreement | Shipped iPTM | +2.17 [-4.22, +14.05] | 523 / 291 | +0.0029 [-0.0193, +0.0402] |
| + top-10 mean agreement | Four-feature baseline | +4.76 [-0.80, +15.10] | 498 / 119 | +0.0178 [-0.0028, +0.0512] |
| + other-seed support ≥0.70 | Shipped iPTM | -0.43 [-6.89, +11.42] | 484 / 439 | -0.0215 [-0.0482, +0.0230] |
| + other-seed support ≥0.70 | Four-feature baseline | +2.17 [-3.24, +12.32] | 404 / 212 | -0.0066 [-0.0289, +0.0329] |
| + top-10 and seed support | Shipped iPTM | +2.08 [-4.24, +13.88] | 527 / 326 | +0.0019 [-0.0198, +0.0385] |
| + top-10 and seed support | Four-feature baseline | +4.68 [-0.83, +14.88] | 465 / 117 | +0.0168 [-0.0030, +0.0488] |
| + all extra features | Shipped iPTM | +2.98 [-4.37, +16.63] | 616 / 353 | +0.0026 [-0.0236, +0.0470] |
| + all extra features | Four-feature baseline | +5.58 [-0.96, +17.87] | 599 / 189 | +0.0175 [-0.0060, +0.0584] |

## Outside all 50 original pilot groups

575 inputs, 172 merged groups. This subset excludes the entire groups containing the pilot inputs, including two unusually large merged groups.

| Model | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 |
|---|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 0.6248 | 74.49% | 71.40% | 51.74% | 75.08% | 75.39% |
| iPTM + C + R | 0.6124 | 72.09% | 68.84% | 51.39% | 73.89% | 75.70% |
| Four-feature baseline | 0.6148 | 72.29% | 69.34% | 51.73% | 74.32% | 75.32% |
| + all-pose mean agreement | 0.5951 | 69.83% | 65.96% | 50.74% | 70.77% | 71.47% |
| + within-seed mean agreement | 0.6151 | 71.99% | 68.60% | 53.07% | 73.71% | 74.67% |
| + both agreement means | 0.5981 | 70.10% | 66.65% | 50.83% | 71.43% | 72.07% |
| + top-10 mean agreement | 0.6117 | 71.76% | 68.07% | 52.89% | 73.28% | 74.88% |
| + other-seed support ≥0.70 | 0.5907 | 69.83% | 65.86% | 49.86% | 71.54% | 72.40% |
| + top-10 and seed support | 0.6114 | 71.67% | 67.99% | 52.81% | 73.11% | 74.12% |
| + both seed confidence features | 0.6230 | 73.42% | 70.34% | 52.60% | 75.38% | 76.36% |
| + all extra features | 0.6097 | 71.61% | 68.13% | 51.94% | 72.49% | 73.27% |

The all-feature model loses 2.88 percentage points vs shipped on this population, with a merged-group 95% CI of [−4.69, −1.33] pp. Within-seed and top-10 agreement also lose at the acceptable threshold. Equal-group weighting across all Train gives shipped 70.52% and all-feature Ridge 67.51%. The apparent full-Train improvement is not robust across groups.

## Dominant groups and fold counts

| Fold | Inputs | Merged groups | Inputs in pilot groups |
|---:|---:|---:|---:|
| 0 | 837 | 1 | 837 |
| 1 | 380 | 1 | 380 |
| 2 | 306 | 72 | 99 |
| 3 | 306 | 73 | 134 |
| 4 | 306 | 75 | 110 |

Group merged:165,1072 contains 380 inputs. Shipped acceptable top-1 is 24.14%, all-feature Ridge is 57.33%; its contribution to the overall difference is +5.91 pp. Group merged:2,1061 has 837 inputs. Shipped is 69.03%, all-feature Ridge 63.94%, contributing −1.99 pp. Both entire groups are covered by the original pilot-group exclusion. The other 918 inputs combined contribute −0.93 pp.

## Sensitivity: only C > 0 candidates

One reference interface has no eligible candidates; it remains in the denominator with zero selected quality.

| Model | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 |
|---|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 0.5087 | 62.61% | 57.07% | 40.51% | 64.99% | 66.65% |
| iPTM + C + R | 0.4931 | 59.79% | 54.32% | 40.48% | 66.64% | 70.29% |
| Four-feature baseline | 0.4942 | 60.00% | 54.35% | 40.75% | 66.59% | 70.02% |
| + all-pose mean agreement | 0.4970 | 63.66% | 52.25% | 39.14% | 65.64% | 66.48% |
| + within-seed mean agreement | 0.5143 | 64.81% | 54.83% | 41.62% | 68.26% | 69.71% |
| + both agreement means | 0.4992 | 63.86% | 52.52% | 39.39% | 66.11% | 67.07% |
| + top-10 mean agreement | 0.5126 | 64.92% | 54.51% | 41.54% | 67.88% | 69.44% |
| + other-seed support ≥0.70 | 0.4866 | 62.10% | 51.64% | 38.54% | 65.32% | 66.40% |
| + top-10 and seed support | 0.5113 | 64.88% | 54.29% | 41.46% | 67.60% | 68.98% |
| + both seed confidence features | 0.5090 | 62.46% | 55.91% | 41.83% | 68.48% | 70.77% |
| + all extra features | 0.5103 | 65.25% | 54.09% | 40.87% | 67.16% | 67.83% |

## Verification and resources

- Raw cache: 2,135 verified and complete shards; 3,052,800 rows. Exact source archive and matrix plan checks; zero missing static geometry or iPTM values. 104,576 rows have no valid agreement neighbors; 104,752 have no valid within-seed neighbors. Missing features receive neutral percentile in fitting.
- Original pose reference-chain assignment used max-total-native-DockQ equivalent-copy mapping in 459,900 rows. The source method label is absent in 19,800 rows spanning 251 inputs; none come from an input flagged with equivalent chains. Every pose mapping and both scores were checked against the frozen master.
- Both geometry versions retained: #33-style C/R matched all 22,500 pilot rows, while all-heavy CIF C/R differs on 1,041 rows from the 50-input pilot due to atom/precision convention. The #33 convention is used in all fits.
- Peak sampled account usage 93.9 CPU cores and 93.6 GB aggregate RAM; minimum host CPU headroom 174.1 logical cores and available RAM 734.5 GB. Extraction resumed after a process-task cap was increased; all completed shards preserved. Cross-validation took 55.9s including load/audit, 42 model/scope evaluations (40 Ridge configurations across both scopes, each fit on five folds) and summaries.
- Synthetic distance, agreement, seed support, missing-value, and tie-breaking checks passed. See CSVs for all metrics, paired comparisons, equal-group sensitivities, per-fold and per-group results.
