# Train-only contact-filter sweep

All 2,135 Train model inputs, 15 × 30 poses each, 6,784 scored interfaces, and 3,052,800 scored pose–interface rows were analyzed. The exact #26 Train snapshot SHA-256 and every per-interface baseline metric were reproduced. No missing or ambiguous contacts were substituted with zero. Val and Test were excluded.

A predicted residue pair is counted once if any heavy-atom distance across the verified predicted chain pair is strictly <8 Å, matching #25. Filter before sorting/truncation. Ties are ordered by increasing seed then sample ID. Contact-count-only ranking uses no iPTM. Shortlists with fewer than K survivors use every survivor; an empty shortlist has DockQ 0 and fails all three thresholds. Metrics use equal model-input weighting after averaging interfaces within references and references within inputs. Filtered fractions count scored pose–interface rows; original-winner fractions count the 6,784 scored reference interfaces.

## Success@K, DockQ ≥ 0.23

Each cell is success percent (change from m=0 in percentage points).

| Method | K=1 | K=5 | K=10 | K=15 | Filtered pose–interface rows | Original iPTM winners removed |
|---|---:|---:|---:|---:|---:|---:|
| Contacts ≥ 0 | 62.58% (+0.00) | 64.91% (+0.00) | 66.56% (+0.00) | 67.90% (+0.00) | 0.000% | 0.000% |
| Contacts ≥ 1 | 62.61% (+0.02) | 64.95% (+0.04) | 66.62% (+0.07) | 67.97% (+0.07) | 2.373% | 0.973% |
| Contacts ≥ 2 | 62.61% (+0.02) | 64.96% (+0.05) | 66.63% (+0.08) | 68.01% (+0.10) | 2.650% | 1.106% |
| Contacts ≥ 3 | 62.63% (+0.05) | 64.97% (+0.06) | 66.63% (+0.08) | 68.01% (+0.10) | 2.819% | 1.179% |
| Contacts ≥ 4 | 62.63% (+0.05) | 64.98% (+0.07) | 66.65% (+0.09) | 68.01% (+0.10) | 2.976% | 1.268% |
| Contacts ≥ 5 | 62.63% (+0.05) | 64.98% (+0.07) | 66.66% (+0.11) | 68.01% (+0.11) | 3.109% | 1.282% |
| Contact count only | 40.89% (-21.69) | 49.11% (-15.81) | 55.05% (-11.51) | 60.10% (-7.80) | 0.000% | 0.000% |

## Success@K, DockQ ≥ 0.49

Each cell is success percent (change from m=0 in percentage points).

| Method | K=1 | K=5 | K=10 | K=15 | Filtered pose–interface rows | Original iPTM winners removed |
|---|---:|---:|---:|---:|---:|---:|
| Contacts ≥ 0 | 57.05% (+0.00) | 59.21% (+0.00) | 59.95% (+0.00) | 60.57% (+0.00) | 0.000% | 0.000% |
| Contacts ≥ 1 | 57.06% (+0.01) | 59.23% (+0.01) | 59.96% (+0.01) | 60.60% (+0.02) | 2.373% | 0.973% |
| Contacts ≥ 2 | 57.06% (+0.01) | 59.23% (+0.01) | 59.99% (+0.04) | 60.62% (+0.05) | 2.650% | 1.106% |
| Contacts ≥ 3 | 57.06% (+0.01) | 59.24% (+0.02) | 59.99% (+0.04) | 60.64% (+0.07) | 2.819% | 1.179% |
| Contacts ≥ 4 | 57.06% (+0.01) | 59.27% (+0.06) | 60.02% (+0.07) | 60.67% (+0.10) | 2.976% | 1.268% |
| Contacts ≥ 5 | 57.06% (+0.01) | 59.27% (+0.06) | 60.02% (+0.07) | 60.67% (+0.10) | 3.109% | 1.282% |
| Contact count only | 37.25% (-19.79) | 43.53% (-15.68) | 46.92% (-13.03) | 48.97% (-11.61) | 0.000% | 0.000% |

## Success@K, DockQ ≥ 0.80

Each cell is success percent (change from m=0 in percentage points).

| Method | K=1 | K=5 | K=10 | K=15 | Filtered pose–interface rows | Original iPTM winners removed |
|---|---:|---:|---:|---:|---:|---:|
| Contacts ≥ 0 | 40.50% (+0.00) | 45.72% (+0.00) | 46.78% (+0.00) | 47.25% (+0.00) | 0.000% | 0.000% |
| Contacts ≥ 1 | 40.50% (+0.00) | 45.72% (+0.00) | 46.78% (+0.00) | 47.25% (+0.00) | 2.373% | 0.973% |
| Contacts ≥ 2 | 40.50% (+0.00) | 45.72% (+0.00) | 46.78% (+0.00) | 47.25% (+0.00) | 2.650% | 1.106% |
| Contacts ≥ 3 | 40.50% (+0.00) | 45.72% (+0.00) | 46.78% (+0.00) | 47.25% (+0.00) | 2.819% | 1.179% |
| Contacts ≥ 4 | 40.50% (+0.00) | 45.72% (+0.00) | 46.78% (+0.00) | 47.25% (+0.00) | 2.976% | 1.268% |
| Contacts ≥ 5 | 40.50% (+0.00) | 45.72% (+0.00) | 46.78% (+0.00) | 47.25% (+0.00) | 3.109% | 1.282% |
| Contact count only | 26.51% (-13.98) | 33.27% (-12.46) | 36.09% (-10.69) | 37.71% (-9.55) | 0.000% | 0.000% |

## Mean best DockQ

| Method | K=1 | K=5 | K=10 | K=15 |
|---|---:|---:|---:|---:|
| Contacts ≥ 0 | 0.5085 (+0.0000) | 0.5399 (+0.0000) | 0.5532 (+0.0000) | 0.5621 (+0.0000) |
| Contacts ≥ 1 | 0.5086 (+0.0001) | 0.5402 (+0.0003) | 0.5536 (+0.0004) | 0.5627 (+0.0005) |
| Contacts ≥ 2 | 0.5087 (+0.0002) | 0.5402 (+0.0004) | 0.5538 (+0.0005) | 0.5629 (+0.0007) |
| Contacts ≥ 3 | 0.5087 (+0.0002) | 0.5403 (+0.0004) | 0.5538 (+0.0006) | 0.5629 (+0.0008) |
| Contacts ≥ 4 | 0.5087 (+0.0003) | 0.5404 (+0.0006) | 0.5539 (+0.0007) | 0.5630 (+0.0008) |
| Contacts ≥ 5 | 0.5087 (+0.0003) | 0.5404 (+0.0006) | 0.5540 (+0.0007) | 0.5630 (+0.0008) |
| Contact count only | 0.3441 (-0.1644) | 0.4152 (-0.1246) | 0.4555 (-0.0978) | 0.4840 (-0.0782) |

## Top-1 rescues and new failures (DockQ ≥ 0.23)

The paired raw interface counts and weighted input-level percentage-point contributions below reconcile to the net change. Other thresholds are in `top1_changes.csv`.

| Method | Rescued interfaces | Newly failed interfaces | Weighted rescue pp | Weighted loss pp | Net pp | 95% paired CI (pp) |
|---|---:|---:|---:|---:|---:|---:|
| Contacts ≥ 0 | 0 | 0 | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] |
| Contacts ≥ 1 | 2 | 0 | 0.023 | 0.000 | +0.023 | [+0.000, +0.059] |
| Contacts ≥ 2 | 2 | 0 | 0.023 | 0.000 | +0.023 | [+0.000, +0.059] |
| Contacts ≥ 3 | 4 | 0 | 0.052 | 0.000 | +0.052 | [+0.005, +0.117] |
| Contacts ≥ 4 | 4 | 0 | 0.052 | 0.000 | +0.052 | [+0.005, +0.117] |
| Contacts ≥ 5 | 4 | 0 | 0.052 | 0.000 | +0.052 | [+0.005, +0.117] |
| Contact count only | 57 | 1,447 | 0.859 | 22.553 | -21.695 | [-23.377, -20.003] |

## Contact distribution

| Predicted residue-pair contacts | All scored pose–interface rows | Original iPTM winners |
|---|---:|---:|
| 0 | 72,439 (2.373%) | 66 (0.973%) |
| 1 | 8,471 (0.277%) | 9 (0.133%) |
| 2 | 5,140 (0.168%) | 5 (0.074%) |
| 3 | 4,810 (0.158%) | 6 (0.088%) |
| 4 | 4,062 (0.133%) | 1 (0.015%) |
| ≥5 | 2,957,878 (96.891%) | 6,697 (98.718%) |

## Shortlists with fewer than K survivors

Counts are raw reference-interface counts; all 6,784 remain in each metric denominator.

| Method | Empty / <1 | <5 | <10 | <15 |
|---|---:|---:|---:|---:|
| Contacts ≥ 0 | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) |
| Contacts ≥ 1 | 0 (0.000%) | 1 (0.015%) | 2 (0.029%) | 6 (0.088%) |
| Contacts ≥ 2 | 1 (0.015%) | 2 (0.029%) | 3 (0.044%) | 6 (0.088%) |
| Contacts ≥ 3 | 1 (0.015%) | 2 (0.029%) | 3 (0.044%) | 6 (0.088%) |
| Contacts ≥ 4 | 1 (0.015%) | 2 (0.029%) | 3 (0.044%) | 6 (0.088%) |
| Contacts ≥ 5 | 1 (0.015%) | 2 (0.029%) | 3 (0.044%) | 6 (0.088%) |
| Contact count only | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) | 0 (0.000%) |

## Highest observed Train results

| Metric | K | Best method(s) | Value | Gain vs m=0 | 95% paired CI for gain |
|---|---:|---|---:|---:|---:|
| ≥0.23 | 1 | Contacts ≥ 3, Contacts ≥ 4, Contacts ≥ 5 | 62.633% | +0.052 pp | [+0.005, +0.117] |
| ≥0.23 | 5 | Contacts ≥ 4, Contacts ≥ 5 | 64.984% | +0.073 pp | [+0.023, +0.136] |
| ≥0.23 | 10 | Contacts ≥ 5 | 66.662% | +0.105 pp | [+0.031, +0.199] |
| ≥0.23 | 15 | Contacts ≥ 5 | 68.010% | +0.109 pp | [+0.034, +0.201] |
| ≥0.49 | 1 | Contacts ≥ 1, Contacts ≥ 2, Contacts ≥ 3, Contacts ≥ 4, Contacts ≥ 5 | 57.058% | +0.012 pp | [+0.000, +0.035] |
| ≥0.49 | 5 | Contacts ≥ 4, Contacts ≥ 5 | 59.273% | +0.059 pp | [+0.012, +0.129] |
| ≥0.49 | 10 | Contacts ≥ 4, Contacts ≥ 5 | 60.023% | +0.070 pp | [+0.012, +0.152] |
| ≥0.49 | 15 | Contacts ≥ 4, Contacts ≥ 5 | 60.672% | +0.098 pp | [+0.023, +0.191] |
| ≥0.80 | 1 | Contacts ≥ 0, Contacts ≥ 1, Contacts ≥ 2, Contacts ≥ 3, Contacts ≥ 4, Contacts ≥ 5 | 40.495% | +0.000 pp | [+0.000, +0.000] |
| ≥0.80 | 5 | Contacts ≥ 0, Contacts ≥ 1, Contacts ≥ 2, Contacts ≥ 3, Contacts ≥ 4, Contacts ≥ 5 | 45.723% | +0.000 pp | [+0.000, +0.000] |
| ≥0.80 | 10 | Contacts ≥ 0, Contacts ≥ 1, Contacts ≥ 2, Contacts ≥ 3, Contacts ≥ 4, Contacts ≥ 5 | 46.777% | +0.000 pp | [+0.000, +0.000] |
| ≥0.80 | 15 | Contacts ≥ 0, Contacts ≥ 1, Contacts ≥ 2, Contacts ≥ 3, Contacts ≥ 4, Contacts ≥ 5 | 47.252% | +0.000 pp | [+0.000, +0.000] |

Intervals are paired percentile 95% intervals from 4,000 resamples of the 2,135 model-input IDs. Full intervals for every arm, threshold, prefix and mean-best DockQ are in `paired_bootstrap.csv`. This Train-only sweep is exploratory; small differences and overlapping intervals provide little basis for choosing a generalizable threshold.

The source pose archives are streamed with a resumable per-input count cache. See `audit.json` for the raw-count checks and the exact baseline verification.

Verification: the 200 #25 pose-specific contact/no-contact statuses agreed exactly (including all five zero-contact poses); an independent squared-distance calculation on 15 checksum-verified original CIFs reproduced the exact residue-pair counts. Synthetic cutoff, duplicate counting, tie-break and empty-shortlist tests passed. Count extraction finished in 7.1 minutes, with observed peak account RAM 120.7 GB, peak account CPU 38.9 cores, and minimum host available RAM 710 GB.
