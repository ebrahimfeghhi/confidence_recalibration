# Fixed 10-pass cached baseline and adaptive round schedule

[Issue #46](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/46). CPU-only preflight. No adaptive GPU inference or baseline refolding has been launched.

![Cached fixed-10 baseline](cached_baseline.png)

The original balanced master was checksum-verified (`50f5db887387a20a54ac3627e3a74768a570acae1d9727ff3bfc0be6bda2e89a`). The baseline uses only seeds 500000–500004 and the first five original sample IDs 0–4 in generation order, giving 25 unique candidates per input. All 2,498 scorable inputs are included (2,135 Train and 363 Val), with 62,450 unique candidates and 7,813 scorable reference interfaces. The Val input `msa_d44a53b6aa180a7b5129bb62` has no native interface and is excluded from ranking evaluation. Global iPTM is ranked once per distinct input, ties broken by ascending seed then sample ID. The selected pose is frozen before evaluating its interfaces. The scores are the original two-decimal summaries; the final comparison should use the verified cached-pose confidence replay at four decimal places requested by Ebrahim.

| Split | Input-balanced mean top-1 DockQ | DockQ ≥0.23 | DockQ ≥0.49 | DockQ ≥0.80 |
|---|---:|---:|---:|---:|
| Train | 0.481 | 59.32% | 53.27% | 37.39% |
| Val | 0.522 | 65.15% | 60.35% | 38.62% |
| Pooled | 0.487 | 60.17% | 54.30% | 37.57% |

Input-balanced means average scored interfaces within each reference, then references within the input, then inputs equally. Cluster-balanced means average those input-level values within each merged cluster, then give clusters equal weight. Interface-balanced means give every scored reference interface equal weight. All three are retained in `cached_baseline_metrics.csv`.

The frozen round schedule verifies 222 Train and 82 Val merged clusters. Within each cluster the order of input IDs is determined by an independent fixed hash-derived RNG seed, without looking at DockQ or iPTM. Round one contains 304 inputs; subsequent rounds take one input from each remaining nonempty cluster. All five seeds stay together for each input. The largest cluster determines the total 837 rounds.

`baseline46.py` reproduces the cached baseline plot, numbers, selected-pose IDs, per-input metrics and schedule. It reads the original master and the frozen #38 cluster index files. `cached_baseline_report.json` records hashes and cohort counts. This is preliminary because of the original iPTM rounding; it is a cached reference for the adaptive run, with no additional generation.
