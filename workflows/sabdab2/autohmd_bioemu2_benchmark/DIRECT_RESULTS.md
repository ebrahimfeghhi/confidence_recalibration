# Direct endpoint results on the original AutoHMD benchmark

All 1,080 endpoint predictions completed on the three project GPUs in 6.7 minutes of GPU execution. All 30 paired complexes and all three replicas were present at all six lags. Folding was restored and its progress verified on GPUs 3, 4 and 7. The original AutoHMD trajectory download was stopped and removed at the user's request; the comparison uses the published AutoHMD summary performance on these same 30 complexes.

| Direct lag | AUROC | LOCO balanced accuracy | LOCO MCC | Within-complex preference |
|---:|---:|---:|---:|---:|
| 30 ns | 0.667 | 65.0% | 0.314 | 76.7% (23/30) |
| 70 ns | 0.704 | 56.7% | 0.138 | 76.7% (23/30) |
| 100 ns | 0.653 | 66.7% | 0.346 | 80.0% (24/30) |
| 250 ns | 0.677 | 46.7% | −0.073 | 73.3% (22/30) |
| 500 ns | 0.706 | 68.3% | 0.367 | 76.7% (23/30) |
| 1 μs | 0.768 | 56.7% | 0.134 | 90.0% (27/30) |
| Published AutoHMD mean trajectory iRMSD, 70 ns | 0.933 | 90.0% | 0.80 | — |

The high-quality pose has lower mean endpoint iRMSD in 27 of 30 complexes at 1 μs. The cross-complex classification results use a threshold learned on the other 29 complexes, and are weaker than within-complex preference. The published AutoHMD cutoff-based result and our within-complex preference describe different decisions. The published AutoHMD numbers come from [the paper](https://doi.org/10.1093/bioinformatics/btag757). Our estimates of uncertainty are from resampling paired complexes, with the held-out classifier predictions fixed.

![Direct comparison](direct_analysis/direct_comparison.png)

[All metrics and confidence intervals](direct_analysis/metrics.csv) · [Raw endpoint scores](direct_analysis/endpoint_scores.csv.gz) · [Per-pose results](direct_analysis/per_pose.csv) · [Per-complex results](direct_analysis/per_complex.csv) · [Coverage](direct_analysis/coverage.csv) · [Analysis script](analyze_direct.py) · [Plot script](plot_direct_comparison.py)
