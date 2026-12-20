# Long-lag direct endpoint study

96/96 pairs have all 30 direct replicas for both poses at all three lags.
Average each pose’s endpoint iRMSD across the same replica indices before ranking. For smaller replica counts, average success across the enumerated or deterministically sampled subsets. The same subsets are used at each duration and for both poses. Uncertainty resamples the original matched rounds, keeping the additional pilot fixed. This exploratory duration choice followed inspection of the initial direct results.

| Duration | Replicas | Rescue | Retention | Balanced accuracy |
|---:|---:|---:|---:|---:|
| 5 μs | 1 | 50.75% | 55.04% | 52.89% |
| 5 μs | 3 | 53.41% | 57.53% | 55.47% |
| 5 μs | 5 | 54.38% | 58.60% | 56.49% |
| 5 μs | 10 | 54.65% | 59.33% | 56.99% |
| 5 μs | 15 | 54.56% | 59.70% | 57.13% |
| 5 μs | 20 | 54.20% | 59.83% | 57.01% |
| 5 μs | 25 | 53.96% | 59.65% | 56.81% |
| 5 μs | 30 | 53.06% | 59.57% | 56.32% |
| 7.5 μs | 1 | 53.47% | 55.32% | 54.39% |
| 7.5 μs | 3 | 55.75% | 57.09% | 56.42% |
| 7.5 μs | 5 | 56.68% | 57.75% | 57.22% |
| 7.5 μs | 10 | 57.28% | 58.08% | 57.68% |
| 7.5 μs | 15 | 57.37% | 58.16% | 57.77% |
| 7.5 μs | 20 | 57.66% | 58.04% | 57.85% |
| 7.5 μs | 25 | 57.78% | 57.50% | 57.64% |
| 7.5 μs | 30 | 55.10% | 55.32% | 55.21% |
| 10 μs | 1 | 57.48% | 57.16% | 57.32% |
| 10 μs | 3 | 58.58% | 59.50% | 59.04% |
| 10 μs | 5 | 59.49% | 59.95% | 59.72% |
| 10 μs | 10 | 60.36% | 60.24% | 60.30% |
| 10 μs | 15 | 60.72% | 60.31% | 60.52% |
| 10 μs | 20 | 60.15% | 60.45% | 60.30% |
| 10 μs | 25 | 59.18% | 60.54% | 59.86% |
| 10 μs | 30 | 59.18% | 59.57% | 59.38% |

[Coverage](coverage.csv) · [Per-pair outcomes](per_pair_outcomes.csv) · [All metrics and intervals](metrics.csv) · [Paired bootstrap](paired_bootstrap.csv) · [Replica subsets](replica_subsets.json)
![Results](direct30_results.png)
