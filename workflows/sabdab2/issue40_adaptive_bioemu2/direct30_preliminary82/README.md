# Direct propagation replica-count analysis (82 matched pairs)

This is the preliminary fixed-cohort analysis presented during Issue #40 while the 96-pair direct experiment was still progressing. It uses the exact same 82 pairs at all three lags (41 rescue and 41 retention), with 30 direct replicas for each of the two original poses. The frozen cohort is listed in `cohort.json`. The full experiment will report all 96 pairs separately.

For each replica count N from 1 through 30, select N distinct indices from 0–29. Average each pose's endpoint iRMSD over those indices and select the lower mean. Use the same indices for the two poses and all three durations. Differences within 1e-6 Å count as ties and as unsuccessful selections. Average success over subsets and pairs within each outcome group, then average rescue and retention rates equally to obtain balanced accuracy.

Enumerate every subset when there are at most 2,000 possibilities. Otherwise draw 2,000 distinct uniform subsets using NumPy's default RNG with seed 20261220 + N. For N=30 there is one subset. This resampling measures replica-count behavior and does not supply independent biological observations or a confidence interval. The 82-pair cohort was defined by interim completion, so the analysis is exploratory.

| Duration | 1 replica | 5 replicas | 10 replicas | 20 replicas | 30 replicas |
|---|---:|---:|---:|---:|---:|
| 5 μs | 51.87% | 55.79% | 56.35% | 56.50% | 56.10% |
| 7.5 μs | 54.47% | 57.81% | 58.15% | 58.24% | 54.88% |
| 10 μs | 58.09% | 60.21% | 60.28% | 59.85% | 58.54% |

![Replica-count curves](replica_accuracy.png)

## Reproduce and review

Run `python analyze.py` with Python, NumPy, pandas and matplotlib installed. The script reads the included endpoint scores, validates every pose/lag/replica key, verifies the independent seed derivation and exact lag metadata, and regenerates the figure and all 90 metric rows. The standalone script was checked against the original server-side analysis, with all numerical results matching to an absolute tolerance of 1e-12.

- `analyze.py` is the standalone analysis and optional raw-score export script.
- `cohort.json` fixes the 82 pair IDs, lag settings and subset sampling seed.
- `endpoint_irmsd.csv.gz` contains all 14,760 direct endpoint observations, with source and coordinate hashes, native binary hash, replica seeds and time settings. It allows review without GPU access.
- `replica_subsets.json.gz` records the exact sampled indices for every N.
- `metrics.csv` contains balanced accuracy, rescue, retention and tie rates for each lag and replica count.
- `replica_accuracy.png` is the plotted result.

On Alderaan, the identical input table can be regenerated using `python analyze.py --raw-results /home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue40-adaptive-bioemu2/results`.
