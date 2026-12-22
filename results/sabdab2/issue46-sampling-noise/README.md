# Five-pose agreement sampling noise

[Issue #46](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/46#issuecomment-7969152287). CPU-only diagnostic completed 22 December 2026. All 2,135 Train inputs and 364 Val inputs completed, using the five original seeds (500000–500004) and all 30 saved 20-denoising-step poses per seed from issue #44. There were zero failed or missing inputs. No Test data or additional GPU predictions were used.

![Sampling noise](five_pose_sampling_noise.png)

For each fixed original 10-pass trunk, compute the 435 symmetric reference-free pose-pair scores using [the verified prediction-only agreement definition](../issue46-reference-free/README.md). Generate 1,000 independent reproducible random permutations of the 30 pose indices and take the first ten as two disjoint groups of five. For each group, average its ten unique pair scores, then record signed `B − A`. All 12,495 seeds receive the same weight. Train and Val are reported separately; reference-free agreement is defined for the otherwise unscorable Val input and does not require experimental coordinates.

## Signed difference distribution

| Split | Seeds | Draws | 80th percentile | 90th | 95th | 99th |
|---|---:|---:|---:|---:|---:|---:|
| Train | 10,675 | 10,675,000 | 0.052 | 0.098 | 0.152 | 0.308 |
| Val | 1,820 | 1,820,000 | 0.052 | 0.096 | 0.149 | 0.312 |

| Split | B − A > 0 | > 0.02 | > 0.05 | > 0.10 |
|---|---:|---:|---:|---:|
| Train | 50.00% | 33.61% | 20.64% | 9.69% |
| Val | 49.96% | 34.65% | 20.72% | 9.43% |

The denominator of each row is all comparisons in that split, including negative differences and exact ties. There were no exactly equal computed differences. The Train mean signed difference is −0.000039, consistent with symmetric random group assignment. The figure marks positive thresholds 0.02, 0.05 and 0.10 on the histograms.

## Positive-only percentiles

| Split | Positive draws only | 80th percentile | 90th | 95th | 99th |
|---|---:|---:|---:|---:|---:|
| Train | 5,337,822 | 0.098 | 0.152 | 0.218 | 0.371 |
| Val | 909,184 | 0.096 | 0.149 | 0.218 | 0.374 |

These percentiles condition on `B − A > 0`; the denominator is the positive-draw count, not the total draw count. Sampling noise is most substantial around full-ensemble agreement 0.3–0.4. In Train, the signed 95th percentile is 0.309 in that bin, falling to 0.098 at agreement 0.8–0.9 and 0.045 at agreement 0.9–1.0.

The proposed adaptive experiment reuses the same five probe random streams across checkpoints within a seed, while using different streams between seeds. This diagnostic measures a single comparison of independently sampled disjoint groups at a fixed trunk. It does not estimate false patience resets across an entire adaptive run or the variability under common random numbers as the trunk changes. No minimum-improvement threshold was selected and the stopping policy was not changed.

## Verification and reproduction

The optimized direct-coordinate adapter was compared against all 8,700 symmetric pair scores from the original 30-CIF pilot (251, 654, 750 and 1,500 tokens, five seeds each) and reproduced them exactly. The full run checked every seed's first-five agreement against the prior verified reference-free analysis; maximum absolute error was zero. The 48-worker scoring phase finished in 206.5 seconds. Current GPU workloads were uninterrupted.

The per-seed compact CSV retains each seed's full agreement and signed-difference summary. `noise_by_full_agreement.csv` contains binned denominators and metrics. `metrics.json` contains exact all-draw and positive-only percentiles and fractions. The report can be reconstructed on Alderaan from the per-input NPZ archives, which preserve all 435 pair scores, all sampled group indices and both group means. Server directory: `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue46-sampling-noise/`. Run `python sampling_noise.py --workers 48`, then `python report_sampling_noise.py`. The conventional CIF pilot can be run using `--pilot --cif` on a fresh output directory, and `validate_fast_coordinates.py` verifies the equivalent optimized path. `fast_coordinates.py` delegates the DockQ computation and joint permutation mapping to the existing reference-free code; only the coordinate loader is replaced.
