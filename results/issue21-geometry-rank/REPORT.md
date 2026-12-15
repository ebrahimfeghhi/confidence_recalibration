## Bottom line

Epoch **5** had the highest pooled Val mean top-1 DockQ. Across the same 150 poses per input, the reranker changed mean DockQ from **0.5226** to **0.5187** (−0.0039, paired 95% interval [−0.0185, +0.0050], which includes zero). At epoch 12, top-1 DockQ was 0.5130, a change of −0.0097 with a paired 95% interval of [−0.0207, +0.0003].

## Run and coverage

Commit `b755adccca1748151a333bd1cddd3da0759c51cd`, with the frozen manifest `fa98b5c78a91b36be84d937306c526f3dcef84bb19a37b902e57e86b3d09da2e`. One 12-epoch fit with 2,135 Train inputs across 222 merged groups and 8 complete inputs per update. FP32 AdamW used betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, gradient clipping at 1, cosine LR 3e-4 to 3e-5 with no warmup, dropout 0.1 and seed 42. Input loss weights used inverse square root of group size. The correction multiplier was 1. Each input used five seeds × 30 uncropped poses. The saved scores are finite for all candidates. Val had 364 inputs, with 363 scorable across 82 merged groups. The remaining Val input had no native-contact interface with a DockQ label. The random-500 diagnostic had 500 scorable inputs across 112 merged groups. Train and Val groups were disjoint. Official Test remained outside this run.

## Scorecard

Differences are reranked minus anchor. Threshold differences and their intervals are in percentage points. The 95% intervals use 10,000 paired merged-group resamples and do not adjust for checkpoint selection. Within-seed rankings use 150-pose context.

**Val best · epoch 5**

| Scope | Metric | Matched n | Anchor | Reranked | Δ | Paired 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | Mean top-1 DockQ | 363 | 0.5226 | 0.5187 | −0.0039 | [−0.0185, +0.0050] |
| Pooled | Top-1 DockQ > 0.23 | 363 | 64.50% | 64.23% | −0.28 pp | [−2.03, +1.24] pp |
| Pooled | Top-1 DockQ > 0.49 | 363 | 60.48% | 59.71% | −0.77 pp | [−3.34, +0.86] pp |
| Pooled | Spearman | 362 | 0.1460 | 0.1447 | −0.0013 | [−0.0275, +0.0238] |
| Within seed | Mean top-1 DockQ | 363 | 0.4759 | 0.4791 | +0.0032 | [−0.0026, +0.0085] |
| Within seed | Top-1 DockQ > 0.23 | 363 | 59.15% | 59.66% | +0.52 pp | [−0.71, +1.35] pp |
| Within seed | Top-1 DockQ > 0.49 | 363 | 53.60% | 54.11% | +0.51 pp | [−0.17, +1.40] pp |
| Within seed | Spearman | 362 | 0.0982 | 0.0897 | −0.0084 | [−0.0482, +0.0243] |

Undefined Spearman groups, anchor / reranked. Pooled 1 / 1. Within seed 12 / 12.

**Val final · epoch 12**

| Scope | Metric | Matched n | Anchor | Reranked | Δ | Paired 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | Mean top-1 DockQ | 363 | 0.5226 | 0.5130 | −0.0097 | [−0.0207, +0.0003] |
| Pooled | Top-1 DockQ > 0.23 | 363 | 64.50% | 63.73% | −0.77 pp | [−2.51, +1.45] pp |
| Pooled | Top-1 DockQ > 0.49 | 363 | 60.48% | 58.63% | −1.85 pp | [−3.37, −0.23] pp |
| Pooled | Spearman | 362 | 0.1460 | 0.1476 | +0.0015 | [−0.0323, +0.0369] |
| Within seed | Mean top-1 DockQ | 363 | 0.4759 | 0.4787 | +0.0028 | [−0.0024, +0.0092] |
| Within seed | Top-1 DockQ > 0.23 | 363 | 59.15% | 59.54% | +0.40 pp | [−0.73, +1.50] pp |
| Within seed | Top-1 DockQ > 0.49 | 363 | 53.60% | 53.96% | +0.36 pp | [−0.45, +1.47] pp |
| Within seed | Spearman | 362 | 0.0982 | 0.0900 | −0.0082 | [−0.0429, +0.0212] |

Undefined Spearman groups, anchor / reranked. Pooled 1 / 1. Within seed 12 / 12.

**Random-500 Train · epoch 5**

| Scope | Metric | Matched n | Anchor | Reranked | Δ | Paired 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Pooled | Mean top-1 DockQ | 500 | 0.4427 | 0.4642 | +0.0216 | [−0.0076, +0.0692] |
| Pooled | Top-1 DockQ > 0.23 | 500 | 54.64% | 60.41% | +5.77 pp | [−1.19, +17.98] pp |
| Pooled | Top-1 DockQ > 0.49 | 500 | 48.61% | 48.75% | +0.14 pp | [−1.68, +2.42] pp |
| Pooled | Spearman | 500 | 0.1481 | 0.1997 | +0.0516 | [−0.0064, +0.1263] |
| Within seed | Mean top-1 DockQ | 500 | 0.3969 | 0.4252 | +0.0283 | [+0.0064, +0.0639] |
| Within seed | Top-1 DockQ > 0.23 | 500 | 49.18% | 55.65% | +6.47 pp | [+0.53, +16.61] pp |
| Within seed | Top-1 DockQ > 0.49 | 500 | 43.50% | 44.69% | +1.20 pp | [+0.37, +2.49] pp |
| Within seed | Spearman | 500 | 0.0588 | 0.1395 | +0.0808 | [+0.0134, +0.1624] |

Undefined Spearman groups, anchor / reranked. Pooled 0 / 0. Within seed 15 / 15.

**Baselines and headroom**

| Cohort | Scope | Random | Anchor | Reranked | Oracle | Oracle − anchor | Gap recovered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Val best | pooled | 0.4692 | 0.5226 | 0.5187 | 0.6454 | 0.1228 | −3.17% |
| Val best | within | 0.4692 | 0.4759 | 0.4791 | 0.5586 | 0.0827 | 3.92% |
| Val final | pooled | 0.4692 | 0.5226 | 0.5130 | 0.6454 | 0.1228 | −7.86% |
| Val final | within | 0.4692 | 0.4759 | 0.4787 | 0.5586 | 0.0827 | 3.44% |
| Random-500 Train | pooled | 0.3967 | 0.4427 | 0.4642 | 0.6108 | 0.1682 | 12.83% |
| Random-500 Train | within | 0.3967 | 0.3969 | 0.4252 | 0.5074 | 0.1105 | 25.61% |

At epoch 5, random-500 Train gained +0.0216 and Val gained −0.0039 over their respective anchors. The Train-minus-Val gain was +0.0255.

**Pooled Val winner changes**

| Checkpoint | Changed / scored | Unchanged | Better | Worse | Changed, equal DockQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 330 / 363 | 33 | 155 | 152 | 23 |
| 12 | 335 / 363 | 28 | 151 | 163 | 21 |

| Val epoch | Switch type | Count | Mean Δ among switches | Contribution to overall Δ |
| --- | --- | ---: | ---: | ---: |
| 5 | Same seed | 192 | −0.0004 | −0.0002 |
| 5 | Different seed | 138 | −0.0097 | −0.0037 |
| 12 | Same seed | 144 | +0.0018 | +0.0007 |
| 12 | Different seed | 191 | −0.0197 | −0.0104 |

## Learning curves

The Train curves use the existing optimization forwards with dropout active and weights changing within each epoch. Val uses fixed weights and dropout off. The selected epoch and epoch 12 are marked.

[DockQ and Spearman trajectories](training-and-validation.png) · [Centered losses](centered-loss.png) · [Paired Val DockQ changes](paired-val-dockq-changes.png) · [Epoch table](trajectory.csv)

## Interpretation

At the selected checkpoint, the equal-cluster top-1 estimate was −0.0095. Leaving out one group at a time gave −0.0071 to −0.0008. This is an exploratory check of sensitivity to cluster weighting.

Same-seed changes contributed −0.0002 and cross-seed changes contributed −0.0037. Cross-seed switches include changes in both seed and pose and cannot isolate better seed selection.

At the selected checkpoint the pooled acceptance changes were −0.28 pp at 0.23 and −0.77 pp at 0.49. At epoch 12, the pooled 0.49 change was −1.85 pp [−3.37, −0.23] pp.

At epoch 5, Val centered MSE was 0.01094 versus 0.01126 for the calibrated anchor, alongside the decrease in pooled top-1. By epoch 12, Val centered MSE was 0.01130.

Matched full ABAG-Rank remains pending. The earlier local results used the older split, and a complete matching PAE and ESM export is still needed.

I would first inspect the changed picks with the largest DockQ losses to see where the correction overrides a good native choice.

## Cost and reproducibility

Alderaan GPU 7 (RTX PRO 6000 Blackwell), Python 3.12.3, PyTorch 2.7.1+cu128, SciPy 1.17.1, NumPy 2.4.1 and Gemmi 0.6.7. The model has 46,250 parameters and fitted anchor slope 0.73382348. Cache extraction took 42.9 min (0.97 newly extracted inputs/s) and produced 3.01 GiB. Fit plus evaluation took 18.4 min. Median epoch optimization and Val times were 77.9 s and 11.1 s, and the final random-500 pass took 15.2 s. Peak host memory was 1.5 GiB, and peak GPU memory was 9.4 GiB device-wide, including the existing holder.

The readiness audit needed a NumPy integer serialization fix. The feature cache and training revision were unchanged. GPU 7 resumed folding after the run.

The checkpoint folders, raw saved scores, per-input data and logs remain on Alderaan at `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/geometry-rank-v1/fulltrain12` and its parent.

[Matched scorecard CSV](scorecard.csv) · [Reproducible postprocessing](report.py)
