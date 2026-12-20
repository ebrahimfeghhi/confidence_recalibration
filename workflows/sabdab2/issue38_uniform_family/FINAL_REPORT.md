# Issue #38: 50-epoch uniform-family run completed

All 50 epochs and the complete epoch-zero and end-of-epoch evaluations finished. Folding was restored and verified before this report. The final checkpoint is epoch 50. No validation-based checkpoint selection or continuation was performed.

| Quantity | Result |
|---|---:|
| Real interface draws | 339,200 |
| Global optimizer steps | 113,100 |
| Training pose-interface examples | 152,640,000 |
| Unique interfaces sampled across run | 5,116 of 6,784 |
| Unique inputs sampled | 1,882 of 2,135 |
| Family draw count min / mean / max | 1430 / 1527.9 / 1635 |
| Mean Train epoch time | 18.82s |
| Mean full Train evaluation | 5.00s |
| Mean full Val evaluation | 0.74s |
| Complete distributed job | 21.27 min |
| Folding pause wall | 23.71 min |
| Restartable checkpoints | 51 including epoch zero |

## Fixed final checkpoint vs shipped

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | equal_family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | equal_family | 50 | 0.01799 | 0.5584 | 68.21% | 63.58% | 43.82% | 0.1990 |
| Train | equal_input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | equal_input | 50 | 0.01728 | 0.4954 | 60.86% | 55.56% | 38.98% | 0.1778 |
| Val | equal_family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | equal_family | 50 | 0.01558 | 0.5687 | 71.49% | 64.58% | 41.39% | 0.2023 |
| Val | equal_input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | equal_input | 50 | 0.01556 | 0.5210 | 65.61% | 59.39% | 37.08% | 0.1620 |

## Verification and resources

- Exactly 6,784 actual interface draws and 2,262 global optimizer steps in every epoch. Two zero-weight final padding slots per epoch were excluded from counts and online loss. Final AdamW step counters all equal 113,100.
- All 51 full evaluations on each split checked for identical, unique ordered interface keys. Val includes all 1,029 scored interfaces; one of its 364 input instances has no native-contact target.
- Frozen checkpoint buffers bitwise equal from epoch zero to epoch 50. Final model parameters finite.
- Peak sampled aggregate RAM 116.5 GB and CPU 7.4 cores; minimum host free CPU 253.1. Sampled device memory peaks including holders: {'3': 5385, '4': 5355, '7': 5361}.
- Original folding service and workers restored, stop guard unchanged, fresh export progress on all cards: {'3': {'fold_count_delta': 2, 'new_exporter_pids': [2717682], 'worker_state': 'R'}, '4': {'fold_count_delta': 2, 'new_exporter_pids': [2717719], 'worker_state': 'R'}, '7': {'fold_count_delta': 2, 'new_exporter_pids': [2717742], 'worker_state': 'R'}}.
- Final checkpoint: `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue38-uniform-family/checkpoints/epoch050.pt`. All checkpoint weights remain on Alderaan. Complete metrics, plots and schedule in this branch.
