# Issue 39 overnight sweep

Updated 2026-12-20 02:07:19 AM EST. Started 2026-12-20 01:36:09 AM EST. Hard deadline 2026-12-20 01:36:09 PM EST.

**Screen:** 5/96 fully evaluated; 6/96 fit checks; 0 recorded failures. Triangle variants: skipped.
**Current:** {'run': 2, 'stage': 'screen', 'epoch': 1, 'step': 250, 'steps': 2262, 'elapsed_seconds': 2.339583793655038, 'real_draws': 750}.
**Folding:** training; verified restored: False.

Train: 2,135 inputs / 6,784 interfaces / 222 groups. Val: 364 inputs (363 scoreable) / 1,029 interfaces / 82 groups. Test untouched.
Raw target: centered MSE. Percentile target: ordinary MSE per revised user instruction. Both are reported on their respective scales.

Observed grid timing estimates 2.9s per fit check, 30.5s per epoch, 6.2h remaining fixed screen at current rate (extension time excluded).

Shipped equal-group benchmarks

| Split | Top-1 DockQ | ≥0.23 | Spearman |
|---|---:|---:|---:|
| Train | 0.5787 | 0.7052 | 0.2012 |
| Val | 0.5936 | 0.7443 | 0.2407 |

## Completed screen leaders (mean epochs 6–8)

| Run | Pool | Width | Projections trainable | Target | LR | Val DockQ | Δ shipped | Val ≥0.23 | Train Spearman |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| 003 | max | 16 | False | raw | 0.001 | 0.59075 | -0.00286 | 0.7369 | 0.1987 |
| 001 | max | 16 | False | raw | 0.0001 | 0.58375 | -0.00987 | 0.7406 | 0.2027 |
| 040 | attention | 64 | False | percentile | 0.0001 | 0.57547 | -0.01815 | 0.7314 | 0.1986 |
| 060 | logsumexp | 16 | True | percentile | 0.001 | 0.55771 | -0.03591 | 0.7002 | 0.1613 |
| 041 | attention | 64 | False | percentile | 0.0003 | 0.55512 | -0.03849 | 0.6923 | 0.1872 |

Triangle probe: 18.26 connected terms per cross pair; projected explicit Train indices 101.2 GB; spendable quota 7.7 GB. Existing cache has no residue indices or same-chain geometry. Explicit reconstruction is beyond available quota; a compact, chunked triangle implementation and GPU gradient/permutation validation would require additional engineering. The fixed grid takes precedence within the overnight budget.

Peak sampled account RAM 116.31 GB; peak account CPU 6.38 cores; minimum host free cores 261.0.

[Live leaderboard](leaderboard.csv) · [Per-epoch metrics](epoch_metrics.csv) · [Fit checks](fit_checks.csv) · [Paired family bootstrap](paired_family_bootstrap.csv) · [Factors](factor_summary.csv)
