# Issue 39 overnight sweep

Updated 2026-12-20 01:47:00 AM EST. Started 2026-12-20 01:36:09 AM EST. Hard deadline 2026-12-20 01:36:09 PM EST.

**Screen:** 0/96 fully evaluated; 1/96 fit checks; 0 recorded failures. Triangle variants: skipped.
**Current:** {'run': 1, 'stage': 'evaluation', 'epoch': 1, 'time': 1797749218.2340612}.
**Folding:** training; verified restored: False.

Train: 2,135 inputs / 6,784 interfaces / 222 groups. Val: 364 inputs (363 scoreable) / 1,029 interfaces / 82 groups. Test untouched.
Raw target: centered MSE. Percentile target: ordinary MSE per revised user instruction. Both are reported on their respective scales.


Shipped equal-group benchmarks

| Split | Top-1 DockQ | ≥0.23 | Spearman |
|---|---:|---:|---:|
| Train | 0.5787 | 0.7052 | 0.2012 |
| Val | 0.5936 | 0.7443 | 0.2407 |

Triangle probe: 18.26 connected terms per cross pair; projected explicit Train indices 101.2 GB; spendable quota 7.7 GB. Existing cache has no residue indices or same-chain geometry. Explicit reconstruction is beyond available quota; a compact, chunked triangle implementation and GPU gradient/permutation validation would require additional engineering. The fixed grid takes precedence within the overnight budget.

[Live leaderboard](leaderboard.csv) · [Per-epoch metrics](epoch_metrics.csv) · [Fit checks](fit_checks.csv) · [Paired family bootstrap](paired_family_bootstrap.csv) · [Factors](factor_summary.csv)
