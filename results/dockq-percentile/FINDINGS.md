# DockQ percentile experiment findings

The percentile head improved ranking within one seed on the comparison complexes. When it had to pick one pose from all available seeds, shipped iPTM selected higher-quality poses on average.

## How the comparison was made

The analysis used uncropped poses from 365 fitted complexes (738 interfaces) and 92 comparison complexes (202 interfaces). The comparison pool held 83,340 scored pose–interface rows. Each scorer ranked the same poses against the same reference and pose-specific chain pair. The percentile targets came from each interface’s full pose pool. One full pass is ten sampler sweeps. These results predate the SAbDab2 splits. [Original diagnostic report and scripts](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/c87533cbc6660ef88632f9615cc7cfd99ac87d30/extra_training/analysis/dockq_percentile_diagnostics)

## What changed with the number of seeds

The table uses the checkpoint after 16 full passes. The one- and three-seed settings each average five draws of eligible seeds. Each row pairs the two scorers on the same candidate poses. The three-seed row covers 184 of the 202 interfaces.

| Candidates | Spearman, shipped → tuned | Mean selected DockQ, shipped → tuned |
| --- | ---: | ---: |
| One seed | 0.065 → 0.123 | 0.411 → 0.417 |
| Three seeds | 0.156 → 0.180 | 0.482 → 0.463 |
| All saved seeds | 0.197 → 0.205 | 0.511 → 0.477 |

Across all saved seeds, the fraction of top-ranked poses above DockQ 0.49 fell from **59.6% to 50.9%**. The paired complex bootstrap gave a 95% interval of **−14.9 to −3.3 percentage points** for that change. The one-seed mean DockQ gain of 0.006 is a point estimate. [Seed-budget table](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/c87533cbc6660ef88632f9615cc7cfd99ac87d30/extra_training/analysis/dockq_percentile_diagnostics/tables/a2_budgets.csv) · [Paired bootstrap](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/c87533cbc6660ef88632f9615cc7cfd99ac87d30/extra_training/analysis/dockq_percentile_diagnostics/tables/a3_bootstrap.csv)

## What the loss showed

After 16 full passes, the comparison percentile MSE was **0.0849**, versus **0.0823** for the constant 0.5 on the same targets. About **29%** of the variation in prediction error came from differences in mean error between seeds of the same interface. Subtracting each seed’s mean error after observing its targets would lower MSE to **0.0507**. A constant offset within a seed leaves that seed’s ranking unchanged and can change how its poses rank against other seeds. The subtraction uses ground-truth labels and measures where the error sits. [Calibration table](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/c87533cbc6660ef88632f9615cc7cfd99ac87d30/extra_training/analysis/dockq_percentile_diagnostics/tables/a1_summary.csv) · [Error decomposition](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/c87533cbc6660ef88632f9615cc7cfd99ac87d30/extra_training/analysis/dockq_percentile_diagnostics/tables/a1b_seed_offsets.csv)
