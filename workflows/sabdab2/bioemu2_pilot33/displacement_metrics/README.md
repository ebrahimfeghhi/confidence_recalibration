# BioEmu2 displacement metrics conditional on shipped iPTM

Follow-up to issue #33 using its frozen 50-complex Train cohort and all 22,500 already saved direct 70 ns endpoints. No new GPU sampling or changes to folding. The starting prediction is the reference and the corresponding displaced endpoint is the model. The selected primary interface's exact per-pose mapped chains are preserved. The antibody chain and antigen chain are identified via the reference roles table.

## Metrics

- iRMSD uses N, Cα, C and O of residues forming the starting interface at the strict 10 Å heavy-atom cutoff, after optimal proper-rotation superposition of the interface.
- LRMSD aligns on the antigen chain backbone and measures the corresponding antibody chain backbone displacement. The standard DockQ LRMSD orientation is also recorded because DockQ uses the longer partner as receptor (37 of 50 inputs have antigen as receptor).
- Fnat is the fraction of starting residue-pair contacts at the strict 5 Å heavy-atom cutoff retained in the displaced pose.
- DockQ similarity is the conventional average of Fnat, `1/(1+(iRMSD/1.5)^2)`, and `1/(1+(standard LRMSD/8.5)^2)`. The same formula using antigen-aligned LRMSD is a recorded sensitivity metric. See [DockQ v2 (Mirabello and Wallner)](https://doi.org/10.1093/bioinformatics/btae586).

Exact sparse minimum-distance calculation uses matching atoms from the saved native coordinate arrays. The original #33 Cα-only 8 Å iRMSD is retained as a separate sensitivity. Fnat/DockQ are undefined for 870 poses without initial 5 Å contacts; iRMSD is undefined for 412 without a 10 Å interface, and antibody LRMSD is defined for every pose. The common four-metric subset contains 21,630 poses. All finite geometry-flagged poses are retained (264), and no missing values are imputed. All 50 inputs are represented in every analysis.

## Conditional association

Within each complex and candidate subset, transform the metric, native DockQ and shipped iPTM into average-tie ranks. Regress each of the first two rank vectors on an intercept and the iPTM rank. The Pearson correlation of the two residual vectors is partial Spearman. Computed for each metric's available poses and on the common four-metric subset. The summary means give each distinct complex equal weight. Bootstrap percentile intervals resample complexes (10,000 replicates). For readability, signs of iRMSD and LRMSD are reversed in the summary figure and tables, so positive correlations consistently mean higher stability predicts better native DockQ. The per-complex CSV includes both raw-sign and stability-oriented correlations. Each stratum is defined by the original shipped iPTM winner, and these subgroup results describe that enriched cohort.

| Stability metric | All 50 partial ρ | Acceptable winner (25) | Incorrect winner (25) | All 50 95% CI |
|---|---:|---:|---:|---:|
| −iRMSD | 0.0764 | 0.1003 | 0.0526 | [0.0416, 0.1125] |
| −antibody LRMSD | 0.0326 | 0.0283 | 0.0369 | [−0.0188, 0.0825] |
| Fnat | 0.0726 | 0.0925 | 0.0527 | [0.0333, 0.1144] |
| DockQ similarity | 0.0741 | 0.0828 | 0.0653 | [0.0318, 0.1174] |

The common subset offers paired comparison across metrics. The conditional association is small for interface stability, contact retention and DockQ, and uncertain for antibody ligand displacement. An association does not demonstrate an improvement in top-one selection.

## Validation

`validate_dockq.py` compares 12 defined cases spanning small and large complexes and both receptor orientations, plus two no-contact cases, against installed DockQ v2's exhaustive `operations_nocy` distance and Fnat functions, using identical PDB-precision coordinates. Fnat matches exactly and maximum DockQ disagreement is below 0.000001. The installed Cython variant's early-exit rule misses close contacts when first-tested atoms in a malformed residue pair are separated by more than sqrt(1000) Å; one actual example missed three of 29 starting 5 Å contacts and 25 of 249 starting 10 Å residue pairs. Exhaustive distance checks and KD-tree results agree. The original native DockQ ground truth was computed with OST and this finding concerns the installed DockQ Cython variant used only as an attempted validation reference.

## Files

- `displacement_metrics.py`, `validate_dockq.py`: CPU analysis and independent validation.
- `pose_displacement_metrics.csv.gz`: all 22,500 poses and the four metrics plus sensitivities.
- `partial_spearman_by_complex.csv`: four primary and three supplementary metrics, available and common subsets, separately per complex.
- `partial_spearman_summary.csv`: equal-complex means, distributions and bootstrap intervals by stratum.
- `coverage.json`, `dockq_validation.json`: completeness and implementation checks.
- `partial_spearman.png`, `partial_spearman.pdf`: common-subset distribution plot.
