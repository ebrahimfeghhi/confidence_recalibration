# DockQ percentile ridge regression (issue #42)

## Results

At launch, 83 distinct inputs from 83 merged Train clusters had all 450 original poses and all three BioEmu2 replicas committed. The frozen cohort contains 240 scored interfaces, with 105,854 eligible pose/interface rows out of 108,000. The 2,146 undefined iRMSD rows are omitted identically for all three methods; no scored interface was dropped. The cohort is enriched for shipped iPTM misses (41 miss inputs, 41 success inputs, one with no acceptable pose). Val and Test are untouched.

| Method | Mean selected top-1 DockQ | Paired ridge minus method (95% CI) |
|---|---:|---:|
| Shipped iPTM | 0.503154 | +0.001185 (−0.007860, +0.011303) |
| BioEmu2 alone | 0.434198 | +0.070142 (+0.027127, +0.117385) |
| Ridge | 0.504340 | |

The outer-fold input counts were 17, 17, 17, 16 and 16. The selected regularization strengths were 1, 1, 0.1, 0.1 and 1, respectively. Ridge does not show a meaningful improvement over shipped iPTM on this completed Train subset. It improves over selecting purely by BioEmu2 stability.

## Method

The target for each original pose is the average-tie ascending DockQ rank minus one, divided by 449, calculated across all 450 original poses of its scored interface before excluding undefined iRMSD. The four predictors are shipped interface iPTM, mean of the three replica iRMSDs, their population standard deviation, and raw iPTM multiplied by mean iRMSD. A linear ridge model with an unpenalized intercept minimizes weighted mean squared percentile error plus λ times the squared norm of the standardized-feature coefficients. Fit weights sum to one; each input, its interfaces, and each eligible pose within an interface receive equal weight at their respective level. Weighted means and standard deviations are estimated on the training portion of each fit only.

Sort the frozen merged cluster IDs, permute them with NumPy seed 42, and divide into five almost equally sized folds. For each outer fold, use the other four folds as rotating inner holdouts for λ in {0.001, 0.01, 0.1, 1}; pool the inner out-of-fold input-level top-1 DockQ values with equal input weighting. Select the λ with highest mean, breaking an exact tie toward stronger regularization. Refit on the four outer training folds and evaluate each outer holdout once. On the common defined candidate pool, choose the highest shipped iPTM, lowest mean iRMSD, or highest predicted percentile. Ties resolve by ascending original seed and sample. Evaluate the true DockQ of the original selected pose, average the interface scores within an input, and then average inputs equally. The paired intervals use 10,000 bootstrap resamples of merged clusters (seed 4242) on the fixed outer-fold predictions.

## Reproducibility

- `ridge42.py`: complete CPU-only nested CV implementation; includes weighted normal-equation checks and train/holdout cluster disjointness assertions.
- `results/cohort.json`: frozen cutoff, all input/cluster IDs, exact original pose and endpoint counts, selection hash and SQLite endpoint record hashes.
- `results/fold_assignments.csv`, `results/inner_cv.csv`, `results/models.json`: outer folds, every inner evaluation, fitted means/scales/intercepts/coefficients, and selected lambdas.
- `results/coverage.csv`: eligible and undefined pose counts per interface.
- `results/per_input.csv`, `results/per_interface.csv`: held-out selected DockQ values and selected original pose IDs.
- `results/means.csv`, `results/paired_differences.csv`, `results/summary.json`: final metrics and paired intervals.

Run on Alderaan with the #41 root directory, `results/cohort.json` and a separate output directory as the three arguments to `ridge42.py`. The code validates all 1,350 endpoint keys and the saved SQLite index digest for every input. A second run reproduced all output files byte-for-byte. No inference was launched and the ongoing three-GPU campaign was uninterrupted.
