# Issue 34 pilot: static ridge with pose agreement

This isolated CPU analysis uses the original 50 #33 Train inputs and exact frozen primary reference interfaces, with the original five test-ID sets from #33. It verifies the 450 pose identities, independent calculator/score rows, pose-specific chain assignments, source-plan hashes and archive hashes against the original #28 directional matrix cache. All matrices use the `all_atoms` policy. There are 3,600 primary-interface rows with equivalent-copy native mapping provenance; their assignment is inherited from the native-reference mapping used in #26, and the agreement calculation uses only the mapped predicted structures. No native coordinates or labels enter the agreement features.

## Feature export and fitting

`pilot_features.csv.gz` contains the two raw agreement means and valid neighbor denominators for all 22,500 poses, plus exact join keys, original static features, fold IDs, and the common-pool indicator. Every distinct pair uses the float64 arithmetic mean of both directional DockQ values. The diagonal is excluded, and directions that are undefined due to a no-contact reference are excluded symmetrically. All-neighbor agreement uses the other 449 poses; within-seed agreement uses the other 29 poses. Of 22,500 poses, 847 have no valid all-pose neighbor and 848 have no valid within-seed neighbor. The primary pool has no undefined all-pose agreement and one undefined within-seed agreement. Those missing feature ranks receive 0.5; other ranks are average ties rescaled over the finite values to [0,1]. No missing direction is assigned a measured zero. Agreement means are calculated before applying the pool restriction.

The common 21,630-pose pool is exactly #33's defined four-displacement-metric pool. Displacement features do not enter the regressions. All 22,500 poses are tested separately. The four-feature baseline comprises shipped iPTM, initial unique 5 Å residue pairs C, 10 Å interface residues R, and density C/max(R,1). Each predictor and native DockQ target is percentile-ranked independently within each candidate pool and interface. All models use Ridge(alpha=10) with intercept, training pose weight 1/N for each input normalized to mean 1, and the original #33 40/10 train/test folds. Descending prediction, descending raw iPTM, ascending seed/sample determine rankings. One primary interface per input, all 50 distinct merged groups given equal weight; paired 95% percentile bootstrap intervals resample those groups (10,000 draws).

## Common pool, 50 complexes

| Model | Top-1 acceptable | Mean top-1 DockQ | Top-5 acceptable | Mean best of 5 | Top-10 acceptable | Mean best of 10 |
|---|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 25/50 (50%) | 0.41078 | 26/50 | 0.43704 | 27/50 | 0.44800 |
| iPTM + C + R ridge | 26/50 (52%) | 0.41242 | 33/50 | 0.52074 | 33/50 | 0.52400 |
| Four-feature ridge | 29/50 (58%) | 0.43984 | 33/50 | 0.52202 | 33/50 | 0.52688 |
| + all-pose agreement | 29/50 (58%) | 0.45212 | 30/50 | 0.47190 | 31/50 | 0.49292 |
| + within-seed agreement | 30/50 (60%) | 0.45862 | 31/50 | 0.48706 | 31/50 | 0.49146 |
| + both agreement features | 29/50 (58%) | 0.44814 | 31/50 | 0.48828 | 32/50 | 0.50154 |

The shipped, three-feature and four-feature baseline checks pass exactly. The paired top-1 comparisons against four-feature ridge are:

| Addition | Rescues / losses | Success Δ (95% CI, pp) | Mean DockQ Δ (95% CI) |
|---|---:|---:|---:|
| All-pose | 5 / 5 | 0 [−12, 12] | +0.01228 [−0.06046, 0.08692] |
| Within-seed | 2 / 1 | +2 [−4, 8] | +0.01878 [−0.01052, 0.05406] |
| Both | 5 / 5 | 0 [−12, 12] | +0.00830 [−0.05946, 0.07948] |
| Both vs all-pose alone | 1 / 1 | 0 [−6, 6] | −0.00398 [−0.02604, 0.01696] |

Within-seed agreement gives the largest observed top-1 improvement on the common pool. All agreement variants lower the top-5/10 acceptable recovery of the four-feature baseline. The paired confidence intervals include zero.

## All 22,500 poses sensitivity

| Model | Top-1 acceptable | Mean top-1 DockQ | Top-5 acceptable | Top-10 acceptable |
|---|---:|---:|---:|---:|
| Shipped iPTM | 50% | 0.41078 | 52% | 54% |
| iPTM + C + R ridge | 58% | 0.44932 | 64% | 66% |
| Four-feature ridge | 58% | 0.44376 | 64% | 66% |
| + all-pose agreement | 58% | 0.45084 | 62% | 66% |
| + within-seed agreement | 58% | 0.44050 | 62% | 62% |
| + both agreement features | 58% | 0.44790 | 64% | 66% |

In the all-pose sensitivity, within-seed agreement rescues two and loses two versus four-feature ridge, with −0.00326 mean DockQ change. Combining both agrees with all-pose agreement in acceptable top-1 status across all 50. All data and weights remain frozen. No later seeds, Val, Test, new simulations or GPU work.

## Reproduce

Run `pilot_agreement.py` on Alderaan using the existing Protenix Python environment with scikit-learn, NumPy, pandas and SciPy. It asserts the original fold and baseline checks and the verified matrix joins; it includes synthetic missing-direction and tie-rank checks. `summary.csv` includes all 0.23/0.49/0.80 top-1/5/10 success and best DockQ metrics. `paired_changes.csv` gives paired bootstrap intervals and rescue/loss counts by threshold, K, comparison and original winner stratum, `per_complex_picks.csv` lists every selected prediction, and `audit.json` records matched source files/coverage. Only compact analysis files are included here, no structures or matrices.
