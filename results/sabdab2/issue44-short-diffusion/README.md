# Short-diffusion pose agreement

Preliminary results for [issue #44](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/44), collected on 22 December 2026 while CPU scoring was still running. The scope is SAbDab2 Train and Val, with five original cached trunks per model input and 30 poses per trunk. Each new pose uses 20 denoising steps, with the same cached trunk and matched initial diffusion seed as the original 200-step procedure. All poses are uncropped. Test is excluded.

## 30-pose agreement comparison

![Matched 20- and 200-step agreement](agreement_20_vs_200_steps.png)

| Split | Matched seeds | Spearman | Pearson | Mean absolute error | Mean signed difference (20 minus 200) | Mean within-input Spearman |
|---|---:|---:|---:|---:|---:|---:|
| Train | 6,926 | 0.984 | 0.988 | 0.038 | +0.007 | 0.505 |
| Val | 1,121 | 0.984 | 0.985 | 0.041 | +0.012 | 0.559 |

The overall agreement signal is reproduced closely. The within-input Spearman averages a separate correlation across the five seeds of each fully scored input with nonconstant agreement scores (1,384 Train and 224 Val inputs).

## Number of short-diffusion poses

![Agreement versus subset size](agreement_by_number_of_20step_poses.png)

| 20-step poses | Train Spearman | Val Spearman | Train MAE | Val MAE |
|---:|---:|---:|---:|---:|
| 5 | 0.964 | 0.963 | 0.057 | 0.061 |
| 10 | 0.976 | 0.976 | 0.046 | 0.050 |
| 15 | 0.980 | 0.980 | 0.042 | 0.045 |
| 30 | 0.983 | 0.984 | 0.038 | 0.042 |

This later snapshot includes 7,294 Train and 1,181 Val input–seed pairs. Each 5-, 10-, and 15-pose condition uses 100 reproducible random subsets without replacement from the 30 short-diffusion poses. Each subset is compared against agreement of all 30 original 200-step poses using the same input and seed. The plotted means and error bars are the mean and standard deviation across subset draws. The 30-pose condition has one deterministic estimate. The two figures intentionally retain their respective snapshots so the previously reported results reproduce exactly.

## Agreement calculation

For each reference interface and seed, agreement is the average of symmetric pairwise DockQ over all distinct pose pairs. Pair symmetry is calculated as `(DockQ(i,j) + DockQ(j,i)) / 2`. The full 30-pose mean therefore includes 435 pairs. The pipeline uses the established OST reference chain-mapping convention, including joint one-to-one mappings for identical chains, and the original atom policies. A pose without interchain contacts has zero DockQ when serving as the reference pose. Interfaces are averaged within a reference, then references within the distinct model input. Inputs without scorable interfaces are excluded from the agreement analysis. Agreement concerns similarity between predicted poses. Ground-truth DockQ against the experimental structure is a separate measure.

## Files and reproduction

| File | Purpose |
|---|---|
| `matched_interface_seed_agreement.csv.gz` | Exact per-interface/seed old and new agreement rows for the first figure (23,826 rows). |
| `subset_snapshot.npz` | Matched input IDs, split, seeds, full old/new scores, and 100 subset estimates per smaller pose count for the second figure. |
| `metrics.json` | Full-precision reported metrics and subset variability. |
| `export_matched_agreement.py` | Rebuild the paired-row snapshot from committed scoring shards on Alderaan. |
| `build_subset_snapshot.py` | Rebuild subset estimates from committed agreement matrices, verifying the saved 5- and 10-pose values. |
| `plot_agreement.py` | Recreate both figures and `metrics.json` from the archived snapshots. |

Run `python plot_agreement.py` with NumPy, pandas, SciPy and Matplotlib installed. No GPU work is needed. To generate a new snapshot from the server-side experiment directory, use the `export_matched_agreement.py` and `build_subset_snapshot.py` commands with `extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue44-short-diffusion` as the first argument and the desired output file as the second. The archived snapshots are sufficient to reproduce these exact preliminary results.
