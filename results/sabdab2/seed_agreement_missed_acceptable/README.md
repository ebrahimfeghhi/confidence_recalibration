# Seed agreement when shipped iPTM misses an acceptable pose

## Results

All 6,784 Train and 1,029 Val scored interfaces were checked using the common complete 15-seed pose-to-pose DockQ matrix snapshot (15 seeds × 30 sibling poses per interface). The analysis retained the interfaces with at least one original pose scoring DockQ > 0.23 for which the highest shipped iPTM pose had DockQ ≤ 0.23. This yields 1,711 Train interfaces from 576 inputs and 256 Val interfaces from 93 inputs.

For each interface, select three original poses from the 450 candidates and compute the mean pairwise agreement among the 30 sibling poses in each selected pose's seed. Agreement is the average of the two directional pose-to-pose DockQ values for each of the 435 unordered non-self pairs. Use the existing score and per-pose chain mapping verified by the matrix plan. Exact ties resolve by ascending original seed/sample order. The default agreement convention retains the cached zero reference direction where no interface contacts are present, with counts preserved. Each interface receives equal weight in the primary result.

| Seed containing | Train mean agreement | Val mean agreement |
|---|---:|---:|
| Highest iPTM pose (incorrect) | **0.2401** | **0.3784** |
| Highest DockQ pose | 0.1315 | 0.2290 |
| Highest iPTM acceptable pose | 0.1751 | 0.2440 |

| Paired agreement difference vs. highest iPTM seed | Train (95% CI) | Val (95% CI) |
|---|---:|---:|
| Highest DockQ seed | −0.1087 (−0.1283, −0.0906) | −0.1494 (−0.1998, −0.1004) |
| Highest iPTM acceptable seed | −0.0650 (−0.0833, −0.0473) | −0.1344 (−0.1865, −0.0858) |

Intervals use 10,000 paired bootstrap draws of whole model inputs, retaining all eligible interfaces for each sampled input. Across these misses, the seed favored by iPTM has substantially more internally similar poses, even when compared against the acceptable pose that iPTM itself scores highest. This is a conditional descriptive association and does not identify a causal reason for the selection mistake.

## Additional checks

Input-equal weighting (average eligible interfaces within each distinct input, then inputs equally) produces the same pattern.

| Seed containing | Train | Val |
|---|---:|---:|
| Highest iPTM pose | 0.2858 | 0.4170 |
| Highest DockQ pose | 0.1521 | 0.2438 |
| Highest iPTM acceptable pose | 0.1930 | 0.2663 |

A defined-only sensitivity excludes pairs involving either no-contact starting pose and uses the identical complete-case interfaces for all three seeds (1,691 Train and 254 Val). The three mean agreements are 0.2554, 0.1404 and 0.1855 for Train, and 0.3973, 0.2419 and 0.2579 for Val. The ordering persists.

The two acceptable selections came from the same seed in 497/1,711 Train and 114/256 Val cases and were the identical pose in 297 and 81 cases, respectively. These overlaps remain in the paired comparison. The selected highest DockQ seed and incorrect top-iPTM seed coincide in 91 Train and 4 Val cases. The corresponding counts for highest-iPTM acceptable seed are 214 and 25.

## Reproducibility

- `analyze.py` loads the existing 15-seed directional DockQ matrices and verifies the plan digests, interface identities, exact seed/sample axes, shipped iPTM, native DockQ and pose-specific chain pair mappings. It performs no GPU inference or new DockQ calculations.
- `results/per_interface.csv` contains every selected interface and all three original pose IDs, native DockQ values, iPTM values, within-seed agreement means, no-contact counts and overlap flags.
- `results/input_coverage.csv` counts all tested inputs and interfaces, including cases with no acceptable pose or successful selection.
- `results/summary.csv` reports both weighting conventions, both contact-handling conventions, paired bootstrap intervals, and paired win/tie/loss counts.
- `results/overlap_counts.csv` and `results/source.json` document overlapping selections and exact source snapshot hashes.

Run `python analyze.py CACHE_DIRECTORY OUTPUT_DIRECTORY --workers 6` with `CACHE_DIRECTORY` pointing to `training_ready/pose-to-pose-dockq-15seeds` on Alderaan. This is the original 15-seed snapshot with complete agreement coverage for both splits; newer folding waves were outside that matched snapshot. No Test inputs were included.
