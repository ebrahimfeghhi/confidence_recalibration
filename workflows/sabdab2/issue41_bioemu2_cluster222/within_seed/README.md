# Within-seed ranking on 94 completed BioEmu2 inputs

The source is the first 94 fully completed inputs from issue #41. The cohort is frozen in `results94/cohort.json` and contains one input per merged Train cluster. All 1,350 committed replica rows per input and their saved SQLite digests are checked. This reproduces the previously reported 94-input result exactly.

## Results

| Method | Mean selected DockQ | DockQ > 0.23 | DockQ > 0.49 | Spearman | First acceptable rank |
|---|---:|---:|---:|---:|---:|
| Random | 0.39884 | 50.79% | 42.28% | — | — |
| Shipped iPTM | 0.40405 | 51.50% | 43.23% | 0.11661 | 7.47 |
| BioEmu2 stability | 0.40132 | 50.61% | 42.80% | 0.03885 | 5.38 |
| Oracle | 0.53396 | 70.41% | 54.73% | — | — |

The paired BioEmu2-minus-iPTM top-1 DockQ difference is −0.00272 (95% input-bootstrap interval −0.01642 to +0.01221). The first acceptable rank difference is −2.09 (−3.17 to −1.07). This completed Train subset is enriched for shipped iPTM misses and is not representative of final cohort or held-out performance.

## Method

For each of 272 scored interfaces, independently evaluate each of the 15 original seeds containing 30 sibling poses. Only poses with all three finite interface-specific iRMSDs enter the common comparison pool for every method. Among 122,400 pose/interface rows, 3,220 are undefined; two of 4,080 interface-seed groups have no eligible poses and are explicitly recorded. No scored interface has all seeds excluded. Rank the eligible poses by shipped iPTM (descending) or by the arithmetic mean iRMSD across the three direct 1 μs replicas (ascending). Ties resolve by the original sample index. For Random, use the expected selected DockQ (the mean over eligible poses) and the fraction of eligible poses exceeding the two quality thresholds. For Oracle, use the maximum eligible DockQ and whether it exceeds the thresholds.

Spearman is computed per seed using iPTM or negative mean iRMSD and true DockQ, with average ranks for ties. If either correlation is undefined because scores or labels are constant, the seed's correlation is undefined for both methods (72 nonempty groups). The first acceptable rank is one-based and computed among the same eligible poses only in seeds containing a pose with DockQ > 0.23 (2,538 groups). Average each metric across seeds within a reference interface, then across scored reference interfaces within an input, then across inputs equally. Missing metric values are omitted only for that metric. The paired intervals use 10,000 resamples of entire inputs (NumPy seed 42), retaining their within-input aggregation.

## Reproduction

`within_seed41.py ROOT OUTPUT --cohort results94/cohort.json` reads the existing #41 endpoint SQLite databases on Alderaan. Use `--count 94` to reconstruct the first 94 completed inputs from saved completion timestamps. The fixed cohort is preferable for exact reproduction. `results94/per_seed.csv` records the original seed, eligible pose count, selected original sample and metric values; `per_interface.csv` and `per_input.csv` provide the successive aggregations. `summary.csv`, `paired_differences.csv`, `cohort.json` and `coverage.json` provide the final results, paired intervals and exact coverage. The analysis uses CPU only and does not interrupt inference.
