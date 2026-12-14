# Ground-truth iTM results on frozen SAbDab2 Train and Val

On both splits, median pooling had the highest Spearman and mean pooling had the best mean top-1 DockQ. On pooled Val, mean pooling selected poses with mean DockQ 0.632, compared with 0.523 for shipped iPTM. The fraction above DockQ 0.23 rose from 64.27% to 81.53% on those same candidates.

| Split | Inputs | References | Saved poses | Scored interfaces | Scored pose–interface rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2,135 | 3,662 | 320,250 | 6,781 | 1,017,150 |
| Val | 364 | 502 | 54,600 | 1,029 | 154,350 |

The CSV preserves 114,600 rows without native interface contact and 450 Train rows from three interfaces without observed cross-chain frame–residue pairs. These rows have an empty true iTM score. Every scored interface has 150 valid poses. Both ranking tables use the same scored candidate pools for all four scorers.

## Within-seed ranking

| Split | Score | Spearman | Mean top-1 DockQ | Top-1 > 0.23 | Top-1 > 0.49 |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | Shipped iPTM | 0.068 | 0.422 | 51.53% | 46.78% |
| Train | Mean true iTM | 0.602 | 0.520 | 67.63% | 54.28% |
| Train | Max true iTM | 0.453 | 0.508 | 66.81% | 53.59% |
| Train | Median true iTM | 0.653 | 0.517 | 67.06% | 54.24% |
| Val | Shipped iPTM | 0.101 | 0.478 | 59.21% | 53.80% |
| Val | Mean true iTM | 0.597 | 0.549 | 69.00% | 59.52% |
| Val | Max true iTM | 0.394 | 0.530 | 68.35% | 57.64% |
| Val | Median true iTM | 0.613 | 0.547 | 68.63% | 59.37% |

## Pooled ranking across all five seeds

| Split | Score | Spearman | Mean top-1 DockQ | Top-1 > 0.23 | Top-1 > 0.49 |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | Shipped iPTM | 0.155 | 0.471 | 57.55% | 52.58% |
| Train | Mean true iTM | 0.667 | 0.619 | 79.41% | 67.01% |
| Train | Max true iTM | 0.545 | 0.600 | 78.34% | 65.89% |
| Train | Median true iTM | 0.705 | 0.616 | 79.12% | 66.92% |
| Val | Shipped iPTM | 0.153 | 0.523 | 64.27% | 60.30% |
| Val | Mean true iTM | 0.677 | 0.632 | 81.53% | 68.47% |
| Val | Max true iTM | 0.494 | 0.601 | 79.09% | 66.25% |
| Val | Median true iTM | 0.681 | 0.627 | 80.91% | 68.30% |

Within-seed ranking selects among 30 poses and averages the metrics across seeds. Pooled ranking selects among 150 poses. Reference and interface metrics are averaged to give each model input equal weight. The true iTM scores use observed reference pairs and the uncropped chain-pair normalization. Mean observed-pair coverage was 72.9% on Train and 70.3% on Val.

## Reproduction

Use the [scoring workflow](README.md) and the frozen manifest with SHA-256 `fa98b5c78a91b36be84d937306c526f3dcef84bb19a37b902e57e86b3d09da2e`. The score CSV is stored in the documented Alderaan output folder. Its SHA-256 is `ebb112666cafcdbb235d101a0334082f3f643f5a57ba44f24b1cda46c856cbf5`.
