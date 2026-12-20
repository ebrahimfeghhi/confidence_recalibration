# Sequential step-size experiment

Complete 3-replica pairs: 24/96 at 1 μs steps and 0/96 at 0.5 μs steps. 0/96 pairs are complete for both.
A trajectory has 15 or 30 frames. Every frame is aligned and scored relative to its own original pose. The endpoint metric uses the frame at each whole microsecond. The comparable cumulative mean uses the same whole-microsecond frame times in both arms, excluding the starting pose. The finer arm also reports its cumulative mean across all half-microsecond frames. Each pose score is averaged across the three independent trajectories before ranking. Lower iRMSD wins; ties are unsuccessful.
Direct 10 μs comparisons use identical eligible pairs and three-replica averages, with either the first three direct indices or the same 2,000 sampled three-index subsets from the 30-replica direct pool. Bootstrap intervals resample matched original round IDs, with the extra pilot fixed.

| Cohort | Method | Time | Score | Rescue | Retention | Balanced accuracy |
|---|---|---:|---|---:|---:|---:|
| available | seq1000 | 10 μs | endpoint | 38.46% | 63.64% | 51.05% |
| available | seq1000 | 10 μs | whole_us_mean | 38.46% | 54.55% | 46.50% |
| available | seq1000 | 15 μs | endpoint | 30.77% | 54.55% | 42.66% |
| available | seq1000 | 15 μs | whole_us_mean | 38.46% | 54.55% | 46.50% |
| available | direct_first3 (seq1000) | 10 μs | endpoint | 53.85% | 45.45% | 49.65% |
| available | direct_subset3 (seq1000) | 10 μs | endpoint | 47.71% | 59.13% | 53.42% |

![Step-size curves](step_size_curves.png)

[All time points and bootstrap intervals](metrics.csv) · [Coverage](coverage.csv) · [Paired differences](paired_bootstrap.csv) · [Per-pair scores](per_pair.csv.gz)
