# Sequential step-size experiment

Complete 3-replica pairs: 48/96 at 1 μs steps and 0/96 at 0.5 μs steps. 0/96 pairs are complete for both.
A trajectory has 15 or 30 frames. Every frame is aligned and scored relative to its own original pose. The endpoint metric uses the frame at each whole microsecond. The comparable cumulative mean uses the same whole-microsecond frame times in both arms, excluding the starting pose. The finer arm also reports its cumulative mean across all half-microsecond frames. Each pose score is averaged across the three independent trajectories before ranking. Lower iRMSD wins; ties are unsuccessful.
Direct 10 μs comparisons use identical eligible pairs and three-replica averages, with either the first three direct indices or the same 2,000 sampled three-index subsets from the 30-replica direct pool. Bootstrap intervals resample matched original round IDs, with the extra pilot fixed.

| Cohort | Method | Time | Score | Rescue | Retention | Balanced accuracy |
|---|---|---:|---|---:|---:|---:|
| available | seq1000 | 10 μs | endpoint | 50.00% | 45.45% | 47.73% |
| available | seq1000 | 10 μs | whole_us_mean | 53.85% | 45.45% | 49.65% |
| available | seq1000 | 15 μs | endpoint | 50.00% | 40.91% | 45.45% |
| available | seq1000 | 15 μs | whole_us_mean | 53.85% | 45.45% | 49.65% |
| available | direct_first3 (seq1000) | 10 μs | endpoint | 57.69% | 40.91% | 49.30% |
| available | direct_subset3 (seq1000) | 10 μs | endpoint | 60.53% | 55.72% | 58.13% |

![Step-size curves](step_size_curves.png)

[All time points and bootstrap intervals](metrics.csv) · [Coverage](coverage.csv) · [Paired differences](paired_bootstrap.csv) · [Per-pair scores](per_pair.csv.gz)
