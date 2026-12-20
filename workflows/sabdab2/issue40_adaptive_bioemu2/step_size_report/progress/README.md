# Sequential step-size experiment

Complete 3-replica pairs: 96/96 at 1 μs steps and 48/96 at 0.5 μs steps. 48/96 pairs are complete for both.
A trajectory has 15 or 30 frames. Every frame is aligned and scored relative to its own original pose. The endpoint metric uses the frame at each whole microsecond. The comparable cumulative mean uses the same whole-microsecond frame times in both arms, excluding the starting pose. The finer arm also reports its cumulative mean across all half-microsecond frames. Each pose score is averaged across the three independent trajectories before ranking. Lower iRMSD wins; ties are unsuccessful.
Direct 10 μs comparisons use identical eligible pairs and three-replica averages, with either the first three direct indices or the same 2,000 sampled three-index subsets from the 30-replica direct pool. Bootstrap intervals resample matched original round IDs, with the extra pilot fixed.

| Cohort | Method | Time | Score | Rescue | Retention | Balanced accuracy |
|---|---|---:|---|---:|---:|---:|
| available | seq1000 | 10 μs | endpoint | 48.98% | 48.94% | 48.96% |
| available | seq1000 | 10 μs | whole_us_mean | 51.02% | 55.32% | 53.17% |
| available | seq1000 | 15 μs | endpoint | 48.98% | 48.94% | 48.96% |
| available | seq1000 | 15 μs | whole_us_mean | 51.02% | 53.19% | 52.11% |
| available | direct_first3 (seq1000) | 10 μs | endpoint | 55.10% | 51.06% | 53.08% |
| available | direct_subset3 (seq1000) | 10 μs | endpoint | 58.58% | 59.50% | 59.04% |
| matched | seq1000 | 10 μs | endpoint | 50.00% | 45.45% | 47.73% |
| matched | seq1000 | 10 μs | whole_us_mean | 53.85% | 45.45% | 49.65% |
| matched | seq1000 | 15 μs | endpoint | 50.00% | 40.91% | 45.45% |
| matched | seq1000 | 15 μs | whole_us_mean | 53.85% | 45.45% | 49.65% |
| matched | direct_first3 (seq1000) | 10 μs | endpoint | 57.69% | 40.91% | 49.30% |
| matched | direct_subset3 (seq1000) | 10 μs | endpoint | 60.53% | 55.72% | 58.13% |
| available | seq500 | 10 μs | endpoint | 42.31% | 45.45% | 43.88% |
| available | seq500 | 10 μs | whole_us_mean | 50.00% | 40.91% | 45.45% |
| available | seq500 | 10 μs | all_frame_mean | 53.85% | 36.36% | 45.10% |
| available | seq500 | 15 μs | endpoint | 53.85% | 36.36% | 45.10% |
| available | seq500 | 15 μs | whole_us_mean | 50.00% | 40.91% | 45.45% |
| available | seq500 | 15 μs | all_frame_mean | 50.00% | 40.91% | 45.45% |
| available | direct_first3 (seq500) | 10 μs | endpoint | 57.69% | 40.91% | 49.30% |
| available | direct_subset3 (seq500) | 10 μs | endpoint | 60.53% | 55.72% | 58.13% |
| matched | seq500 | 10 μs | endpoint | 42.31% | 45.45% | 43.88% |
| matched | seq500 | 10 μs | whole_us_mean | 50.00% | 40.91% | 45.45% |
| matched | seq500 | 10 μs | all_frame_mean | 53.85% | 36.36% | 45.10% |
| matched | seq500 | 15 μs | endpoint | 53.85% | 36.36% | 45.10% |
| matched | seq500 | 15 μs | whole_us_mean | 50.00% | 40.91% | 45.45% |
| matched | seq500 | 15 μs | all_frame_mean | 50.00% | 40.91% | 45.45% |
| matched | direct_first3 (seq500) | 10 μs | endpoint | 57.69% | 40.91% | 49.30% |
| matched | direct_subset3 (seq500) | 10 μs | endpoint | 60.53% | 55.72% | 58.13% |

![Step-size curves](step_size_curves.png)

[All time points and bootstrap intervals](metrics.csv) · [Coverage](coverage.csv) · [Paired differences](paired_bootstrap.csv) · [Per-pair scores](per_pair.csv.gz)
