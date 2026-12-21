# Sequential step-size experiment

Complete 3-replica pairs: 96/96 at 1 μs steps and 96/96 at 0.5 μs steps. 96/96 pairs are complete for both.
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
| matched | seq1000 | 10 μs | endpoint | 48.98% | 48.94% | 48.96% |
| matched | seq1000 | 10 μs | whole_us_mean | 51.02% | 55.32% | 53.17% |
| matched | seq1000 | 15 μs | endpoint | 48.98% | 48.94% | 48.96% |
| matched | seq1000 | 15 μs | whole_us_mean | 51.02% | 53.19% | 52.11% |
| matched | direct_first3 (seq1000) | 10 μs | endpoint | 55.10% | 51.06% | 53.08% |
| matched | direct_subset3 (seq1000) | 10 μs | endpoint | 58.58% | 59.50% | 59.04% |
| available | seq500 | 10 μs | endpoint | 40.82% | 48.94% | 44.88% |
| available | seq500 | 10 μs | whole_us_mean | 44.90% | 46.81% | 45.85% |
| available | seq500 | 10 μs | all_frame_mean | 46.94% | 46.81% | 46.87% |
| available | seq500 | 15 μs | endpoint | 51.02% | 46.81% | 48.91% |
| available | seq500 | 15 μs | whole_us_mean | 46.94% | 48.94% | 47.94% |
| available | seq500 | 15 μs | all_frame_mean | 44.90% | 48.94% | 46.92% |
| available | direct_first3 (seq500) | 10 μs | endpoint | 55.10% | 51.06% | 53.08% |
| available | direct_subset3 (seq500) | 10 μs | endpoint | 58.58% | 59.50% | 59.04% |
| matched | seq500 | 10 μs | endpoint | 40.82% | 48.94% | 44.88% |
| matched | seq500 | 10 μs | whole_us_mean | 44.90% | 46.81% | 45.85% |
| matched | seq500 | 10 μs | all_frame_mean | 46.94% | 46.81% | 46.87% |
| matched | seq500 | 15 μs | endpoint | 51.02% | 46.81% | 48.91% |
| matched | seq500 | 15 μs | whole_us_mean | 46.94% | 48.94% | 47.94% |
| matched | seq500 | 15 μs | all_frame_mean | 44.90% | 48.94% | 46.92% |
| matched | direct_first3 (seq500) | 10 μs | endpoint | 55.10% | 51.06% | 53.08% |
| matched | direct_subset3 (seq500) | 10 μs | endpoint | 58.58% | 59.50% | 59.04% |

![Step-size curves](step_size_curves.png)

[All time points and bootstrap intervals](metrics.csv) · [Coverage](coverage.csv) · [Paired differences](paired_bootstrap.csv) · [Per-pair scores](per_pair.csv.gz)
