# 5 μs priority experiment — 10 trajectories per pose

0/96 matched pairs have all requested direct and sequential trajectory scores.
Sequential trajectories have 20 post-start frames spaced 250 ns apart. Average the iRMSD over frames for each replica, then average across replicas for each pose. Prefer the original acceptable pose if its averaged iRMSD is lower by more than 1e-6 Å. Matched final-frame and direct endpoint comparisons use the same replica indices and pairs.
The duration priority was selected after inspecting the direct results; these comparisons are exploratory. Finite scores remain in the primary analysis regardless of geometry flags.

| Method | Rescue | Retention | Balanced accuracy |
|---|---:|---:|---:|
| Direct endpoint | 0/0 | 0/0 | NA |
| Sequential final frame | 0/0 | 0/0 | NA |
| Sequential mean frames | 0/0 | 0/0 | NA |

[Per-pair scores](per_pair.csv) · [Coverage](coverage.csv) · [Paired bootstrap](paired_bootstrap.csv)
