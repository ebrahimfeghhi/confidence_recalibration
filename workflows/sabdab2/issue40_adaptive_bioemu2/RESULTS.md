# Issue 40 adaptive BioEmu2 study

Completed 55,960 propagation frames; geometry flags {True: 55801, False: 159}.
Historical #25 reproduced 28/49 rescue and 30/47 retention. Original direct selected durations: [70, 10, 250].
The 5 μs priority override and ten-replica analysis are separately documented in priority_report/.
All direct durations used for selection share the complete iRMSD evaluable cohort. Selection and comparison use the same cohort, so these exploratory estimates can be optimistically biased. Pilot is separately identified; matched-only rows exclude it.
Subsets and repeated frames are not independent complexes. Confidence intervals resample original matched rounds, keeping additional pilot fixed when included. Geometry-flagged finite values remain in the primary results. Undefined metrics are excluded explicitly. Ties are counted separately and do not count as successes.

| Lag (ns) | Rescue | Retention | Balanced accuracy | N rescue | N retention |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.537 | 0.553 | 0.545 | 49 | 47 |
| 70 | 0.508 | 0.543 | 0.525 | 49 | 47 |
| 250 | 0.514 | 0.557 | 0.536 | 49 | 47 |
| 500 | 0.482 | 0.555 | 0.518 | 49 | 47 |
| 1000 | 0.510 | 0.547 | 0.529 | 49 | 47 |
| 5000 | 0.518 | 0.545 | 0.532 | 49 | 47 |

[All metrics](metrics.csv) · [Paired bootstrap](paired_bootstrap.csv) · [Per-complex outcomes](per_complex_outcomes.csv.gz) · [Per-frame scores](frame_metrics.csv.gz) · [Figure](lag_replica_summary.png)
