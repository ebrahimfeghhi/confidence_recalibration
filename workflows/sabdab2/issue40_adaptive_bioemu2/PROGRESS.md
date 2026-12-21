# Issue 40 progress

Updated 2026-12-20 07:18:37 PM EST. Start 2026-12-20 11:03:21 AM EST. Original experimental cap withdrawn; operational recovery watchdog 2026-12-21 03:50:40 PM EST.
Frozen study: 96 pairs, 49 rescue (including pilot), 47 retention; 5 excluded for zero-contact incorrect poses.
**Status:** completed_or_time_budget; stage seq.
direct: 11,520/11,520 propagation steps, 96/96 complete pair tasks, 0 failed jobs; measured 6,864 steps/hour; remaining compute estimate 0.00 h.
Older sequential work: 3,160 saved propagation steps, 45 complete pair tasks; deferred by user..

**Current priority:** 30 direct endpoints per pose at 5, 7.5 and 10 μs. 15,360/15,360 additional predictions, 96/96 complete pair tasks, 0 failed jobs. The existing 1,920 direct 5 μs predictions are reused. The prior sequential queue and all completed results are preserved.
Direct extension rate 6,971 predictions/hour; ETA 2026-12-20 07:18:37 PM EST if this rate holds.
The new 15 μs step-size experiments follow the completed direct extension.
- 5 μs: 5,760/5,760 direct predictions.
- 7.5 μs: 5,760/5,760 direct predictions.
- 10 μs: 5,760/5,760 direct predictions.

**[Long-lag direct results](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue40-adaptive-bioemu2/workflows/sabdab2/issue40_adaptive_bioemu2/direct30_report):** 96/96 matched pairs.
| Duration | Rescue | Retention | Balanced accuracy |
|---:|---:|---:|---:|
| 5 μs | 53.06% | 59.57% | 56.32% |
| 7.5 μs | 55.10% | 55.32% | 55.21% |
| 10 μs | 59.18% | 59.57% | 59.38% |

**Current sequential priority: three trajectories per pose through 15 μs, 1 μs steps first, then 0.5 μs steps.** The original ten-hour experimental cap is withdrawn. Folding resumes after both new arms; earlier sequential tasks are preserved for later.
- 1 μs steps: 8,640/8,640 propagation steps, 96/96 pair tasks, 0 failed trajectories.
- 0.5 μs steps: 17,280/17,280 propagation steps, 96/96 pair tasks, 0 failed trajectories.
Measured sequential rate 7,552 steps/hour; estimated completion 2026-12-20 07:18:37 PM EST.

**[15 μs step-size coarse_complete](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue40-adaptive-bioemu2/workflows/sabdab2/issue40_adaptive_bioemu2/step_size_report/coarse_complete)**: {'seq1000': 96, 'seq500': 0}, 0/96 matched pairs.
| Method | Time | Score | Balanced accuracy |
|---|---:|---|---:|
| seq1000 | 10 μs | endpoint | 48.96% |
| seq1000 | 10 μs | whole_us_mean | 53.17% |
| seq1000 | 15 μs | endpoint | 48.96% |
| seq1000 | 15 μs | whole_us_mean | 52.11% |

**[15 μs step-size final](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue40-adaptive-bioemu2/workflows/sabdab2/issue40_adaptive_bioemu2/step_size_report/final)**: {'seq1000': 96, 'seq500': 96}, 96/96 matched pairs.
| Method | Time | Score | Balanced accuracy |
|---|---:|---|---:|
| seq1000 | 10 μs | endpoint | 48.96% |
| seq1000 | 10 μs | whole_us_mean | 53.17% |
| seq1000 | 15 μs | endpoint | 48.96% |
| seq1000 | 15 μs | whole_us_mean | 52.11% |
| seq500 | 10 μs | endpoint | 44.88% |
| seq500 | 10 μs | whole_us_mean | 45.85% |
| seq500 | 10 μs | all_frame_mean | 46.87% |
| seq500 | 15 μs | endpoint | 48.91% |
| seq500 | 15 μs | whole_us_mean | 47.94% |
| seq500 | 15 μs | all_frame_mean | 46.92% |

**[15 μs step-size progress](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue40-adaptive-bioemu2/workflows/sabdab2/issue40_adaptive_bioemu2/step_size_report/progress)**: {'seq1000': 96, 'seq500': 72}, 72/96 matched pairs.
| Method | Time | Score | Balanced accuracy |
|---|---:|---|---:|
| seq1000 | 10 μs | endpoint | 51.39% |
| seq1000 | 10 μs | whole_us_mean | 54.17% |
| seq1000 | 15 μs | endpoint | 51.39% |
| seq1000 | 15 μs | whole_us_mean | 52.78% |
| seq500 | 10 μs | endpoint | 43.06% |
| seq500 | 10 μs | whole_us_mean | 45.83% |
| seq500 | 10 μs | all_frame_mean | 47.22% |
| seq500 | 15 μs | endpoint | 50.00% |
| seq500 | 15 μs | whole_us_mean | 47.22% |
| seq500 | 15 μs | all_frame_mean | 47.22% |

**Exploratory priority override: 5 μs, ten independent 20-step trajectories per pose, 250 ns per step.** 1,120/38,400 propagation steps, 28/960 complete pair tasks. Sequential work is deferred behind the new 15 μs experiments and folding restoration.

Direct iRMSD averaged over ten replicas before comparing poses:
| Duration (ns) | Rescue | Retention | Balanced accuracy |
|---:|---:|---:|---:|
| 10 | 26/49 | 24/47 | 52.06% |
| 70 | 26/49 | 27/47 | 55.25% |
| 250 | 24/49 | 27/47 | 53.21% |
| 500 | 25/49 | 25/47 | 52.11% |
| 1000 | 27/49 | 24/47 | 53.08% |
| 5000 | 29/49 | 31/47 | 62.57% |

**[5 μs final_coverage](priority_report/final_coverage/README.md)**: 0/96 matched pairs.
| Method | Rescue | Retention | Balanced accuracy |
|---|---:|---:|---:|
| Direct endpoint | 0/0 | 0/0 | NA |
| Sequential final frame | 0/0 | 0/0 | NA |
| Sequential mean frames | 0/0 | 0/0 | NA |

**Adaptive durations: [70, 10, 250] ns.** Selected on {'rescue': 49, 'retention': 47} common complete pairs, mean balanced accuracy across ten independent replica indices.
| Lag (ns) | Rescue | Retention | Balanced accuracy |
|---:|---:|---:|---:|
| 10 | 0.5367 | 0.5532 | 0.5450 |
| 70 | 0.5082 | 0.5426 | 0.5254 |
| 250 | 0.5143 | 0.5574 | 0.5359 |
| 500 | 0.4816 | 0.5553 | 0.5185 |
| 1000 | 0.5102 | 0.5468 | 0.5285 |
| 5000 | 0.5184 | 0.5447 | 0.5315 |

Independent historical trajectory recomputation: {'rescue': {'success': 28, 'n': 49}, 'retention': {'success': 30, 'n': 47}}.

Latest account CPU 1.5 cores, RAM 111.7 GB; peak sampled RAM 117.1 GB.

Initial native #32 path replaced by the validated #33 large-token optimization. First handoff ran from 2026-12-20 11:09:17 AM EST to 2026-12-20 11:15:33 AM EST. Complete small-input results retained; large-input partial results separately archived and recomputed.

The prior sequential run drained all 45 claimed tasks at a safe boundary. All native workers exited, folding restored and verified, then the three cards were borrowed again for the direct extension.

Sequential startup originally rejected native cached trajectories longer than one step. All direct results preserved; resumed with isolated cache guard patch and cold-versus-cached trajectory validation.

Sequential cache validated at 20 steps and 3.5 ns per step: [{'pose': 'acceptable', 'seed': 150987320075665, 'frames': 20, 'cache': 'miss', 'max_coordinate_error_angstrom': 0.0, 'max_atom_error_angstrom': 0.0, 'rmsd_angstrom': 0.0}, {'pose': 'incorrect', 'seed': 277162666817366, 'frames': 20, 'cache': 'hit', 'max_coordinate_error_angstrom': 0.0, 'max_atom_error_angstrom': 0.0, 'rmsd_angstrom': 0.0}].

GPU work ended 2026-12-20 07:17:26 PM EST; 24.02 aggregate GPU-hours.
Folding verified restored: True; {'3': {'fold_count_delta': 2, 'new_exporter_pids': [3683276]}, '4': {'fold_count_delta': 2, 'new_exporter_pids': [3683303, 3688677]}, '7': {'fold_count_delta': 2, 'new_exporter_pids': [3683345]}}.
Elapsed from setup to restoration: 8.24 hours.

[Final results](RESULTS.md)
