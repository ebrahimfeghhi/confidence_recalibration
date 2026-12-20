# Issue 40 progress

Updated 2026-12-20 01:40:55 PM EST. Start 2026-12-20 11:03:21 AM EST. Hard deadline 2026-12-20 09:03:21 PM EST.
Frozen study: 96 pairs, 49 rescue (including pilot), 47 retention; 5 excluded for zero-contact incorrect poses.
**Status:** running; stage direct30.
direct: 11,520/11,520 propagation steps, 96/96 complete pair tasks, 0 failed jobs; measured 6,864 steps/hour; remaining compute estimate 0.00 h.
seq: 3,160/72,960 propagation steps, 45/1248 complete pair tasks, 0 failed jobs; measured 5,603 steps/hour; remaining compute estimate 12.46 h.

**Current priority:** 30 direct endpoints per pose at 5, 7.5 and 10 μs. 176/15,360 additional predictions, 0/96 complete pair tasks, 0 failed jobs. The existing 1,920 direct 5 μs predictions are reused. The prior sequential queue and all completed results are preserved.
Estimated direct GPU time ~2–2.5 hours using the earlier direct throughput. Live ETA will update after enough new work is measured.
Sequential dispatch resumes after all direct predictions are verified, for the remaining original time budget.
- 5 μs: 2,018/5,760 direct predictions.
- 7.5 μs: 78/5,760 direct predictions.
- 10 μs: 0/5,760 direct predictions.

**Exploratory priority override: 5 μs, ten independent 20-step trajectories per pose, 250 ns per step.** 1,120/38,400 propagation steps, 28/960 complete pair tasks. Sequential work resumes after the direct extension. Earlier shorter tasks run after the 5 μs priority tasks are assigned; original deadline is unchanged.

Direct iRMSD averaged over ten replicas before comparing poses:
| Duration (ns) | Rescue | Retention | Balanced accuracy |
|---:|---:|---:|---:|
| 10 | 26/49 | 24/47 | 52.06% |
| 70 | 26/49 | 27/47 | 55.25% |
| 250 | 24/49 | 27/47 | 53.21% |
| 500 | 25/49 | 25/47 | 52.11% |
| 1000 | 27/49 | 24/47 | 53.08% |
| 5000 | 29/49 | 31/47 | 62.57% |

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

Latest account CPU 3.3 cores, RAM 104.6 GB; peak sampled RAM 114.7 GB.

Initial native #32 path replaced by the validated #33 large-token optimization. First handoff ran from 2026-12-20 11:09:17 AM EST to 2026-12-20 11:15:33 AM EST. Complete small-input results retained; large-input partial results separately archived and recomputed.

The prior sequential run drained all 45 claimed tasks at a safe boundary. All native workers exited, folding restored and verified, then the three cards were borrowed again for the direct extension.

Sequential startup originally rejected native cached trajectories longer than one step. All direct results preserved; resumed with isolated cache guard patch and cold-versus-cached trajectory validation.

Sequential cache validated at 20 steps and 3.5 ns per step: [{'pose': 'acceptable', 'seed': 150987320075665, 'frames': 20, 'cache': 'miss', 'max_coordinate_error_angstrom': 0.0, 'max_atom_error_angstrom': 0.0, 'rmsd_angstrom': 0.0}, {'pose': 'incorrect', 'seed': 277162666817366, 'frames': 20, 'cache': 'hit', 'max_coordinate_error_angstrom': 0.0, 'max_atom_error_angstrom': 0.0, 'rmsd_angstrom': 0.0}].
