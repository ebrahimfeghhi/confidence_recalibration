# Issue 40 progress

Updated 2026-12-20 01:26:05 PM EST. Start 2026-12-20 11:03:21 AM EST. Hard deadline 2026-12-20 09:03:21 PM EST.
Frozen study: 96 pairs, 49 rescue (including pilot), 47 retention; 5 excluded for zero-contact incorrect poses.
**Status:** running; stage seq.
direct: 11,520/11,520 propagation steps, 96/96 complete pair tasks, 0 failed jobs; measured 6,864 steps/hour; remaining estimate 0.00 h.
seq: 1,960/72,960 propagation steps, 15/1248 complete pair tasks, 0 failed jobs; measured 5,412 steps/hour; remaining estimate 13.12 h.

**Exploratory priority override: 5 μs, ten independent 20-step trajectories per pose, 250 ns per step.** 20/38,400 propagation steps, 0/960 complete pair tasks. Earlier shorter tasks run only after the priority tasks are assigned; original deadline is unchanged.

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

Latest account CPU 3.3 cores, RAM 103.9 GB; peak sampled RAM 111.6 GB.

Initial native #32 path replaced by the validated #33 large-token optimization. First handoff ran from 2026-12-20 11:09:17 AM EST to 2026-12-20 11:15:33 AM EST. Complete small-input results retained; large-input partial results separately archived and recomputed.

Sequential startup originally rejected native cached trajectories longer than one step. All direct results preserved; resumed with isolated cache guard patch and cold-versus-cached trajectory validation.

Sequential cache validated at 20 steps and 3.5 ns per step: [{'pose': 'acceptable', 'seed': 150987320075665, 'frames': 20, 'cache': 'miss', 'max_coordinate_error_angstrom': 0.0, 'max_atom_error_angstrom': 0.0, 'rmsd_angstrom': 0.0}, {'pose': 'incorrect', 'seed': 277162666817366, 'frames': 20, 'cache': 'hit', 'max_coordinate_error_angstrom': 0.0, 'max_atom_error_angstrom': 0.0, 'rmsd_angstrom': 0.0}].
