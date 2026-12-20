# Issue 40 progress

Updated 2026-12-20 12:59:02 PM EST. Start 2026-12-20 11:03:21 AM EST. Hard deadline 2026-12-20 09:03:21 PM EST.
Frozen study: 96 pairs, 49 rescue (including pilot), 47 retention; 5 excluded for zero-contact incorrect poses.
**Status:** failed; stage seq.
direct: 11,520/11,520 propagation steps, 96/96 complete pair tasks, 0 failed jobs; measured 6,864 steps/hour; remaining estimate 0.00 h.
seq: 0/34,560 propagation steps, 0/288 complete pair tasks, 3 failed jobs.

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

Latest account CPU 0.0 cores, RAM 104.6 GB; peak sampled RAM 111.6 GB.

Initial native #32 path replaced by the validated #33 large-token optimization. First handoff ran from 2026-12-20 11:09:17 AM EST to 2026-12-20 11:15:33 AM EST. Complete small-input results retained; large-input partial results separately archived and recomputed.

GPU work ended 2026-12-20 12:58:09 PM EST; 5.35 aggregate GPU-hours.
Failure: AssertionError().
Folding verified restored: True; {'3': {'fold_count_delta': 2, 'new_exporter_pids': [3993509, 3999023]}, '4': {'fold_count_delta': 2, 'new_exporter_pids': [3993404, 3998926]}, '7': {'fold_count_delta': 2, 'new_exporter_pids': [3993586]}}.
Elapsed from setup to restoration: 1.92 hours.

[Final results](RESULTS.md)
