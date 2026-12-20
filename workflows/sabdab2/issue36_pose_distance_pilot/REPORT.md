# Issue #36: completed 100 global optimizer steps on GPUs 3, 4 and 7

**Folding was restored and new exports verified on all three GPUs before the report was generated.** No additional training occurred.

## Timing and data coverage

| Measurement | Result |
|---|---:|
| Optimizer updates | 100 |
| Trainable parameters | 13,858 |
| Global batch | 3 × 450 = 1,350 pose-interface examples |
| Sample | 299 inputs, 300 interfaces, 79 merged families |
| Total distinct physical poses / pose-interface examples | 134,550 / 135,000 |
| Total selected residue pairs | 33,191,329 |
| Empty masks (zero correction) | 2,362 |
| CPU staging and manifest selection | 62.32 s |
| Separate CPU model preflight | 1.88 s |
| First 10 updates, mean inclusive step wall | 20.80 ms |
| Next 90 updates, mean inclusive step wall | 9.86 ms |
| Next 90 updates, median load/compute/sync wall | 8.83 ms |
| 100-step training loop wall (all ranks) | 1.095 s |
| Mean throughput (100 steps) | 123,269 examples/s; 122,858 unique poses/s |
| Steady-state throughput | 136,937 examples/s |
| Distributed rank job wall (init, pre/post eval, training) | 4.08 s |
| torchrun process wall (including launch/exit) | 8.47 s |
| Estimated cached-data full Train epoch, 2,262 updates | 22.30 s |

The full epoch definition is all 6,784 scored interfaces, each with 450 poses (3,052,800 pose-interface examples; 960,750 distinct physical poses). At three interfaces per synchronized update, ceil(6,784/3) = 2,262 updates; multiply by the measured steady loop time including staged-data load, gradient checks and synchronization. Full-epoch padding/last update is a negligible difference in this extrapolation. The full bank contains 741,469,530 selected pairs, mean 109,297 per interface; the pilot averaged 110,638. The largest group (516,191 pairs) was included. The small staged bank has favorable recent file-cache locality. This is a cached-coordinate-geometry training estimate, not a measurement of a full epoch or CIF streaming; full preprocessing has not been run. Independent per-interface staging scaled by 6,784/300 would take about 23.5 minutes one time at the measured CPU rate, and reuse of parsed poses across reference interfaces could lower this cost. Only the 300 pilot geometry groups were staged.

## GPU memory

| GPU | PyTorch peak allocated (MiB) | Peak reserved (MiB) | Sampled device used incl. holder (MiB) | GPU idle/borrowed (s) |
|---|---:|---:|---:|---:|
| 3 | 1373 | 5144 | 7463 | 26.9 |
| 4 | 2620 | 7632 | 9943 | 18.9 |
| 7 | 1458 | 5928 | 8245 | 10.2 |

Total pause-request to last resumed parent wall time: 34.8s; sum of card idle/borrowed intervals 56.0 GPU-seconds. No folding worker was killed; all 30 coordinates and 30 score files were verified at each draining boundary. All original parents were resumed and each card logged two additional folds (one drained export, then at least one new export). The original 20-seed guard remained active with an identical SHA-256.

## Loss and gradient checks

- Exact step-zero equality to shipped iPTM on all ranks; frozen checkpoint-derived buffers bitwise unchanged. CPU native one-hot projection difference 0. Every staged per-pose pair count matches the #34 cache; native representative fallback count 0.
- Same fixed three-interface Train batch loss: 0.01712490 before and 0.01733397 after (+1.22%). No extra optimizer updates. This short pilot validates execution, and does not demonstrate an optimization gain.
- First-ten training-batch average 0.036117; last-ten 0.013084. Different interfaces are used and these are not a matched evaluation.
- All losses and gradients finite. At step 1, readout weight grad norm 0.108755; gate/value/out weight grad norms all 0, expected from zero readout. After the first optimizer update (step 2), gate 0.000433462, value 0.000186293, out 4.83595e-05, readout 0.921838. All gate, value, out and other trainable weights changed by the end.
- Max pre-clipping global gradient norm 130.911. Gradient clipping at 1.0 was active; this is a correctness/timing result, not evidence that the chosen LR is optimal.

## Resources and restoration

- Peak sampled account CPU/RAM during staging 64.8 cores / 91.4 GB, during training 4.9 cores / 92.9 GB. Minimum sampled free host CPU cores 200.3.
- Folding service main PID stayed 3686055; project workers remained 340544, 340557, 340576. The 20-seed stop guard hash remained `b9b1b21b6c17aa0ed98e112c818c9b146c8afaee7bdc17df98fe94b6d73b90d9`. New exporter PIDs are in handoff.json.
- GPU job ended successfully after exactly 100 synchronized steps. Folding restored and verified before this report. No follow-on training launched.
