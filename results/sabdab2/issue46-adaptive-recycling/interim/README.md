# Interim read: adaptive recycling vs fixed 10 (issue #46)

As of **2026-12-22 8:11 PM EST**. Round 1 at **1349/1520** agreement-scored seeds; 1347 seeds generated.

**This is an unofficial interim reproduction, not the round-1 report.** It is computed from the
score receipts already on disk by `interim_partial46.py`. The official three-panel figure and
CSV are published by `issue46-round1-report.service` to the `round1/` directory. Numbers here
use a simple convention that may differ from the official panel 1: one winner per input by max
`global_iptm` over the 25 poses (5 seeds x 5 sample IDs), scoring each pose as the mean DockQ
over its interfaces, and keeping only inputs with all 5 seeds present.

## Top-1 selected DockQ

| split | inputs | fixed-10 | adaptive | paired diff |
|---|---:|---:|---:|---:|
| pooled | 268 | 0.5020 | 0.4824 | -0.0197 |
| train | 192 | 0.4825 | 0.4722 | -0.0104 |
| val | 76 | 0.5513 | 0.5081 | -0.0432 |

Paired bootstrap over inputs (10,000 resamples, seed 0): mean **-0.0227**, 95% CI **[-0.0402, -0.0068]**, which excludes zero.
Adaptive better on 103 inputs, worse on 141, tied on 24; median paired difference -0.0005.

Success-rate deltas (adaptive minus fixed-10): **0.000** at DockQ >= 0.23, **-0.0226** at >= 0.49,
**-0.0564** at >= 0.80.

## Recycling depth

Over 1347 seeds with a recorded stop depth: mean **6.90** passes, median
**6**, against the fixed-10 line -- about **31% fewer trunk passes**.

| depth | seeds | share |
|---:|---:|---:|
| 2 | 143 | 10.6% |
| 4 | 153 | 11.4% |
| 6 | 472 | 35.0% |
| 8 | 295 | 21.9% |
| 10 | 166 | 12.3% |
| 12 | 74 | 5.5% |
| 14 | 30 | 2.2% |
| 16 | 9 | 0.7% |
| 18 | 3 | 0.2% |
| 20 | 2 | 0.1% |

Stop reasons: **patience** 950, **agreement** 399, **cap** 2.

Measured cost inputs: 1.55 s per trunk pass (median 1.05), 0.36 s per 200-step pose,
0.9 s probe overhead per seed.

## Files

- `interim_summary.csv` -- the table above
- `interim_per_input.csv` -- per-input fixed-10 vs adaptive top-1 DockQ and difference
- `interim_stop_depth.csv` -- stop-depth histogram
- `interim_run_state.json` -- progress snapshot this read was taken at
- `interim_partial46.py` -- the script, reproducible from the score receipts
