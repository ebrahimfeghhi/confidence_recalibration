# Issue 40 — adaptive BioEmu2 propagation study

The frozen issue 25 cohort contains 50 rescue and 50 retention pairs; five pairs were excluded by the original zero-contact rule. The original pilot is included as an additional rescue pair, yielding 49 rescue and 47 retention pairs. Each pose's own fixed starting 8 Å interface Cα mask is retained.

- `prepare40.py` reconciles source archive hashes, exact poses, chain roles, masks, native atom correspondence and MSA inputs. It verifies lag units at 3.5 ns and 5,000 ns.
- `run40.py` safely borrows GPUs 3, 4 and 7, keeps native workers resident, runs the six direct horizons, and selects the two strongest non-70 ns horizons by the frozen rule. Then it runs sequential trajectories at the three selected horizons and returns GPUs to folding.
- `metrics40.py` scores each frame relative to its own initial state.
- `geometry40.py` independently reproduces the historical #25 comparison and validates new frames on CPU using BioEmu2 physicality.
- `report40.py` summarizes same-index replica subsets, sequential trajectory summaries and paired round-level bootstrap intervals.
- `publish40.py` publishes hourly progress and final results. The independent watchdog enforces restoration within the ten-hour deadline.

The original native #32/#33 binary and weights are reused. Every propagation uses 200 plain EDM denoising steps, four trunk passes, FP8 disabled, an independent base seed per pose/lag/mode/replica, and native sequential propagation for twenty steps. All raw coordinates remain on Alderaan. The source manifest and reproducibility hashes are included here. No Test inputs are used.

## Direct propagation results (all six lags)

[Figure](direct_report/direct_lag_results.png) · [Metrics and confidence intervals](direct_report/direct_lag_results.csv) · [Per-complex outcomes](direct_report/direct_lag_per_complex.csv) · [Per-replica results](direct_report/direct_lag_per_replica.csv.gz).
