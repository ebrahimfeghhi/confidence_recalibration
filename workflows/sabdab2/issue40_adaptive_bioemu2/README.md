# Issue 40 — adaptive BioEmu2 propagation study

The frozen issue 25 cohort contains 50 rescue and 50 retention pairs; five pairs were excluded by the original zero-contact rule. The original pilot is included as an additional rescue pair, yielding 49 rescue and 47 retention pairs. Each pose's own fixed starting 8 Å interface Cα mask is retained.

- `prepare40.py` reconciles source archive hashes, exact poses, chain roles, masks, native atom correspondence and MSA inputs. It verifies lag units at 3.5 ns and 5,000 ns.
- `run40.py` safely borrows GPUs 3, 4 and 7, keeps native workers resident, runs the six direct horizons, and selects the two strongest non-70 ns horizons by the frozen rule. Then it runs sequential trajectories at the three selected horizons and returns GPUs to folding.
- `metrics40.py` scores each frame relative to its own initial state.
- `geometry40.py` independently reproduces the historical #25 comparison and validates new frames on CPU using BioEmu2 physicality.
- `report40.py` summarizes same-index replica subsets, sequential trajectory summaries and paired round-level bootstrap intervals.
- `priority40.py` changes the live sequential task queue at a completed pair boundary and restores the original remaining work after the priority tasks are assigned. `priority_override.json` records the decision, all six ten-replica direct scores, RNG collision check and deadline.
- `priority_report40.py` compares matched 5 μs direct endpoints, sequential final frames and sequential trajectory means after 3 and 10 replicas per pose. It reports incomplete coverage explicitly when the deadline intervenes.
- `publish40.py` publishes hourly progress, priority milestones and final results. The independent watchdog enforces restoration within the ten-hour deadline.

The original native #32/#33 binary and weights are reused. Every propagation uses 200 plain EDM denoising steps, four trunk passes, FP8 disabled, an independent base seed per pose/lag/mode/replica, and native sequential propagation for twenty steps. All raw coordinates remain on Alderaan. The source manifest and reproducibility hashes are included here. No Test inputs are used.

The updated exploratory priority is 5 μs (20 × 250 ns), ten independent trajectories per pose. The endpoint iRMSDs are averaged across ten direct replicas before ranking, and this condition had the highest observed balanced accuracy (62.57%). The initial direct ranking and already-completed sequential work are retained. The original hard deadline remains in force.

The subsequent priority update expands direct 5, 7.5 and 10 μs endpoint sampling to 30 independent replicas per pose (15,360 new predictions). Existing direct 5 μs replicas 0–9 are reused. `direct30_report40.py` reports matched replica subsets at 1, 3, 5, 10, 15, 20, 25 and 30, with matched-round bootstrap intervals. `direct30_override.json` records the live priority change, accepted lag metadata and seed audit. The drained sequential schedule resumes when the direct extension completes, within the existing deadline.

The next step-size experiment compares three independent 15 μs trajectories per pose at 1 μs and 0.5 μs per propagation, in that order. `step_size_override.json` records the frozen queue, units, seed audit, and the user-confirmed removal of the original time cap. `step_size_report40.py` calculates whole-microsecond endpoints, matched cumulative means, the finer arm’s all-frame mean, and paired uncertainty. The original sequential work is deferred; folding resumes after both new arms.
