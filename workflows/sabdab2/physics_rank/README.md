# Physical features for reranking frozen Protenix poses

This is the experiment in [issue #22](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/22).
It measures predicted antibody–antigen pairs and fits a correction capped at
±0.05 on each pair's shipped iPTM. The maximum over pairs scores each pose.
The input cohort, DockQ targets and comparison metrics come from
[the pinned issue #21 reader](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/b755adccca1748151a333bd1cddd3da0759c51cd/workflows/sabdab2/pose_rank).

The frozen cohort has 2,135 Train and 364 Val inputs. Each has seeds
500000–500004 and 30 poses per seed. All 374,850 candidates enter the cache.
One Val input lacks scorable DockQ and stays in the cache. Official Test and
additional seeds are outside this experiment.

## Files

| File | Purpose |
| --- | --- |
| `cache.py` | Freeze and verify the candidate grid, save label grids separately, write feature shards, run the pilot and audit the full cache. |
| `physics.py`, `sasa.py`, `sasa.cpp` | Compute pair and residue measurements from each original predicted assembly. |
| `config.json`, `schema.json` | Settings, dependency versions, column definitions and index conventions. |
| `probe.py`, `test_physics.py`, `test_fit.py`, `feature_audit.py` | Direct Rosetta checks, smoke tests and pilot feature distributions. |
| `correction.py`, `diagnostics.py` | Fit and evaluate the correction and summarize changes in picks. |
| `launch.sh`, `start_overnight.sh`, `resource_guard.py` | Persistent extraction and the independent aggregate resource guard. |
| `fit_handoff.py` | Verify a folding boundary, borrow at most one assigned card, fit and resume its folding worker. |
| `report_progress.py` | Build milestone and progress reports. Use `--post --interval-minutes 30` to keep issue #22 current during the run. |

## Reproduce on Alderaan

Use Python 3.10.19 for extraction with the packages pinned in `config.json`.
PyRosetta is from its published 2026.48 release. Use Python 3.12.3 and Torch
2.7.1+cu128 from the Protenix environment for fitting. The checked-in C++ build
uses a C++17 compiler. `zstd`, `quota`, `findmnt` and user systemd are needed.

```bash
cd "$HOME/physics-rank-issue22/workflows/sabdab2/physics_rank"
export SABDAB2_TRAIN_READY="$HOME/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready"
export PHYSICS_WORK="$SABDAB2_TRAIN_READY/physics-rank-v1"
export PHYSICS_PYTHON="$PHYSICS_WORK/.venv/bin/python"
export FIT_PYTHON="$HOME/Protenix/.venv/bin/python"
export PHYSICS_CPUS=106-121  # Recheck the allocation before using this affinity.
export PHYSICS_WORKERS=12  # Maximum, subject to measured peak worker RSS.
bash start_overnight.sh overnight
```

Use `pilot` for the synthetic checks and fixed 4- and 32-input runs. Use
`all` for cache and full audit or `audit` for a separately scheduled audit.
A restart with the same inputs and extractor verifies and reuses completed
shards. Each shard needs a completion receipt and a matching SHA-256.
Separate fit entry points are `fit_handoff.py --ready ... --work ...` for
managed GPU use and `correction.py --help` for a scheduled fit or a smoke probe.
The fit saves the scheduler, optimizer and RNG state at each epoch boundary.
Use the same batch size when resuming from its checkpoint. A
`$PHYSICS_WORK/pause-reranker` marker lets extraction and its integrity audit
finish and skips the GPU handoff.

The pilot starts with four one-thread workers. The extraction service has a
14-core CPU quota and a 15 GB hard RAM limit on the whole scope. The independent
guard measures aggregate account CPU and RAM including file cache every 10
seconds. It throttles the extraction scope at 60 cores, 190 GB account RAM or
120 GB available on the host. It stops that scope at 198 GB account RAM or
100 GB host available. Folding and its holder processes have independent
services. A GPU lease has a one-hour maximum and a separate recovery service.

## Feature conventions and artifacts

The extractor loads the intact prediction once per pose. It retains the
original heavy-atom keys and maps Rosetta residues back to them. Rosetta's
standard import assigns termini and disulfides. The default standard residue
types provide protonation and tautomer conventions. One seeded hydrogen
optimization follows import. Omitted residues and reconstructed or dropped
heavy atoms have separate fields. Unsupported chemistry invalidates the
physical correction for the pose. Empty pairs keep their original score.

The compiled SASA backend uses a deterministic 960-point Fibonacci
Shrake–Rupley calculation with a 1.4 Å probe and identical sampling for the
intact and partner-removed assemblies. FreeSASA was installed but did not
complete real-pose tests reliably in this environment. The C++ calculation
reuses point occlusion for the leave-one-chain-out results. Its orientation
dependence is finite-sampling error. REF2015 energies are unweighted,
once-per-edge chain-pair contributions. Direct two-chain Sc and independent
Rosetta pair scores are checked with `probe.py`. Exact atom-class decomposition
of `fa_rep` is unavailable in v1 and has a distinct missing mask. The atomic
overlap channels describe clash location separately.

- `manifests/<cohort_hash>/inventory.json` contains frozen input and seed metadata.
- `features/<extractor_hash>/<split>/<input_id>/<seed>.npz` and its receipt contain the numeric arrays and source identity.
- `labels/<cohort_hash>/` contains the targets and per-pose threshold grids.
- `audits/preflight/` has checks, resource telemetry, coverage, lease events and the overnight run log.
- `runs/fulltrain12/` receives checkpoints, epoch-zero and per-epoch Val outcomes and the selected checkpoint's random-500 Train outcomes.

Top-1 picks use earliest seed and sample ID on a score tie. Within-seed
metrics average five independent 30-pose decisions per input, and pooled
metrics use a single 150-pose decision. Each input gets one vote. Threshold
metrics average per-interface indicators within reference, then per input.
Threshold-specific oracle values maximize each aggregated threshold outcome.
Bootstrap intervals reuse issue #21's merged-group draws. The best Val epoch's
intervals are descriptive after selection.
