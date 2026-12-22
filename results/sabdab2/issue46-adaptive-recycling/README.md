# Adaptive recycling (issue #46)

The frozen cohort contains 2,498 distinct, scorable model inputs (2,135 Train and 363 Val). The fixed-depth comparator is the first five samples from each of the original five seeds (500000–500004), 25 candidates per input. The original global iPTM was saved to two decimal places; the adaptive output includes four-decimal and raw scores. The first comparison uses these original precisions, as explicitly approved. A confidence-only replay can improve baseline precision later.

## Files

- `patch46.py`, `adaptive46.cuh`: isolated source patch for the original ColabFold-CUDA Protenix-v2 pose-only backend. The upstream revision is `d136a12e8f5b71f02815318601f29fe069fb5177`. The existing pose-only modification is the one used for train_pose15 generation. Diagnostics use the original `distogramChangeK` kernel.
- `run46.py`: frozen cohort validation, CPU stopping policy, process-isolated feature preparation, three persistent CUDA workers, fixed-depth matched pilot, resumable seed receipts.
- `score46.py`: native scoring of the five final poses per seed via the existing OST mapping and symmetric-copy policy.
- `report46.py`: global iPTM selection across 25 candidates, comparison after completed cluster rounds, paired cluster bootstraps, stop-depth and timing figures.
- `handoff46.py`: project GPU reservation, interruption and restoration of the preceding project work.
- `preflight.json`: implementation checksums and CPU preflight receipt.

## Stopping

At even passes 2–18, generate five 20-step probes with seeds in a separate high-bit RNG domain, shared across checks within each original seed. Score ten unordered pairs in both directions, averaging native-free antibody–antigen DockQ with joint matching of identical copies. Stop above 0.80, after two misses relative to the qualifying best (minimum cumulative gain 0.05), or at pass 20. Use the final trunk reached for five 200-step final samples.

The entropy and native CUDA distogram-change history are diagnostic only. Entropy is over unmasked antibody–antigen pairs. The original CUDA distance-change kernel measures the RMS change of the expected distances over all residue pairs. Neither diagnostic participates in stopping.

## Reproduction on Alderaan

Set `D=$HOME/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue46-adaptive`. Supporting inputs and the previous verified #44 and #46 reference-free scorer are in sibling directories. The original #45 master and frozen schedule are documented in the adjacent published baseline directory.

Use `python run46.py --preflight` and `python run46.py --feature-preflight` before GPU handoff. The CUDA binary is built from the isolated copy using `PATH=/usr/local/cuda/bin:$PATH bash build.sh af3 --archs=120` after applying the patch. Launch is managed by `issue46-adaptive.service`. The run checks the original pair and single state and first five final samples at 10 passes before proceeding to adaptive production. Production receipts are under `final/`, native scores under `scores/`, and plots and tables under `report/`.

The server's old confidence scoring and folding queues retain completed outputs and their reservations. The handoff restores the earlier workload after adaptive generation. Each seed is published atomically; each native score is independently resumable. Official Test is absent.
