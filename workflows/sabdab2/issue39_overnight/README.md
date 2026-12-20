# Overnight geometry residual sweep (issue 39)

The sweep uses the frozen issue 38 Train and Val data, with all 222 Train families fitting and Val reserved for evaluation and selection. Test is excluded. Each draw contains all 450 poses of an interface. See `manifest.json` for the fixed configurations, `split.json` for verified populations and hashes, and the two NumPy schedules for reproducible sampling.

- `prepare39.py` freezes the split, schedule and thirty-interface fit diagnostic.
- `sweep39.py` implements the four pooling mechanisms, fit checks, eight-epoch screens and extensions. Raw DockQ uses centered MSE. DockQ percentiles use ordinary MSE following the revised instruction. Each fit check is discarded before its fresh main run.
- `triangle_probe.py` quantifies actual shared-residue connectivity. The optional triangle runs were skipped because reconstructing explicit connectivity exceeds available quota.
- `supervisor39.py` borrows the project GPUs at completed folding-export boundaries, monitors resource limits, restores folding when finished and verifies subsequent exports.
- `publish39.py` publishes the leaderboard and compact metrics periodically. The final report includes paired bootstrap comparisons with shipped iPTM.
- `PROGRESS.md` is the live report. `leaderboard.csv`, `epoch_metrics.csv`, `fit_checks.csv` and the paired/factor tables provide all reported metrics.

The runtime uses the original issue 38 sparse geometry caches and helper modules on Alderaan. Run weights and raw pose data remain on the server. The source Protenix checkpoint is never changed. The fixed screen includes 96 runs; the remaining four are explicitly marked skipped. The setup-to-restoration deadline is fixed in `deadline.json`.
