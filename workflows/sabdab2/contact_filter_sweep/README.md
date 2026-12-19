# Train-only contact filter sweep

Reproduces [issue #27](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/27) using the exact immutable [issue #26](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/26) Train score snapshot and verified pose-agreement plans. The snapshot digest and per-input plan digests are checked before computing any scores. Only Train entries are processed.

- `count_contacts.py` streams archived mmCIF poses, uses the verified per-pose model chain mapping, and counts distinct opposing residue pairs with at least one heavy-atom Euclidean distance strictly below 8 Å. H/D/T atoms are excluded. Missing archive records, chains, invalid coordinates or incomplete grids fail explicitly. Counts are reused across identical mapped chain pairs within a pose. Each input has an atomic, compressed, resumable shard; raw predicted structures are left intact.
- `analyze.py` computes the six contact eligibility filters and the contact-count-only ranking, verifies every #26 per-interface baseline result, and reports paired gains, rescues, newly introduced failures, underfilled shortlists, contact distributions and 4,000 paired model-input bootstrap replicates.
- `verify.py` checks strict cutoff, duplicate atom-pair deduplication and deterministic ranking on synthetic data, all 200 BioEmu2 cohort pose-specific mask contact/no-contact statuses, and independent squared-distance enumeration for 15 real poses with raw archive and member checksums.
- `REPORT.md` and summary CSVs contain the completed results; per-interface and per-input metrics make the analysis reproducible. Raw pose count shards are retained in the server cache.

## Run

Use the existing Protenix Python with GPU devices hidden and one numerical thread per process. Define `FOLD_ROOT` as the SAbDab2 fold-preflight root; `AGREEMENT` is its existing `training_ready/pose-to-pose-dockq-15seeds` directory; `CACHE` is `training_ready/contact-filter-sweep27` beneath that root. `SNAPSHOT` is the original immutable Train-only `train15_scores.csv.gz` used in #26. `BIOEMU_MANIFEST` is the frozen #25 cohort manifest. `BASELINE` is `../train_shortlists`.

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python count_contacts.py "$FOLD_ROOT" "$AGREEMENT" "$CACHE" "$SNAPSHOT" --workers 32
python verify.py "$FOLD_ROOT" "$AGREEMENT" "$CACHE" "$BIOEMU_MANIFEST" "$CACHE"
python analyze.py "$AGREEMENT" "$CACHE" ../train_shortlists "$CACHE/results"
```

The production extraction uses a user systemd service with CPU quota 32 cores, 28 GiB soft / 40 GiB hard service RAM, account RAM hard guard 170 GB, host free RAM floor 200 GB and aggregate CPU guard 64 cores. File-specific cache advice releases completed archive reads. Reinvoking the first command verifies and reuses existing shards. No GPU, folding or model inference is needed.
