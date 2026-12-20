# Issue #38 uniform-family sparse pose-distance confidence correction

Authorized 50-epoch run across the three project GPUs (3, 4, 7) with full
epoch-zero and end-of-epoch Train and Val evaluations. Uses only the original
15 seeds × 30 poses per scored reference interface. No Test, newer seeds,
BioEmu2, early stopping, or hyperparameter sweep.

## Data and preparation

The original #36 Train sparse geometry cache (2,135 model inputs, 6,784
scored reference interfaces, 222 merged families) is reused unchanged.
`prepare.py` independently checks the frozen original Val score snapshot and
matrix provenance, then builds the matching sparse geometry cache for 364
Val inputs. One Val input has no native-interface contact and consequently
no scored reference interface. All 1,029 scored reference interfaces of the
remaining 363 inputs are included at evaluation. The two splits are disjoint
by input and merged group, and neither contains official Test inputs.
All score and pose mapping data are checked against the original snapshot.

Every epoch draws 6,784 real interfaces. Each rank has a separate seeded
random stream for the epoch, samples a merged family uniformly from 222,
then a scored reference interface uniformly within the selected family.
Both draws are with replacement. Each interface draw includes all 450
poses. Schedule and per-family counts, unique coverage and SHA-256 hashes
are frozen before launch. Each epoch has 2,261 three-draw optimizer steps
and one single-draw final step; two DDP ranks backpropagate a zero-weight
padding loss. The real rank scales its loss by three to account for DDP
averaging. Padding does not contribute to the recorded training loss,
interface draw count or evaluation.

## Model and optimization

Fresh initialization with the #36 architecture, 13,858 trainable parameters.
Frozen native 256-dimensional continuous and 39-bin representative-distance
projections, learned raw-iPTM embedding, 256 → 16 → 256 gated residual
transition, interface mean pooling and log1p(number of interacting pairs),
zero-initialized 257 → 1 residual correction. The selected residue pairs
are unique cross-chain pairs at strict heavy-atom distance below 10 Å.
Empty masks always return shipped iPTM. Optimizer AdamW, LR 0.001,
weight decay 0.01, betas (0.9, 0.999), global gradient norm clipping 1.
FP32 pretrained buffers and trainable parameter masters, BF16 autocast for
linear operations, FP32 pooling and centered MSE. No additional loss.
The loss centers the corrected score and native DockQ separately across the
450 poses of each reference interface. No cross-input centering or additional
inverse-size weighting in training.

The data loader holds compact metadata and bounded per-rank CPU caches of
uncompressed sparse coordinates (4 GB Train and 1 GB Val), without caching
learned 256-dimensional activations. Evaluate deterministically with each
interface assigned to exactly one rank. Use raw full-precision stored shipped
iPTM for epoch-zero metrics after checking exact equality at model precision.
Rank by corrected score, then shipped iPTM, then seed/sample. Undefined
within-interface Spearman from a constant score/target stays NaN and its
count is reported. Compute centered MSE, top-1 DockQ, success at ≥0.23,
≥0.49, ≥0.80 and Spearman. Average interfaces within reference and references
within input, then either weight inputs equally or average inputs within
merged group and weight groups equally. The complete Train evaluation loss
is separate from the online sampled training loss.

## Code and artifacts

- `prepare.py`: frozen data/split verification, Val sparse geometry extraction,
  grouped Train/Val indexes, immutable 50-epoch sampling schedule.
- `train38.py`: CPU preflight, model, exact global DDP draw normalization,
  complete evaluation, atomic resumable epoch checkpoints, CSVs and learning
  curves. No Val gradients.
- `supervisor38.py`: reuse the safe #32/#33 drain and restoration, verify
  ownership and aggregate resource limits, protect with independent watchdog
  and ExecStopPost.
- `split_audit.json`, `val_summary.json`, `ready.json`, `cpu_preflight.json`,
  `train_index.csv`, `val_index.csv`, `schedule.npy`, `schedule_audit.json`:
  reproducible cohort, schedule and verification metadata.
- `metrics.csv`, `epoch_times.csv`, `train_learning_curves.png`,
  `val_learning_curves.png`, `online_loss.png`: cumulative metrics and plots.

Server run directory:
`/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue38-uniform-family/`.
Checkpoints are saved in `checkpoints/epoch000.pt` through `epoch050.pt`;
per-interface evaluation results in `eval/`; each epoch's durable JSON in
`epochs/`. The sparse geometry arrays and checkpoints remain on Alderaan.
The initial handoff begins only after Val data and CPU checks pass.
No further training follows epoch 50. Folding is automatically restored on
completion, interruption, or failure.
