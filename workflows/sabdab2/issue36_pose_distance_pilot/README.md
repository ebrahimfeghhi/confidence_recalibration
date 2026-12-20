# Issue #36 100-step sparse pose-distance correction benchmark

This benchmark implements only the explicitly authorized timing and correctness
test. It uses the frozen original #34 Train poses, and only the three project
GPUs (3, 4, 7). No validation, test, later seeds, diffusion generation, trunk
features, or full training run.

## Data and model

The 300 complete interface groups are selected from 300 equal-sized strata of
the full Train distribution of the **sum of selected pair counts over all
450 poses**. Select one interface per stratum, prefer a distinct input, and
include the largest group. The reproducible manifest lists the exact source
plan hash, input and reference interface, 300 selections and 100 balanced
triples. The three members of each triple are adjacent in measured workload
order, and both the triple order and rank assignment are seeded permutations.
The sampled 300 groups contain 299 inputs and 79 merged families.

The CPU stage streams the checksum-verified original pose archives, uses the
exact verified model-pair mapping and extracts unique cross-chain residue
pairs at minimum heavy-atom distance strictly below 10 Å. Counts agree on
every selected pose with #34's full-heavy-atom geometry cache. The native
Protenix distogram representative atom rule is CB for standard non-glycine
protein residues and CA for glycine (first-atom native fallback if absent).
No fallback was needed. Store only the three FP32 representative-coordinate
differences for each selected pair plus per-pose counts and scores. No pair
activations are cached. Compute their Euclidean norms on GPU and use the
native checkpoint's strict open-bin boundaries and continuous-distance
projection. The CPU check compares the sparse lookup with the actual native
one-hot and two frozen linear projections at bin boundaries.

Model: 256-dimensional sum of the frozen checkpoint binned and continuous
distance projections, add a learned linear embedding of raw shipped iPTM,
shared 256-dimensional LayerNorm and gated transition
(value 256→16 × SiLU(gate 256→16), then out 16→256), residual add, mean pooling
over selected pairs, concatenate log1p(pair count), zero-initialized 257→1
correction plus shipped score. Empty masks always have zero correction.
Only the final readout is initialized to zero. FP32 parameters and fixed
projections, BF16 autocast for trainable linear operations, FP32 pooling and
loss. 13,858 trainable parameters.

Each rank receives one entire mapped interface (450 poses, all original 15
seeds). DDP averages the three mean-centered MSEs, each independently
centering corrected score and native DockQ per interface. AdamW LR 0.001,
weight decay 0.01, betas (0.9, 0.999), global gradient norm clipping 1.0.
100 synchronized optimizer steps including 10 warm-up steps. No optimizer
updates in the CPU test or fixed-batch before/after checks. No continuation.

## Files

- `stage.py`: selects and checks the subset, then streams sparse original
  pose coordinates and derives selected representative deltas. Uses #34's
  prior extraction/plan code.
- `train.py`: CPU preflight, native distance projection parity, benchmark
  architecture and 100-step synchronized DDP loop, fixed-batch loss and
  finite/gradient/frozen checks.
- `supervisor.py`: invokes the previous safe export-drain handoff, checks
  ownership/resource constraints, launches a single distributed benchmark,
  restores the folding parents, verifies new exports and the unchanged
  20-seed guard. A systemd ExecStopPost plus separate fallback timer protected
  restoration during the actual run.
- `manifest.json`, `stage_summary.json`, `model_preflight.json`,
  `train_summary.json` and `steps.jsonl`: reproducible cohort and outcome.
- `handoff.json`, `gpu_telemetry.jsonl`, `stage_resources.jsonl`:
  folding and resource verification.
- `REPORT.md`: results, epoch extrapolation, assumptions and limitations.

Server root:
`~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue36-pose-distance-pilot/`.
The 300 sparse geometry shards remain there. Checkpoint path is
`~/checkpoint/protenix-v2.pt`. No coordinates or weights are committed.
