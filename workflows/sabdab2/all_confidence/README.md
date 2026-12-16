# All four confidence losses, full-head fine-tuning

Fresh Protenix-v2 shipped checkpoint, two epochs on the original fixed five
seeds × 30 poses per Train input, with the original Val split and fixed
random-500 Train diagnostic. Use the corrected 768-token pose-mapped crops,
the Issue #18 deterministic 30 distinct inputs × 10 poses scheduler,
one rotating reference per seed, and a 20-update warmup to 1e-4. Plain Adam
uses betas (0.9, 0.95), epsilon 1e-8, and coupled decay 1e-8. Save checkpoints
each quarter epoch and evaluate uncropped PAE and ranking each full epoch.

The installed Protenix model's four native confidence objectives are enabled:
PAE, PDE, pLDDT, and experimentally resolved. In the final confidence stage
the relative weights are all one. The common native confidence multiplier of
1e-4 is retained in the optimized objective. Raw component losses are logged
individually. The frozen cohort and reference masks match the earlier PAE
comparison; the confidence losses have no additional PDB resolution filter
in this experiment. The pLDDT representative mask uses Protenix's standard
protein residue dictionary (including UNK) and Cα atom identity from the
cached, pose-mapped atom keys. All four readouts and the single pathway are
active during training. Ten verified originally zero residual operations are
skipped and frozen. No activation checkpointing. Full training uses the
official PyTorch confidence path because the existing C++ trainer exposes
only the PAE readout and pair pathway. Uncropped ranking evaluation uses the
existing optimized PAE-only evaluation path on a copy of the current head.

`train_all.py` uses the corrected runtime from the prior crop arm at
`native-train/crop768-full-head-lr1e-4-epoch1/runtime-pose-crop-v1/workflows/sabdab2`.
Its source digests, original manifest and checkpoint are recorded in the run
metadata. The run uses the existing Issue #18 schedule and metric code.
`folding_queue.py` verifies the three allocated folding cards and initial CPU preflight,
pauses only their verified workers, runs a full-size GPU smoke test and then
the two-epoch job. The service's independent stop hook restores the original
folding workers if the queue terminates unexpectedly. Use the existing
account-wide resource guard alongside the training scope.
