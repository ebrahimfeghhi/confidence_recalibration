# Triangle LoRA on SAbDab2

This is the two-epoch experiment specified in [issue #18](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/18). It starts from the shipped Protenix v2 confidence head. The six active incoming and outgoing triangle multiplications in blocks 1–3 each get four rank-8 adapters with alpha 8. Adam updates 122,880 adapter parameters at a peak LR of 1e-3 and 27,136 pose-injection and PAE parameters at 1e-4. The original PAE cross-entropy is averaged over the global pose count.

Both native training scopes use plain Adam with coupled weight decay 1e-8, corrected 768-token crops, and ten poses per input from 30 distinct inputs in each full update, with one seed per input. The scheduler uses all 320,250 frozen Train poses once per epoch and rotates references as in the native full-head control. Each set of 30 input/seed bundles is reused for three updates on disjoint poses to save trunk decoding. Pose-specific crops come from the OpenStructure remapping in the shared runtime. The loader reuses pair features only when mapped token indices agree.

The launcher waits for the active DockQ epoch and both evaluations, then checks that GPUs 3, 4 and 7 are free apart from our holders. Shipped-logit parity and adapter gradient checks gate training. Checkpoints at 0.5, 1, 1.5 and 2 epochs preserve optimizer and schedule state. Uncropped Val and random-500 Train reports at epochs 1 and 2 use the five saved seeds and compare with shipped iPTM. The primary metric is the paired change in pooled Val top-1 DockQ. Test is reserved.

## Files

| File | Purpose |
| --- | --- |
| `train_triangles.py` | Native PAE training, preflight, checkpointing, and uncropped evaluations |
| `adapters.py` | Effective native weights, adapter gradient projection, and Adam |
| `schedule.py` | Seed/reference/pose scheduling, coverage, and resume digest |
| `report.py` | Matched within-seed metrics alongside the existing pooled summary |
| `cuda_cached_confidence.cu` | Native cached-input entry point with the exact trainable native parameter allowlist |
| `native_cached_pae.py` | PyTorch-to-native input and gradient bridge |
| `build.sh` | CUDA build against the established streamed-evaluation overlay |
| `launch.sh` | Alderaan GPU handoff, preflight, automatic resume, and completion receipt |
| `wait_cards.py` | Checks GPU processes and resolves device UUIDs |
| `experiment_queue.py` | Runs the two arms in one GPU queue and chooses which arm resumes first |
| `gpu_watchdog.py` | Watches the assigned cards and recovers a handoff after a full idle window |
| `extend_full_head.py` | Queues full-head epochs 3 and 4 after the original GPU queue completes |
| `test_triangles.py` | CPU checks for the gradient rule and optimizer restoration |
| `test_full_head.py`, `test_experiment_queue.py`, `test_gpu_watchdog.py` | CPU checks for coupled Adam, staging, and GPU handoff recovery |

## Alderaan setup

Set `LORA_RUN_DIR` to the run directory under `training_ready/native-train`. Use the same Protenix environment, frozen manifest and native CUDA overlay as the control. Prepare the shared pose-remapped runtime with `DOCKQ_RUN_DIR="$LORA_RUN_DIR" bash ../dockq_percentile/prepare_runtime.sh`, then build with `bash build.sh`. The launcher expects the CPU adapter and manifest checks to have passed and a `cpu-preflight.ok` marker created by the queue setup. The GPU checks execute at handoff. All reports and checkpoints go to the run directory.

## Interleaved LoRA and full-head runs

The full-head arm starts fresh from shipped Protenix and trains the active PAE head at peak LR 1e-4. Both arms use the same deterministic update composition and pose order, corrected crop, Adam settings, 20-step warmup, gradient clip, uncropped metrics, and checkpoint cadence.

The [issue #18](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/18) queue uses the already running LoRA epoch 1. Its guard watches for the pooled Train report after uncropped inference, parks one rank, and lets rank 0 finish the within-seed statistics. It verifies the full epoch-1 optimizer checkpoint and both final reports before stopping the original service. This keeps any epoch-2 optimizer step from running during the handoff.

The queue then runs full-head epoch 1 and both evaluations. It compares exact values from the two Val reports in descending order of pooled top-1 DockQ, pooled Spearman, and within-seed Spearman. An exact tie gives LoRA priority. The winner runs epoch 2 first, then the other arm runs epoch 2. Each resume restores the optimizer at its saved global step and uses the peak learning rate throughout epoch 2.

The coordinator holds a single lease for GPUs 3, 4 and 7 and checks the cards before each subprocess. Its state directory contains the four stage receipts, `epoch1-selection.json`, and a final `complete.json` or `failed.json` with the affected stage and error. Checkpoint and report receipts are written only after validation. The full-head GPU smoke runs at its first handoff.

The Alderaan watchdog samples GPU process ownership every 10 seconds and logs a status every 30 minutes. A process other than this user's holders on any of the three cards resets the idle window. Recovery requires more than 30 minutes of holder-only observations, an available LoRA checkpoint, and a final GPU process recheck. For an original LoRA job that is still active, it also requires the saved epoch-1 checkpoint and completed Train inference. Recovery finishes LoRA through epoch 2, then finishes the full-head arm through epoch 2. Both use saved optimizer state and reports when available. The queue state contains `watchdog.log`, `watchdog-fallback-request.json` if recovery was requested, and `fallback.log` if it ran.

## Full-head extension

After the original queue finishes LoRA epoch 2 and its Val and random-500 Train checks, `extend_full_head.py` takes the same GPU lease. It resumes full-head PAE from optimizer step 2,136 at LR 1e-4 and runs epochs 3 and 4 with the same loss, sampler, crop mapping, and Adam state. It saves halftime and end-of-epoch checkpoints and evaluates uncropped Val and random-500 Train after each full epoch. The trainer allows the original full-head epoch-2 checkpoint to cross the new epoch limit while checking every other recorded identity field.
