# Triangle LoRA on SAbDab2

This is the two-epoch experiment specified in [issue #18](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/18). It starts from the shipped Protenix v2 confidence head. The six active incoming and outgoing triangle multiplications in blocks 1–3 each get four rank-8 adapters with alpha 8. Adam updates 122,880 adapter parameters at a peak LR of 1e-3 and 27,136 pose-injection and PAE parameters at 1e-4. The original PAE cross-entropy is averaged over the global pose count.

Each full update contains ten poses per input from 30 distinct inputs, with one seed per input. The scheduler uses all 320,250 frozen Train poses once per epoch and rotates references as in the native full-head control. Each set of 30 input/seed bundles is reused for three updates on disjoint poses to save trunk decoding. Pose-specific 768-token crops come from the OpenStructure remapping in the DockQ runtime. The loader reuses pair features only when mapped token indices agree.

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
| `test_triangles.py` | CPU checks for the gradient rule and optimizer restoration |

## Alderaan setup

Set `LORA_RUN_DIR` to the run directory under `training_ready/native-train`. Use the same Protenix environment, frozen manifest and native CUDA overlay as the control. Prepare the shared pose-remapped runtime with `DOCKQ_RUN_DIR="$LORA_RUN_DIR" bash ../dockq_percentile/prepare_runtime.sh`, then build with `bash build.sh`. The launcher expects the CPU adapter and manifest checks to have passed and a `cpu-preflight.ok` marker created by the queue setup. The GPU checks execute at handoff. All reports and checkpoints go to the run directory.

## Full-head control at 1e-4

`launch_full_head.sh` starts a fresh two-epoch run from shipped Protenix after the triangle LoRA reports land. It uses standard PAE cross-entropy and plain Adam with coupled weight decay 1e-8 at peak LR 1e-4. The control keeps ten seed bundles of 30 poses per full update and covers the same 320,250 poses per epoch. It uses the corrected OpenStructure-remapped crop, the same 20-step warmup and gradient clip, and identical uncropped metrics and checkpoint cadence.

Set `FULL_HEAD_RUN_DIR` to the waiting arm's workspace. Prepare the same shared runtime there. The control reuses the native full-head library and launches after a one-GPU gradient and optimizer preflight. `test_full_head.py` verifies coupled Adam weight decay on CPU using the optimizer's first moment.
