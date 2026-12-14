# SAbDab2 full-head DockQ percentile run

This workflow launches one epoch on the frozen SAbDab2 Train split, starting from shipped Protenix-v2. Uncropped evaluation uses the random 500 Train inputs and all 364 Val inputs. Each reference interface has five saved seeds and 30 poses per seed. Evaluation ranks poses within each seed and across all 150 poses, with shipped chain-pair iPTM as the baseline.

## Recipe

| Setting | Value |
| --- | --- |
| Training | 2,135 distinct inputs, 320,250 poses, 1,068 AdamW updates on Alderaan GPUs 3, 4, and 7 |
| References | Same rotating reference schedule as the full-head PAE control |
| Targets | Average DockQ ranks within each reference interface across all 150 poses, scaled by `(rank - 1) / 149` |
| Chain pairs | The pose-specific predicted chain pair assigned by OpenStructure |
| Head | Train the active confidence pair stack and the new zero-initialized attention pooling and scalar readout |
| Loss | Raw-output percentile MSE |
| Crop | One reference crop per epoch, remapped to the pose-specific chain assignment and capped at 768 tokens |
| Optimizer | AdamW, betas `(0.9, 0.95)`, weight decay 0, gradient norm cap 25 |
| Learning rates | `1e-4` pretrained pair stack and `1e-3` new readout, both with 20 linear warmup updates |
| Checkpoints | Optimizer and model state at 25%, 50%, 75%, and 100% of the epoch |

The fixed split and bundle hashes were verified before launch. The crop preflight found 606,060 visible targets out of 606,210 scored targets in the scheduled epoch. The original reference crops hide all scored pairs on 150 of the 320,250 scheduled poses. The [crop contact-loss audit](analysis/crop_contact_loss/) gives individual input sizes, anchor locations, and contact counts for the 29 interfaces that lost more than half of their representable native contacts on every supervised pose.

## Pose-mapped crops

Future DockQ runs sample one reference crop per epoch with the original anchor rule and RNG key. For each pose, the loader maps the crop into model-token coordinates using that pose’s saved OpenStructure permutation. It groups poses with identical token sets and slices their token features, both pair axes, and coordinates together. Each loss uses the pose’s original sample ID for its full-pool percentile label. Evaluation remains uncropped.

The CPU contact replay recovered all representable contacts on the 6,450 targets from the 98 audited interfaces. Across the whole frozen Train schedule, both crop modes had 606,060 visible targets out of 606,210. Among the 1,645 seed bundles above the crop cap, 126 used two mapped crops and the rest used one. [Audit and CPU verification](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/13#issuecomment-7711387953)

## Run files

The original reference-crop experiment lives on Alderaan under `~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/native-train/crop768-dockq-percentile-epoch1/`. Its `queue.log` records progress. The `checkpoints/` folder contains the quarter checkpoints, per-pose evaluation CSVs, Train and Val metric JSONs, and `summary.md` when evaluation completes. The early uniform-LR attempt and the restart to add quarter checkpoints were both stopped before any checkpoint. The original reference-crop run started from shipped weights.

| Repo path | Purpose |
| --- | --- |
| [train_dockq.py](train_dockq.py), [report.py](report.py) | Native training, quarter-epoch resume, and matched within-seed and pooled evaluation. |
| [build_targets.py](build_targets.py) | Verify the frozen score files and build the five-seed percentile targets. |
| [cuda_cached_confidence.cu](cuda_cached_confidence.cu), [native_cached_pae.py](native_cached_pae.py), [native.patch](native.patch) | Native pair-feature forward and backward, with verified dead operations skipped. |
| [runtime.patch](runtime.patch), [prepare_runtime.sh](prepare_runtime.sh) | Restore the shared SAbDab2 loader, batch scheduler, and metric code with pose-mapped crop support. |
| [test_pose_crop.py](test_pose_crop.py) | CPU checks for permutation direction, feature slicing, and original pose IDs. |
| [build.sh](build.sh), [run.sh](run.sh), [paths.py](paths.py), [wait_cards.py](wait_cards.py) | Build the native library, resolve external inputs, and launch or resume with three available GPUs. |

The percentile readout is shared with the [archived attention implementation](../../../results/dockq-percentile/training/source/workflows/runtime/phases/dockq_percentile_readout.py).

## Reproduce

Use a Git clone with history, the compiled Protenix Python environment, and the original scored fold cache and reference labels. Set the training-ready directory to the one containing `first-run/manifest.json` and `native-train/train-eval-random500.json`. The manifest SHA-256 is `fa98b5c78a91b36be84d937306c526f3dcef84bb19a37b902e57e86b3d09da2e`. The native build uses the [pinned ColabFold-CUDA and C++ sources](../generation/) and applies this folder’s training patch to a private source copy.

```bash
export SABDAB2_TRAIN_READY=/path/to/SAbDab2_v0.3.0/fold_preflight/training_ready
export DOCKQ_RUN_DIR=/path/to/new-dockq-run
# Set COLABFOLD_CUDA, PROTENIX_PYTHON, or PROTENIX_CHECKPOINT if they use custom paths.
bash workflows/sabdab2/dockq_percentile/build.sh
bash workflows/sabdab2/dockq_percentile/run.sh 3 4 7
```

The launcher applies the shared [training memory limits](../README.md#train) to all ranks. Use assigned GPU indices in the last command. The default is `pose-mapped`. Set `DOCKQ_CROP_MODE=reference` to reproduce the original reference-crop experiment. Checkpoints record the crop mode and resume with that setting. The frozen data, model weights, compiled library, and results are external to Git.

Run the CPU regression tests with `bash workflows/sabdab2/dockq_percentile/prepare_runtime.sh` followed by `python workflows/sabdab2/dockq_percentile/test_pose_crop.py` in the Protenix environment.
