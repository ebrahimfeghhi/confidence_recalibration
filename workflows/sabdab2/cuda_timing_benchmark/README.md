# CUDA Protenix recycling and diffusion timing benchmark

## Design

Select three distinct standard-residue Train model inputs closest to each requested token size (250, 500, 750, 1000, 1250, 1500), breaking equal distance by input ID. Record actual token counts, native MSA depth, atom count, chain IDs and hashes of the exact inputs. There is no quality-based selection.

The native CUDA Protenix-v2 backend uses the same original weights, MSA featurisation path and `--fast` inference mode as the existing dataset. For each of 18 complexes, the two conditions generate 30 poses at 20 and 200 denoising steps. Each condition starts from scratch with the same seed and identical input features, performs one initial trunk pass plus one recycling update (`--recycles=1`, two total passes), then generates the poses. The first and second trunk passes are timed individually, including MSA sampling and GPU synchronization. The second pass is the recycling measurement. Denoising and confidence readout are separately timed using the native stage timings; their sum is also reported. Capture of the final trunk occurs after the pass timer stops and is only for verification. Native total and observed wall time include instrumentation and output I/O, so use the separate stage measurements for compute timing.

The read-only pair and single capture allows checking whether the two runs use the same trunk representation without assuming a stored trunk is a resumable CUDA checkpoint. Exact SHA256 equality is preferred; relative L2 differences up to 0.002 are recorded as small numerical variation. Material discrepancies stop the comparison for inspection. The original seed/sample mapping and native precision are held fixed. Condition order alternates across complexes. Report all raw timings and mean, sample SD, median, min and max across three independent inputs per target size. Average the two recycling measurements for each input first when summarizing the recycling update. Memory peaks are approximate sampled values from NVML at each polling interval. No timing result is fabricated from nominal FLOPs.

## CPU-only setup

From the directory containing `prepare.py` and `run.py`, on Alderaan:

```sh
F="$HOME/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight"
D="$F/training_ready/cuda-recycle-diffusion-timing"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$HOME/Protenix/.venv/bin/python" prepare.py "$F" "$D"
```

Preparation copies the existing pose-only CUDA backend into an isolated benchmark directory, instruments its pass timing and state capture, compiles it on CPU, and prepares the features on CPU. No inference is run and existing folding/BioEmu2 binaries and state are untouched. `manifest.json` freezes the exact 18 inputs, sources, feature hashes, binary and weight hashes. A separate SHA256 verifies it. Setup refuses to overwrite a previously completed manifest.

## Launch after authorization

Only after GPU work is authorized, choose one idle physical GPU. All other jobs may continue; the selected GPU must have no foreign compute process and sustained idle utilization at the beginning of each timing run. If a project holder is already present, pass its exact PID using `--holder-pid`; otherwise omit it. The script takes the project GPU lock and checks device ownership throughout each native process. It terminates only its own benchmark child on resource or ownership failure. No job is preempted. For a single-GPU run, use one card throughout all 36 timings. For the three-GPU run, use the same GPU model on each card and execute both denoising conditions for each input on its assigned card. Exact GPU UUID, model, driver and memory size are saved.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$HOME/Protenix/.venv/bin/python" run.py "$D" "$F" --gpu PHYSICAL_GPU --approved
```

Only pass `--approved` after launch confirmation. Each input's two measurements are committed atomically and are resumable. Completed pairs are skipped on restart. Transient pose files and raw trunk captures are reclaimed after each paired measurement; native logs, timing records and state comparison hashes are retained. `timings.csv` has raw condition metrics, `summary.csv` has the separate condition aggregates, and `recycling_summary.csv` reports the independent-input mean and sample SD for the one recycling update. `trunk_consistency.csv` records the shared-trunk verification.

For three idle GPUs, use the launcher below after approval. Each card runs six independent complexes, one at each token size, and both denoising conditions for each complex. The launcher checks all three cards before starting any worker, and the worker-specific logs and physical GPU UUIDs remain recorded. It never pauses the active BioEmu2 campaign itself. `handoff.py` is the Alderaan-specific wrapper for an approved pause and automatic restoration. It waits for a BioEmu2 replica boundary, lets the active folding exports finish, and leaves the original folding parents suspended with their GPU locks. The benchmark verifies the paused parent’s identity, lock ownership, and GPU process list before using that card. Every native timing run checks that the parent stays suspended and that no unrelated GPU process appears. The wrapper resumes BioEmu2 and verifies new committed predictions on all three cards after the benchmark, including on failure.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$HOME/Protenix/.venv/bin/python" run_parallel.py "$D" "$F" \
  --gpus GPU_A GPU_B GPU_C --approved
```

Optionally append `--holders PID_A PID_B PID_C` for existing reservation holders (use `0` where absent). To re-aggregate already completed runs without launching any GPU work, run `run.py "$D" "$F" --summarize-only`.

## Prepared Alderaan cohort

| Target tokens | Actual token sizes |
|---:|---|
| 250 | 251, 252, 248 |
| 500 | 500, 499, 499 |
| 750 | 750, 750, 749 |
| 1000 | 1004, 1004, 1007 |
| 1250 | 1249, 1249, 1254 |
| 1500 | 1500, 1499, 1503 |

The instrumented CUDA binary and all 18 CPU feature bundles are prepared on Alderaan. Their hashes and the weight hash have been rechecked. Based on the 188 prior CUDA folds in issue #43, approximate size-matched estimates are 17–22 minutes on one card, or 6–8 minutes on three independent cards, excluding any waiting for GPU availability or handoff. These were preparation-time estimates. The preparation directory occupied 1.5 GB before inference. See `results/README.md` for measured runtimes, the plot and verification of the completed run.
