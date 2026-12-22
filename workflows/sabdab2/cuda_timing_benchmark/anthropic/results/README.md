# 20-step CUDA pose-count scaling

Both backends first completed a matched 250-token, five-pose pilot on the same three complexes. The Anthropic Fast compatibility configuration used the official kit’s documented ablation option to disable `blk2_block_path`, `blk2_chunked_k2b`, and `k2b_flash_triattention` for sm120; LayerNorm used the kit’s PyTorch fallback. This tests the compatible subset of the kit on these cards. The reported paper speedups used other hardware.

The pilot mean compute-stage sum was 0.651 s for native CUDA and 5.311 s for the compatible Anthropic configuration. At the user’s direction, the remaining sweep used CUDA only. The verified existing 30-pose, 20-step results were reused for the same 18 inputs; the other five pose counts were timed using the same CUDA backend, frozen features and seed.

## Results

The time below is diffusion alone (seconds), excluding confidence and trunk computation. Each cell averages three distinct complexes. All conditions use 20 denoising steps.

| Target tokens | 5 poses | 10 poses | 15 poses | 20 poses | 25 poses | 30 poses |
|---:|---:|---:|---:|---:|---:|---:|
| 250 | 0.075 | 0.113 | 0.150 | 0.201 | 0.242 | 0.276 |
| 500 | 0.124 | 0.222 | 0.288 | 0.392 | 0.487 | 0.593 |
| 750 | 0.173 | 0.325 | 0.462 | 0.617 | 0.807 | 0.973 |
| 1000 | 0.257 | 0.460 | 0.658 | 0.910 | 1.163 | 1.392 |
| 1250 | 0.324 | 0.595 | 0.907 | 1.257 | 1.527 | 1.847 |
| 1500 | 0.375 | 0.730 | 1.167 | 1.532 | 1.933 | 2.312 |

![CUDA pose-count scaling](cuda_pose_count_scaling.png)

![Recycling and diffusion on the same scale](cuda_pose_count_vs_recycle.png)

## Verification

- All 108 input/pose-count conditions completed (18 inputs × six pose counts), with the requested sample files verified or imported from the previous validated native benchmark. For every input, both the pair and single trunk tensor SHA-256 digests agree across all six pose counts.
- The final CUDA-only benchmark phase took 8.76 minutes across three cards and BioEmu2 was verified running on all three 1.70 minutes afterward.
- Peak sampled account RAM was 106.2 GB, maximum sampled CPU use was 8.9 cores and minimum available host cores was 250.5.
- NVML polling did not observe the native GPU process in 14 short timing conditions. These are recorded as zero in the raw measurements and excluded from memory summary means. Timing measurements are from the synchronized native timers.
- Prior launch attempts reveal the unsupported optimization routes; the measured pilot is from the compatible, active kit configuration. No stock fallback was used as an official optimization measurement.

## Reproduce

From the parent benchmark folder, run `python plot_native.py results` to recreate the two figures and CSVs, or `python compare.py results --mode fast` to recreate the three matched pilot rows. The scripts read the archived per-condition `complete.json` receipts and use pandas and Matplotlib for plotting. The frozen input manifest and CPU setup verification are in the parent directory.

- `cuda_pose_count_timings.csv`: raw condition measurements.
- `cuda_pose_count_summary.csv`: grouped means and sample standard deviations.
- `comparison_fast.csv` and `comparison_fast_summary.csv`: three valid matched pilot observations.
- `records/`: individual receipts and native or official inference logs.
- `state.json` and `resume_verified.json`: final GPU handoff and restoration evidence.
