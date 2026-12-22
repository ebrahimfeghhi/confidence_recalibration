# CUDA Protenix timing results

The benchmark measured three distinct Train complexes at each of six target token counts, with 30 poses per input at 20 and 200 denoising steps. Both conditions replayed identical features and the same initial seed. Each condition had one initial trunk pass and one additional recycling update. All runs were made on an exclusive NVIDIA RTX PRO 6000 Blackwell Server Edition GPU, with both conditions for a complex assigned to the same card.

## Results

Times are means in seconds over three distinct complexes. Confidence readout is reported separately from diffusion. The combined total after trunk computation is the sum of diffusion and confidence.

| Target tokens | Actual tokens | Initial pass | One recycle | Diffusion (20) | Diffusion (200) | Confidence (20) | Confidence (200) | Combined (20) | Combined (200) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 250 | 248–252 | 0.17 | 0.13 | 0.28 | 2.72 | 0.28 | 0.27 | 0.55 | 2.98 |
| 500 | 499–500 | 0.63 | 0.51 | 0.59 | 5.74 | 1.20 | 1.20 | 1.79 | 6.94 |
| 750 | 749–750 | 1.20 | 1.17 | 0.97 | 9.60 | 2.72 | 2.68 | 3.69 | 12.28 |
| 1000 | 1004–1007 | 2.71 | 2.13 | 1.39 | 13.87 | 5.05 | 5.02 | 6.44 | 18.89 |
| 1250 | 1249–1254 | 3.57 | 3.40 | 1.85 | 18.44 | 8.25 | 8.24 | 10.10 | 26.68 |
| 1500 | 1499–1503 | 5.26 | 5.18 | 2.31 | 23.09 | 12.32 | 12.31 | 14.63 | 35.40 |

![CUDA timing curves](cuda_timing.png)

![Recycling versus 20-step diffusion](cuda_recycle_vs_diffusion.png)

The comparison above uses the same time axis for recycling and diffusion. Confidence scoring is excluded from the diffusion time.

Error bars are sample standard deviations across the three independent inputs. The recycling mean combines the two technical repeats per input before aggregating across inputs.

## Verification and resource use

- All 36 timing conditions completed. Exact final pair and single tensor agreement held for 18/18 input pairs. Maximum relative L2 differences were 0 for the pair and 0 for the single tensor.
- The benchmark phase took 5.92 minutes on the three cards, including readiness checks, initialization, exports, capture validation and I/O. BioEmu2 was verified running again on GPUs 3, 4 and 7 1.25 minutes after the benchmark finished.
- Peak sampled account RAM was 96.8 GB, maximum sampled account CPU use was 5.6 cores, and minimum available host cores was 250.0.
- An initial launch refused the reserved folding locks and restored BioEmu2 without producing any timing records. The retry verified the exact suspended lock owners before running. The refusal had no effect on the measured scientific conditions.

## Regenerate the figures

Run the following from the benchmark folder with Python, pandas, and Matplotlib installed. The script reads the saved raw timing CSV and recreates both figures and the numerical summary on CPU.

```sh
python plot.py results
```

## Files

- `timings.csv`: per-input per-condition stage timings, GPU memory and resource samples.
- `cuda_timing.png` and `cuda_recycle_vs_diffusion.png`: timing overview and direct same-axis comparison.
- `summary.csv`: condition-level means, sample standard deviations and extrema.
- `recycling_summary.csv`: independent-input initial and recycling summaries.
- `timing_seconds_summary.csv`: compact summary in seconds, including speedup and memory estimates.
- `trunk_consistency.csv`: final pair and single tensor comparison for both conditions.
- `native_logs/`: the original native timing logs and committed per-input records.
- `gpu_environment_rep*.json`: assigned GPU identity and hardware metadata.
- `state.json` and `resume_verified.json`: queue handoff and resumed BioEmu2 evidence.
- `replicate*.log`: benchmark worker progress.
