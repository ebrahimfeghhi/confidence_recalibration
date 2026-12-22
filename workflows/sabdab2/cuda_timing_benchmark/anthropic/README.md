# Anthropic Protenix v2 timing comparison

This is a CPU-prepared comparison against the [existing CUDA timings](../results/README.md). The official kit is released with Anthropic's [biomolecular modeling announcement](https://www.anthropic.com/research/claude-uplifts-biomolecular-modeling) and described in *Accelerating open-source biomolecular models with Claude*, Figure 3 and supplementary section S1.7. The [upstream optimization kit](https://github.com/anthropics/uplifting-biomolecular-modeling/tree/b25de510469a941f4dd2d6315ab525ab76967431/protenix_v2) is pinned to the December 20, 2026 update (`b25de510469a941f4dd2d6315ab525ab76967431`). Its vendored stock Protenix is release 2.0.0. The local checkpoint is byte-identical to the official pin.

## Design

- The identical 18 distinct Train inputs from the existing CUDA benchmark, three per target token size (250, 500, 750, 1,000, 1,250, 1,500). The original precomputed paired and unpaired MSAs are used, with their hashes recorded. Templates and training-free guidance are disabled.
- For each input, generate 5, 10, 15, 20, 25, and 30 poses at 20 denoising steps for **both** backends, with two total trunk passes (`--cycle 2` in Protenix, corresponding to `--recycles=1` in ColabFold-CUDA). Both implementations receive seed 500000. Replaying the same seed across different backends does not establish identical random streams or structures.
- The primary official mode is the RTX PRO 6000 compatibility variant of `fast`, with the documented `MODEL_OPT_LEVERS_OFF=blk2_block_path,blk2_chunked_k2b,k2b_flash_triattention` configuration. The unmodified Fast mode explicitly falls back to stock Protenix on this GPU; the two block optimizations have no supported sm120 cells and the K2B triangle-attention optimization was also unavailable in the GPU preflight. The kit’s own validator accepts the ablations. The launcher refuses a stock fallback and preserves the kit’s activation and final reports. `exact` and `big` can be measured as separate conditions if desired. The official `fast` mode on RTX PRO 6000 falls into its untuned compute-capability route (`12.0`, Triton 3.7); do not pretend the device is a B200 (`10.0`). The kit uses its supported defaults. The stock LayerNorm uses the PyTorch route for this compatibility test.
- The official kit provides synchronized trunk, sampler, confidence, full-forward and total prediction timers. The official runner batches the six inputs assigned to each GPU at a given pose count to keep the loaded model resident. It records per-input model times and PyTorch memory peaks, along with wall time and NVML peak for the batch. It also prints peak PyTorch allocated and reserved memory. The launcher records process wall time, sampled NVML memory, every optimization/fallback log, and checks the requested number of structures and summary-confidence files before marking a condition complete.
- The new native runs use the same instrumented CUDA binary and frozen feature files as the original benchmark, but vary the sample count. Each condition is rerun, including 30 poses, to obtain an entirely paired dataset. Native timings use the sum of the individually measured initial/recycle passes, diffusion, and confidence, excluding trunk capture and export overhead. The official full forward includes its additional initialization and confidence-summary operations; the individual method boundaries may differ. The native 5-pose pilot first caught an extra, duplicate best-pose export in the output-count guard; the corrected check counts sample files only. The native implementation uses converted int8-backed weights and the geometric/exponential sampler, while the kit uses its pinned PyTorch checkpoint and its own sampler. Report the resulting implementation-level throughput with these differences in mind. The numerical speed ratios are not guaranteed to transfer across hardware.
- A prospective first GPU compatibility check should use one 250-token input with five poses at 20 denoising steps on each GPU. After confirming the enabled mode, route and outputs, complete the remaining cases. A memory failure should be logged, and a `big` result should be explicitly labeled as such.

## Alderaan setup

```sh
F="$HOME/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight"
D="$F/training_ready/anthropic-protenix-timing"
N="$F/training_ready/cuda-recycle-diffusion-timing"
```

The isolated environment uses Python 3.11.5, torch 2.13.0+cu130, Triton 3.7.1, cuEquivariance 0.11.1 and the official `environment/requirements.lock`. The official stock wheel is installed along with the optimization kit and shared `opt_core`. All seven weight/data files passed the upstream pin verification. The locally generated `setup_verified.json` records the setup and checks. The original CUDA and BioEmu2 environments are separate.

`prepare.py` reconstructs the frozen cohort from the previous `manifest.json`, verifies source job contents and MSA files, checks token counts, and writes the local input manifest. `run.py` also validates those hashes before any inference. `compare.py` joins the completed timing results from both implementations by input ID and pose count.

## Reproduce or inspect the workload without GPU inference

```sh
CUDA_VISIBLE_DEVICES='' "$D/venv/bin/python" "$D/prepare.py" "$N" "$D"
CUDA_VISIBLE_DEVICES='' "$D/venv/bin/python" "$D/run.py" "$D" --dry-run
```

## Launch only after explicit authorization

Do not use active BioEmu2 cards without an agreed handoff. The launcher refuses to start without `--approved` and a specific card, checks the shared folding lock or the recorded suspended owner from a managed handoff, and monitors actual GPU ownership and account resource limits throughout. On an independently idle card with a reservation holder, pass its PID. Omit the holder option if the card has no holder. Do not label an unverified GPU route as tuned.

For the small compatibility check:

```sh
"$D/venv/bin/python" "$D/run.py" "$D" --mode fast --gpu CARD --holder-pid HOLDER --input-id msa_0ee8e4d50a8a4a5330e06800 --poses 5 --approved
```

For the full workload on one card, omit `--input-id` and `--poses`. With three independently reserved cards, assign `--replicate 1`, `2`, and `3` respectively, so each card handles all six pose counts on both backends for the same six complexes (72 conditions per card). Individual completed conditions are resumable. `run_parallel.py` performs a six-condition GPU compatibility test (one input per card, five poses on each backend), then executes the remaining conditions. `handoff.py` uses the existing BioEmu2 pause/resume boundary code when the project cards are explicitly assigned to this benchmark. The planned two-backend sweep had 216 conditions. After the three matched 5-pose, 250-token pilot comparisons, the user prioritized the faster native CUDA path. The resulting CUDA-only sweep has 108 conditions. `reuse_native30.py` imports the 18 verified prior 30-pose, 20-step results after checking the unchanged native manifest, binary, weights, input features and sample counts. `handoff.py run --native-only` resumes this 108-condition experiment; `run_parallel.py --backend cuda` runs only the native executable. The three completed official-kit pilot measurements are retained, labeled by their documented compatibility ablations. No GPU reservations or launch are performed by preparation.

After CUDA-only measurements complete, aggregate and plot them on CPU:

```sh
CUDA_VISIBLE_DEVICES='' "$D/venv/bin/python" "$D/plot_native.py" "$D"
```

The original matched pilot comparison can also be reproduced:

```sh
"$D/venv/bin/python" "$D/compare.py" "$D" --mode fast
```
