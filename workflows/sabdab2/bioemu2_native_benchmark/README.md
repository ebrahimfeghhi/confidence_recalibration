# Native BioEmu2 trunk-cache benchmark (issues 31–32)

This directory records the isolated native benchmark. The folding implementation and data remain separate.

- `trunk-cache.patch` adds opt-in `--cache-trunk` to the native resident worker at ColabFold-CUDA revision `836606c4a6b3fd04d430ad81b2e0ac653c1dd1eb` (C++ submodule `c2f035dfc69ef57e04bcc5d99a381e0ca608380f`). The existing cold and resident paths remain available.
- `stage.py` is the original issue-31 staging script used to establish source checksums and anchor inputs.
- `stage32.py` extracts exactly 30 original samples per input from the scoring ledger and validates each native feature export without using a GPU.
- `runner32.py` drives one worker, verifies anchors and cache counts, records per-job timings, and restores folding using the existing `bioemu2_pilot/handoff.py` helper. The Alderaan paths identify the original benchmark directories and data.

## Implementation

The model is loaded once into the worker. The raw single, pair and input embedding tensors are copied into a single-entry host cache so that the denoiser retains its normal ability to overwrite its working pair buffer. The next job must exactly match all other native feature tensor bytes, metadata, templates and trunk pass count. Only `x0`, `coords_cond` and the sampler seed can differ. A different input clears the previous cache before the next trunk call. The denoiser's static context, propagation coordinate conditioning, per-job feature views, sampler conditioning and RNG are fresh on every endpoint. No persistent coordinate-conditioned tensor is reused.

For the native implementation, apply the patch to the pinned revision in an isolated checkout with its pinned submodule and build `bash build.sh --archs=120 --cuda-home=/usr/local/cuda bioemu2`. Use the same int8 weight artifact fetched in issue 31, default native fast precision, FP8 disabled. The worker receives already verified native CPU feature directories. A benchmark request uses one 70 ns propagation, one sample, plain EDM, 200 denoising steps, four trunk passes, step scale 1.0. Only the source poses specified in issue 32 are eligible. The original issue 31 outputs serve as the anchor references.

The recorded run on Alderaan is under `~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/bioemu2-native-benchmark32`. The issue 31 artifacts are in the sibling `bioemu2-native-benchmark31` directory. For issue 32, the server's scripts were staged in the latter directories as recorded in the source. The GPU service was protected by both an idempotent `ExecStopPost` restorer and a separate fallback timer. Do not relaunch a completed benchmark without authorization.
