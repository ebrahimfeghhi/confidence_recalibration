# Select a trunk pass with pose-free global iPTM

Review branch. No GPU switch or service changes. The CUDA patch needs a build and pilot on Alderaan before use. No speedup or accuracy result has been measured.

## Comparison

Use the frozen #46/#47 schedule and five CUDA seeds 500000–500004. First compare 304 inputs (222 Train and 82 Val). Continue one input per remaining cluster each round until 2,498 inputs and 12,490 seeds are covered. The existing schedule hash and cluster counts are checked. Pilot inputs are excluded from results.

Run ten total trunk passes per seed (`--recycles=9`). At each pass compute full-precision output values for global iPTM from the BF16 pair track and target features with both pose injections disabled. This is a selection proxy. Keep the highest scoring pair and single on device, breaking exact ties toward the earliest pass. No trunk files. No extra recycling or early stopping.

Decode pass 10 first, then the winning pass with the same seed and five sample IDs, 200 denoising steps each. When 10 wins, share its decode and scores. Independently rank each 25-pose pool by ordinary pose-conditioned global iPTM, unrounded, with ties broken by ascending seed then sample ID. Never pool the two arms. Ground truth enters only in native scoring. Average native interfaces per reference and references per input as in #46. Report paired mean top-1 DockQ and success at ≥0.23, ≥0.49 and ≥0.80 separately for Train, Val and pooled. The primary comparison uses the same number of candidates. Wall time requires a separate measurement.

## Fast path and review priorities

- Project the invariant target features once per seed. Fuse the BF16 copy with the two target additions. The serial pairformer updates the single track from the pair without feedback. Skip that single track for the proxy, plus PDE, pLDDT and chain-pair scores.
- Only the pose-free scorer uses the [shipped Protenix V2 skip list](../../../workflows/sabdab2/dead_ops.py). It executes 10 of 20 residual operations across the four blocks. The trunk, full reference head and ordinary pose ranking keep the native implementation.

  | Block | Operations executed in order |
  | --- | --- |
  | 0 | Pair transition |
  | 1 | Outgoing and incoming triangle multiplication |
  | 2 | Outgoing and incoming triangle multiplication, pair transition |
  | 3 | Outgoing and incoming triangle multiplication, starting-node attention, pair transition |

- On the first pass of each pilot, run each skipped operation separately on a copy of its actual BF16 input using the as-yet empty winner buffer. A changed element or NaN stops the pilot and identifies the block and operation. This checks the CUDA bundle independently of the earlier PyTorch measurements. These probes never run during production scoring. Use a fresh output directory and repeat the pilot if the binary or weights change. This schedule is specific to the shipped weights.
- Keep the full pair matrix through the last pair update. Only the PAE readout uses a compact list of directed interchain pairs. Match the native global iPTM mask by requiring two real tokens on different chains and a valid frame on the anchor only. This includes heavy–light pairs. The global length scale still uses all real tokens. There is no chain-pair averaging.
- Build and upload the pair indices, anchor offsets and TM weights once per seed. The installer derives an indexed copy of the native LayerNorm kernel without changing the upstream header. Read selected BF16 rows directly, project and reduce in FP32 chunks, then compute anchor means and the maximum in FP64 on the GPU. Transfer one double per pass. The live trunk is read-only. At 1,500 tokens the saved BF16 pair alone takes about 1.15 GB, in addition to scratch.
- Review the local CUDA layout, memory use, second decode and sample paths. Confirm an earlier winner is actually exercised before scaling. Compare a winning earlier decode against a separate fixed-depth replay with identical seeds on site. Check for stale diffusion caches between decodes. No speculative layer removal until score and winner parity are established.
- Pilot mode compares all ten scores to a full confidence forward with both pose inputs disabled (no distance bin and no raw distance). It requires absolute error ≤1e-6 and identical winning pass. A FIFO hashes pass 10 against the existing archive. The five baseline pose RMSDs must each be ≤0.002 Å with global iPTM matching the archive at two decimals. The experiment ranks with raw scores in both arms.
- Inspect `trajectory.csv` for trunk, scoring and winner-copy seconds. CUDA events record these intervals on the work stream. The trace is written after pass ten, and one-time input setup is included in job time only. Each `complete.json` records total job time and decode timings in execution order. Exclude pilots. The second decode is experimental control cost. For actual deployment overhead benchmark against an uninstrumented ten-pass run on the same hardware. A ratio of scoring time to trunk time is only a component estimate.

## Alderaan handoff

Use a fresh directory at `$F/training_ready/pose-free-checkpoints`. Copy this folder's files there. Use the validated sibling #47 scripts including the pilot FIFO support. Leave the live #47 tree and services alone. No launch or automatic GPU handoff is included. Use the site Python environment from #47.

CPU-only preparation in the new directory

```bash
set -eu
F="$HOME/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight"
cd "$F/training_ready/pose-free-checkpoints"
P="$HOME/Protenix/.venv/bin/python"
"$P" -m unittest -v test_protocol
cp -n ../issue47-fixed15/{pilot_hashes.json,round_schedule.csv} .
"$P" install.py "$F/train_pose15/backend" "$PWD/backend"
"$P" run_checkpoints.py --preflight
"$P" run_checkpoints.py --feature-preflight
```

Build the isolated backend with the same local build recipe as #47. Verify binary provenance, free GPU memory, quota and current reservations before any GPU work. The runner inherits card and holder IDs from #47. Treat them as historical, verify or update them before running. Never run a second service on occupied cards. The #47 switch and handoff scripts target the wrong directory for this run.

Only after an authorized GPU handoff, run `run_checkpoints.py --pilot-only` with the site Python. Inspect the three pilot receipts and per-pass traces. On failure investigate before manually clearing the local stop marker. Keep the same binary across all stages. Do not mix old output directories with a rebuilt binary.

After pilot review, `run_checkpoints.py --round1-only` generates the 1,520 paired seed records. Run `score_checkpoints.py --round1-only` with the same OST environment as score47. Run `report.py` for the first-round table and paired_round1.csv. To extend, use `run_checkpoints.py --run-all`, `score_checkpoints.py` and `report.py --full`. Existing bundles are checked before skipping. The score worker can run alongside generation. Run one generator and one scorer at most. Reports require complete matched data.

## Local verification

Eight CPU tests passed, including the per-block schedule and global interchain row checks. The row test uses a C++17 compiler (`CXX`, default `c++`) without linking. The original reporting code also passed a synthetic 304-input run. Source substitutions were smoke-tested on upstream ColabFold-CUDA d136a12e with a stand-in for the site's pose-only anchor. This does not validate the actual site tree, GPU kernel outputs, runtime or memory. The installer also checks the local base by replaying the original #46 patch through patch47.
