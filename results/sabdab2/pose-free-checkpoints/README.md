# Select a trunk pass with pose-free global iPTM

Review branch. No GPU switch or service changes. Use a fresh build and verify all three pilots before production. No speedup or accuracy result has been measured.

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
- Review the local CUDA layout, memory use, second decode and sample paths. In the pilot only, always decode the best pass from 1–9, even when pass 10 wins. Independently run the native backend to that earlier depth with the same seed and sample IDs. All five poses must match by atom identity, coordinate RMSD ≤0.002 Å and raw iPTM error ≤1e-6. This catches stale state between decodes. No speculative layer removal until score and winner parity are established.
- Pilot mode compares all ten scores to a full confidence forward with both pose inputs disabled (no distance bin and no raw distance). It requires absolute error ≤1e-6 and identical winning pass. A FIFO hashes pass 10 against the existing archive. The five baseline pose RMSDs must each be ≤0.002 Å with global iPTM matching the archive at two decimals. The experiment ranks with raw scores in both arms.
- Inspect `trajectory.csv` for trunk, scoring and winner-copy seconds. CUDA events record these intervals on the work stream. The trace is written after pass ten, and one-time input setup is included in job time only. Each `complete.json` records total job time and decode timings in execution order. Exclude pilots. The second decode is experimental control cost. For actual deployment overhead benchmark against an uninstrumented ten-pass run on the same hardware. A ratio of scoring time to trunk time is only a component estimate.

## Alderaan handoff

Use a fresh directory at `$F/training_ready/pose-free-checkpoints`. Copy this folder's files there. Use the validated sibling #47 scripts including the pilot FIFO support. Leave the live #47 tree and services alone. No launch or automatic GPU handoff is included. Use the site Python environment from #47.

### Preparation without GPU jobs

From a fresh copy in the directory above, run `"$HOME/Protenix/.venv/bin/python" prepare_site.py`. This checks the hashes of the five #47 inputs, copies only the schedule and pilot hashes, runs the CPU tests and three independent feature checks, and generates the patched backend. It refuses to overwrite an existing backend. For a synthetic 304-input integration test run `python -m unittest -v test_round1`.

Build only the af3 target with the local CUDA toolkit and the same architecture as #47. On Alderaan the isolated build used CUDA 13.1, sm_120, two split-compile threads, low CPU priority, CUDA_VISIBLE_DEVICES empty and a private build log and marker. Verify the build stamp and dynamic libraries. Do not run the binary to test it while the cards are occupied.

Run `verify_build.py` once after building. It checks the generated sources, binary markers and shared libraries and creates a deployment manifest. Running `continuous.py` without flags checks that manifest and exits without starting workers.

### GPU handoff

The runner has no default cards or PIDs. After an authorized handoff, verify the current GPU UUIDs, lock ownership, memory, quota and holder processes. Supply three GPU indices and their three corresponding holder PIDs with `--cards` and `--holders`. Use `none` for an explicitly allocated, completely idle card with no holder. If a managed reservation retains the worker lock, the site helper requires a matching live handoff state in this run directory. Do not borrow a stale state file or interrupt another service.

For the unattended sequence, start `continuous.py --launch --cards … --holders …` under the site’s persistent job manager only after the GPU allocation is released to this experiment. The controller has no service-switch or GPU-takeover code. It runs three pilots, verifies the archive and replay checks, runs generation and scoring for Round 1, saves its paired report and then resumes the schedule to cover the remaining inputs. It validates both report counts and the CUDA build. The sign of the DockQ difference never controls continuation. Inspect `continuous.json` and the stage logs for status. A failure writes `stop_requested`. Investigate before clearing this marker. Completed outputs are verified on resume.

For manual stages instead of the controller, use these commands.

1. Run `run_checkpoints.py --pilot-only` with the reservation flags. Inspect all three receipts, per-pass score differences, archive matches and independent replays. Investigate any stop marker before clearing it. Keep the same weights and binary for production.
2. After pilot review, use `run_checkpoints.py --round1-only` with the reservation flags and `score_checkpoints.py --round1-only` in the site environment. One generator and one scorer may run concurrently. Run `report.py` to write `paired_round1.csv` and `summary_round1.json` for 304 inputs. The two timing ratios exclude diffusion and setup.
3. After reviewing Round 1, `run_checkpoints.py --run-all` with the reservation flags resumes the frozen schedule. Use `score_checkpoints.py` and `report.py --full` for the full cohort. Score receipts bind the arm, binary, pose index and interface score file. Missing or changed data cannot be silently pooled.

### Tests

The offline suite includes schedule, rank, weight, replay, resumption and checksum tests. The optional synthetic integration test simulates the native scorer for all 1,520 first-round seeds and checks detection of a modified score file. None of the fixtures measures docking accuracy or GPU runtime.
