# Approved BioEmu2 pilot results — 18 December 2026

Completed at approximately 10:58 AM EST. [Issue #24 approval](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/24#issuecomment-7845256469) authorized the exact two original poses. Ebrahim subsequently authorized the use of all three folding GPUs. The original plan is preserved in `README.md` and `plan.json`, with this report recording the executed hardware schedule. The smoke check ran on GPU 3. Full replica seeds 2026121801, 2026121802 and 2026121803 ran respectively on GPUs 3, 4 and 7, each evaluating both poses. No additional poses or AutoHMD simulations were run.

## Primary result

BioEmu2 ranks the high-DockQ pose as more stable in this case. The signed mean iRMSD difference (good minus bad) is **−1.5694 Å**. This is opposite to AutoHMD's **+0.6924 Å** difference at the matched 1 ns grid. Experimental DockQ is 0.941 for good and 0.012 for bad; shipped chain-pair iPTM is 0.2672 and 0.8627, respectively. If lower motion is taken as favorable, all three matched BioEmu2 replica pairs agree with the DockQ ordering. Both metrics are separately reported. This selected two-pose case establishes feasibility only.

All measurements below are Å. Each mean, maximum and population SD is calculated on the 70 post-start frames in a replica and then averaged over the three replicas. The measurement mask is the exact mapped AutoHMD CA mask (85 good, 89 bad), aligned jointly to each original pose. Both masks include the full antibody–antigen partner; the light-only sensitivity is reported separately.

| Method (1 ns grid) | Good mean | Bad mean | Good − bad | Good mean max | Bad mean max | Good mean SD | Bad mean SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| AutoHMD | 2.2554 | 1.5630 | +0.6924 | 5.2042 | 3.4692 | 0.9016 | 0.5950 |
| BioEmu2 | 1.2076 | 2.7771 | −1.5694 | 2.0106 | 5.1685 | 0.2909 | 1.1010 |

| BioEmu2 replica seed | GPU | Good mean | Bad mean | Good − bad | Good max | Bad max | Good SD | Bad SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2026121801 | 3 | 1.2011 | 2.6742 | −1.4731 | 1.8181 | 5.0583 | 0.2090 | 0.8899 |
| 2026121802 | 4 | 1.2980 | 3.0147 | −1.7167 | 2.2916 | 5.9219 | 0.4087 | 1.2920 |
| 2026121803 | 7 | 1.1237 | 2.6423 | −1.5186 | 1.9222 | 4.5255 | 0.2551 | 1.1212 |

### Mask sensitivity

All prespecified masks yield the same direction. The common intersection is particularly informative because identical atom identities are measured in both poses, though it samples a smaller interface region.

| CA mask | Good mean | Bad mean | Good − bad |
|---|---:|---:|---:|
| Exact AutoHMD mask (primary) | 1.2076 | 2.7771 | −1.5694 |
| Original 8 Å contacts, capped residues excluded | 1.2120 | 2.6072 | −1.3952 |
| Intersection of both AutoHMD masks | 1.0128 | 1.4296 | −0.4168 |
| Original light–antigen contact only | 1.1754 | 3.0882 | −1.9128 |

The matching 1 ns reference grid for AutoHMD is obtained directly from its existing 12.5 ps traces. BioEmu2 uses a learned time-lagged transition with no heated schedule. It retains the original terminal residues, omitting only the three OXT atoms required by its topology. AutoHMD replaced four terminal residues with caps; two capped antigen terminal residues contacted the antibody in the low-DockQ pose. The preparation difference remains a dynamical confound even when the exact same atoms are measured. No 390 K label or AutoHMD classification threshold was applied to BioEmu2.

## Input and geometric checks

The smoke check passed both poses. Each started from the byte-verified original CIF mapped into the approved topology, with all common atom coordinates unchanged to within the previously recorded 0.000002 Å. Original files were preserved. All six full trajectories included the unchanged initial frame and exactly 70 finite post-start frames (1 ns interval); 420/420 post-start and 426/426 total frames passed the upstream high-quality geometric validity criteria. No frames were dropped, retried or imputed. All valid-only sensitivity values therefore equal the full-grid values. The 1 ns smoke endpoints alone gave 0.8338 Å good and 0.6496 Å bad; this technical check was too short for a biological interpretation.

The verified local unpaired A3Ms are the only MSA source. Each independent GPU process computed the equilibrium-mode embeddings once from the identical system, verified MSA and checkpoint, then reused that embedding across both poses. Cross-GPU bitwise embedding identity was not measured. The initial pose was never replaced by an equilibrium sample or new structural prediction. Every endpoint conditioned on the preceding frame, using the pinned model and official 200-step EDM sampler with no steering/resampling. Molecular system, mask indices, time grid and local MSA hashes were revalidated at worker startup. No external sequence uploads occurred.

## Runtime and resources

| Item | Observed |
|---|---:|
| GPU smoke propagation, good / bad | 5.41 s / 5.02 s |
| GPU smoke total (model, MSA, endpoints) | 17.77 s |
| Full replica worker wall time | 700.4–704.3 s |
| Approximate steady-state per 1 ns propagation | 4.9–5.0 s |
| GPU occupancy including handoff and smoke | 2,192.4 GPU-s (0.61 GPU-hours) |
| Peak PyTorch allocated / reserved | 4.12 / 6.16 GB per worker |
| Maximum observed GPU memory incl. holder | 7,803 MiB (8.18 GB) |
| Peak observed account RAM incl. cache | 105.73 GB |
| Peak observed account CPU | 7.76 cores |
| Peak sampled isolated workspace disk | 13.96 GB |
| Retained pilot output incl. raw trajectories | 13.45 MB |

The three GPUs were busy around 95–96% during sampling. One GPU would need roughly 35 minutes for the full six replicas at the measured per-step rate, plus small setup overhead. The total allocation stayed well under the 4 GPU-hour, 80 GB VRAM, 1 GB output and 20 GB total workspace limits. Disk checks used conservative wheel-extraction bounds and sampled allocated space, not continuous peak telemetry. No new system-level software was installed.

The CUDA environment is a separate local venv using official PyTorch 2.13.0+cu130, the pinned source and cuEquivariance CUDA13 0.11.1 extras. Its hash-verified package records are `cuda-wheel-artifacts.json` and `cuda-freeze.txt`. Dependency checks passed. `prepare_cuda.py` recreates the environment using verified wheels and the original guarded budget. Installation began while folding remained active and finished with 13.945 GB allocated across the workspace.

## Folding restoration

The prior `sabdab2-pose30-waves.service` main PID and queue were preserved. At handoff, the Val catch-up was running, the database contained 22,631 new bundles, and the most recent published CSV covered 3,646,590/7,719,300 score rows. Per card, the GPU export process finished successfully with all 30 CIFs and 30 score files present before BioEmu2 used the card. The folding parent was suspended while its export ran, retaining the original lock and job, then resumed after the pilot. The existing scoring service continued independently; no folding datasets, markers or scripts were rewritten. On completion all three workers resumed at 10:58:29–10:58:30 AM EST, and each published a new completed fold by 10:58:34 AM EST. The folding service stayed active. The independent fallback timer was removed after verification.

`handoff.py` is the explicit, bounded orchestration used for this approved case, with unconditional restoration, systemd ExecStopPost and a separate fallback timer. `run_pilot.py` gates inference on the explicit approval token from the supervisor. The execution entry point does not run by default or from CI. `summarize_pilot.py` and `pilot-results.json` allow inspection of the results without loading any model or trajectory. The latter records every per-frame iRMSD, validity flag, replica summary, resource peak and restoration state. Raw coordinates and weights stay on Alderaan in the isolated workspace; neither is included in Git.
