# Issue #43: five extra Protenix trunk passes

## Approved CUDA-only cohort

The initial 222 input IDs are exactly those selected for issue #41, one per merged Train cluster. All original pose-to-pose DockQ matrices and their score/chain mappings were verified. The unconstrained extreme-seed selection included 76 imported PyTorch seeds. At the user's request, these were excluded, and then selection was restricted to the five original CUDA-generated seeds with saved trunks (500000–500004) to permit direct replay verification. Select the first minimum and last maximum mean seed agreement, retaining only inputs with a difference ≥ 0.2. Agreement averages the two directional scores of each of 435 unordered sibling pairs, then weights scored interfaces equally within input. No selection uses DockQ to the reference or iPTM. This yields 94/222 original representatives (188 selected seeds, 5,640 new poses); 128 are excluded solely by the agreement-gap criterion. The selected original mean low/high agreements are 0.18272/0.69496, mean gap 0.51224, minimum 0.21020. No representative is substituted.

![Cached seed selection](cached_gap02_scatter.png)

`selection_cached_all222.json.gz` records the five eligible seed extremes for all original inputs. `selection_cached_gap02.json.gz` is the frozen filtered manifest (verify the uncompressed SHA256 using the adjacent checksum). `depth_verification94.json` verifies the original archive receipt, decoded `trunk.npz` SHA256 and its `ci_N_cycle=10` for all 188 selected seeds. All original cached coordinates, original feature sources and saved trunks are preserved.

## GPU preflight and protocol

Use the original MSA-only job, its recorded native featuriser, CUDA Protenix-v2 quantized weights, original seed, 30 samples, `--fast`, 200 diffusion steps and `--recycles=14` (15 total passes). The two source CUDA exporters use the deterministic per-sample RNG seed `seed + (sample_index << 32)`. No baseline diffusion is regenerated. The saved pair and single representations are checked against a read-only capture of the first 10 passes from an isolated build of the existing pose-only CUDA backend; the live trunk state is never widened or modified by that capture. Before full generation, three trunk-only pilots cover small, medium and large inputs. Non-bitwise equality is permitted; both pair and single relative L2 deviations must be ≤0.002. Every extension is checked at the same pass-10 checkpoint. A mismatch stops the generation stage and preserves evidence rather than using potentially confounded data.

Estimated baseline aggregate fold time from the 188 archived timing records is 1.67 GPU-hours. With five extra passes plus verification and handoff, budget roughly 45–70 minutes on GPUs 3, 4 and 7, subject to measured pilot and generation rates; CPU scoring can continue independently. Original archives total 0.56 GB and new uncompressed coordinate/summary/scoring files plus transient prefix and original trunk comparisons are budgeted conservatively at under 20 GB. Quota headroom exceeds 270 GB; 100 GB of reserve is maintained, and the user-slice resource guard monitors RAM, CPU, host headroom and quota. Other GPUs are occupied. GPU allocation will suspend BioEmu2 at a committed replica boundary, verify folding restoration, then safely drain the folding exports before taking GPU 3/4/7. Completion or failure restores folding and then the original BioEmu2 queue, verifying fresh work on each GPU. Original archives and partial BioEmu2 coordinate shards are retained.

## Files

- `select43.py`, the cached-seed manifests, `cached_seed_agreement_pairs.csv`, scatterplot and `verify43.py`: deterministic selection and original depth verification.
- `patch43.py`, `fold43.py`: isolated prefix instrumentation and resumable 15-pass-only generation.
- `score43.py`: OST one-to-one reference mapping, chain-pair iPTM, and directional pose-to-pose DockQ with the original atom policy applied identically to all 30 poses.
- `launch43.py`: safe GPU handoff, trunk-only gate and BioEmu2 recovery; `report43.py` and `publish43.py`: paired analysis, plot and GitHub publication.

The main effect is the per-input low-seed agreement change minus high-seed agreement change, with 10,000 paired input bootstrap draws. The baseline samples are also used to select the extremes, including the minimum-gap filter. Regression to the mean and unequal headroom can influence the result, so treat it as exploratory. No Val or Test is used.
