# Reference-free agreement preflight

[Issue #46](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/46). CPU-only evaluation of the existing 20-step and 200-step ensembles completed on 22 December 2026. The adaptive GPU experiment has not started.

![Reference-free agreement](reference_free_agreement.png)

All 2,499 inputs and five original seeds (12,495 input–seed pairs) were scored independently for the first five original sample IDs (0–4). The one Val input without a scorable native interface is present in the per-seed CSV and excluded only from comparisons with native-mapped agreement, yielding 12,490 matched seeds from 2,498 inputs. Train and Val counts are 10,675 and 1,815 matched seeds, respectively. Coordinates and short-diffusion seeds are verified against the existing archived original and generated pose manifests. No additional diffusion or confidence work is required for these results.

| Comparison | Train Spearman | Val Spearman | Pooled Spearman | Pooled MAE |
|---|---:|---:|---:|---:|
| Reference-free 200 vs 20 denoising steps | 0.937 | 0.938 | 0.938 | 0.075 |
| 200-step native-mapped vs reference-free | 0.991 | 0.996 | 0.992 | 0.008 |
| 20-step native-mapped vs reference-free | 0.992 | 0.997 | 0.993 | 0.008 |

At the strict 0.80 threshold used in the planned experiment, 20-step and 200-step reference-free estimates classify 91.64% of seeds identically. Of the matched seeds, 24.19% exceed 0.80 with 200 denoising steps and 28.17% with 20. There are 771 seeds that exceed 0.80 only at 20 steps, and 273 that exceed it only at 200 steps. Within the same denoising schedule, switching from native-mapped agreement to reference-free agreement preserves the above/below-threshold category in 99.31% (200 steps) and 99.26% (20 steps) of seeds.

## Calculation

Input antibody/antigen roles were consistent across all references sharing an input (2,499/2,499). The agreement computation uses only these input roles, chain sequences and predicted coordinates. For each of the ten unordered pose pairs, sequence-identical chains are permuted jointly within their antibody or antigen role. Select the single reciprocal one-to-one mapping that maximizes the mean of both directional DockQ scores. In each direction, average only predicted antibody–antigen interfaces that have contacts in the reference pose. If the mapped interface has no contacts in the other pose, its contribution is zero. An entirely empty reference direction also contributes zero. Both directions are averaged, then the ten pair scores are averaged. No experimental structure, native chain mapping, DockQ label or iPTM enters the reference-free calculation.

The existing PyTorch-vectorized directional DockQ implementation (`dockq_torch.py`) supplies the atom-contact and RMSD computation. Its all-atom policy is used unless layouts of sequence-identical chains differ, in which case terminal OXT is omitted consistently for that entire sequence-pair group and the policy is recorded. The native-mapped comparator is calculated using the exact same first five sample IDs from the prior directional pairwise agreement matrices, averaging the interfaces within each reference and references within the input. The two methods therefore differ in interface selection, missing-contact treatment and chain assignment as intended.

The geometry validation on an actual identical-copy input gives agreement 1.0 after swapping identical model chain labels and 0.0 after moving the antigen away. Synthetic tests also verify a single joint reciprocal mapping and handling of partially or entirely missing contacts. All 2,499 inputs completed in 271.4 seconds with 48 CPU workers and zero failures. Existing GPU work continued.

## Artifacts and reproduction

- `agreement_by_input_seed.csv` — all 12,495 input–seed rows, with both reference-free and native-mapped scores. The unscorable Val input has missing native-mapped values.
- `metrics.json` — full-precision split and pooled metrics, including threshold contingency counts.
- `reference_free_agreement.png` — the three paired comparisons.
- `reference_free_agreement.py`, `validate_geometry.py`, `report_reference_free.py` — reproducible CPU scoring, physical validation, and reporting. The server-resident `dockq_torch.py` comes from the existing pose-variance publication workflow.
- `geometry_pilot_verified.json`, `finished.json` — test and coverage receipts.

Server directory: `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue46-reference-free/`. Raw pair-level scores, chain mappings and atom policies are retained under `scores/`. Run `python reference_free_agreement.py --workers 48` on Alderaan with existing verified pose archives; run `python validate_geometry.py` and `python report_reference_free.py` to validate and regenerate results. Current GPU workloads do not need to be interrupted.

For the proposed adaptive experiment, the user confirmed separate probe-noise streams for each seed, reused across recycle checkpoints within that seed. Both arms should rank at four-decimal global iPTM precision and retain the raw score. The original baseline summaries are two-decimal, so their saved original poses and cached trunks require confidence-only replay for matched precision before the final comparison.
