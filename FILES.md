# File guide

## Start here

| File | Purpose |
| --- | --- |
| [README.md](README.md) | Overview and links to the supported work |
| [FILES.md](FILES.md) | File inventory |
| [.gitattributes](.gitattributes) | Preserves the verified CSV bytes across checkouts |
| [.gitignore](.gitignore) | Keeps local caches, environments, and checkpoints out of Git |
| [archive/README.md](archive/README.md) | Links to the retired experiments in Git history |
| [results/README.md](results/README.md) | Score table schema, coverage, and checksum |
| [results/results459_chain_pair_iptm.csv](results/results459_chain_pair_iptm.csv) | Verified DockQ and shipped-head ipTM on the same model chains |
| [results/figure1.pdf](results/figure1.pdf) | Seed and pose scaling using the verified score table |
| [results/figure2.pdf](results/figure2.pdf) | Revised agreement analysis using the verified chains |
| [results/figure3.pdf](results/figure3.pdf) | Rebuilt comparison of poses under two blueprint contexts |
| [results/figure3_cases.csv](results/figure3_cases.csv) | Exact source and target cases with checked cross-agreement |
| [results/figure3_scores.csv](results/figure3_scores.csv) | Verified native and cross-blueprint scores for Figure 3 |
| [results/diag200_summary.csv](results/diag200_summary.csv) | Equal-blueprint averages for the four evaluated heads |
| [results/diag200_by_blueprint.csv](results/diag200_by_blueprint.csv) | Paired metrics for each blueprint and head |
| [results/diag200_paired_comparison.pdf](results/diag200_paired_comparison.pdf) | Paired diagnostic differences and bootstrap intervals |
| [results/diag1063_summary.csv](results/diag1063_summary.csv) | Equal-structure averages across the full training cohort |
| [results/diag1063_by_blueprint.csv](results/diag1063_by_blueprint.csv) | Matched measurements at each evaluated training seed |
| [results/diag1063_by_structure.csv](results/diag1063_by_structure.csv) | Per-structure means used in the paired analysis |
| [results/diag1063_paired_comparison.pdf](results/diag1063_paired_comparison.pdf) | Paired repeat-seed diagnostic and structure bootstrap intervals |

## Workflows

| File | Purpose |
| --- | --- |
| [workflows/README.md](workflows/README.md) | Commands, inputs, and outputs for the supported workflows |
| [workflows/SCORING.md](workflows/SCORING.md) | Chain mapping conventions and score table rebuild |
| [workflows/centred_pae_design.md](workflows/centred_pae_design.md) | Experimental design and the original matched-arm settings |
| [workflows/train.py](workflows/train.py) | Configures cropped PAE and within-seed ranking |
| [workflows/build_crop_pool_abag.py](workflows/build_crop_pool_abag.py) | Builds reproducible antibody–antigen crops |
| [workflows/diagnose.py](workflows/diagnose.py) | Runs and joins the fixed training evaluations |
| [workflows/diag200_forward.py](workflows/diag200_forward.py) | Scores one head on all poses and exports PAE and named ipTM cells |
| [workflows/recompute_results459_iptm.py](workflows/recompute_results459_iptm.py) | Reconciles the pose and score sources into one table |
| [workflows/repair_sequence_pairs.py](workflows/repair_sequence_pairs.py) | Audits chain identity and rescores contradicted pairs |
| [workflows/plot_diagnostics.py](workflows/plot_diagnostics.py) | Bootstraps and plots paired changes across the fixed blueprints |
| [workflows/render_paper.py](workflows/render_paper.py) | Renders the selected Paper V2 figures from checked inputs |

## Paper V2

| File under `workflows/paper/` | Purpose |
| --- | --- |
| [figure1.py](workflows/paper/figure1.py) | Plots seed versus pose scaling |
| [figure1_controlled.py](workflows/paper/figure1_controlled.py) | Implements the fixed 15-by-15 sampling comparison |
| [figure2.py](workflows/paper/figure2.py) | Plots the relationship between agreement, DockQ, and ipTM |
| [figure3.py](workflows/paper/figure3.py) | Plots cross-blueprint scores for pair-checked cases |
| [rebuild_figure3.py](workflows/paper/rebuild_figure3.py) | Selects verified cases and computes cross-agreement on CPU |
| [score_figure3.py](workflows/paper/score_figure3.py) | Scores matching model chain pairs under the alternative blueprint |
| [test_rebuild_figure3.py](workflows/paper/test_rebuild_figure3.py) | Checks directional agreement and exact target sibling attribution |
| [rebuild_figure2.py](workflows/paper/rebuild_figure2.py) | Rebuilds agreement where the verified chain pairs changed |
| [test_rebuild_figure2.py](workflows/paper/test_rebuild_figure2.py) | Checks pose identity, ordered chain pairs, and matrix reuse |
| [dockq_torch.py](workflows/paper/dockq_torch.py) | Computes directional pose-to-pose DockQ matrices |
| [pose_files.py](workflows/paper/pose_files.py) | Materializes the exact cached poses named by the paper grid |
| [iptm_vs_agreement.py](workflows/paper/iptm_vs_agreement.py) | Supplies the spline and clustered regression helpers |
| [iptm_by_agreement_and_quality.py](workflows/paper/iptm_by_agreement_and_quality.py) | Defines agreement and DockQ strata for Figure 2 |
| [iptm_variance_explained.py](workflows/paper/iptm_variance_explained.py) | Defines and computes Figure 2 variance panels |
| [paper_style.py](workflows/paper/paper_style.py) | Shares fonts, colors, and panel styling |
| [layout_check.py](workflows/paper/layout_check.py) | Checks figure text for collisions |

## Shared runtime and fixed inputs

| File | Purpose |
| --- | --- |
| [workflows/runtime/README.md](workflows/runtime/README.md) | Explains the shared runtime folders |
| [workflows/runtime/eval/ost_dockq.py](workflows/runtime/eval/ost_dockq.py) | Calls OpenStructure and reads the reference-to-model mapping |
| [workflows/runtime/protenix_local.patch](workflows/runtime/protenix_local.patch) | Records the Protenix changes included in the cached-label fingerprint |
| [workflows/manifests/diag200_plan.csv](workflows/manifests/diag200_plan.csv) | Original 200 matched blueprints, poses, and reference interfaces |
| [workflows/manifests/diag365_plan.csv](workflows/manifests/diag365_plan.csv) | One fixed blueprint per training structure with its poses and interfaces |
| [workflows/manifests/diag1063_plan.csv](workflows/manifests/diag1063_plan.csv) | Repeat-seed evaluation with 1,063 blueprints across 365 training structures |
| [workflows/manifests/asym_index_map.csv](workflows/manifests/asym_index_map.csv) | Model CIF chain names and corresponding asym indices |
| [workflows/manifests/centred_pae_train80.csv](workflows/manifests/centred_pae_train80.csv) | Original training structures and seed depths used by the epoch-10 heads |
| [workflows/manifests/centred_pae_train80_full_seeds.csv](workflows/manifests/centred_pae_train80_full_seeds.csv) | All 15 verified cached seeds per structure for new training runs |
| [workflows/manifests/cache_train_structures_extended.csv](workflows/manifests/cache_train_structures_extended.csv) | Manifest for crop regeneration |
| [workflows/runtime/training/prep/rna_seq_index_empty.json](workflows/runtime/training/prep/rna_seq_index_empty.json) | Empty RNA index required by the Protenix dataset loader |
| [workflows/runtime/shell_scripts/numa_rank_wrap.sh](workflows/runtime/shell_scripts/numa_rank_wrap.sh) | Optional CPU and memory binding per training rank |
| [workflows/runtime/run_logging/launch.py](workflows/runtime/run_logging/launch.py) | Records the run and launches its workers after preflight |
| [workflows/runtime/run_logging/cards_busy.py](workflows/runtime/run_logging/cards_busy.py) | Checks card occupancy while recognizing registered holders |
| [workflows/runtime/run_logging/crop_itm_rank.py](workflows/runtime/run_logging/crop_itm_rank.py) | Shared crop geometry and deterministic anchor sampling |
| [workflows/runtime/run_logging/dockq_poses_extra.py](workflows/runtime/run_logging/dockq_poses_extra.py) | Materializes extra coordinates on their original CIF template |
| [workflows/runtime/run_logging/label_index.py](workflows/runtime/run_logging/label_index.py) | Maps real sample IDs to label rows |
| [workflows/runtime/run_logging/pae_eval_loss.py](workflows/runtime/run_logging/pae_eval_loss.py) | Captures standard and centred PAE during evaluation |
| [workflows/runtime/run_logging/rescue_ost_mapping.py](workflows/runtime/run_logging/rescue_ost_mapping.py) | Supports explicit chain mapping for the cache resolver |
| [workflows/runtime/run_logging/test_within_seed_quality.py](workflows/runtime/run_logging/test_within_seed_quality.py) | Checks pose-pair attribution and the combined training gradient |
| [workflows/runtime/phases/phase_k_train.py](workflows/runtime/phases/phase_k_train.py) | Shared training engine for the active objectives |
| [workflows/runtime/phases/phase_k_eval.py](workflows/runtime/phases/phase_k_eval.py) | Shared pose-ID parsing, chain-pair resolution, and head evaluation |
| [workflows/runtime/phases/phase_k_alignment_preflight.py](workflows/runtime/phases/phase_k_alignment_preflight.py) | Verifies cached atom order against the dataset |
| [workflows/runtime/phases/phase_k_preflight_cover.py](workflows/runtime/phases/phase_k_preflight_cover.py) | Verifies what an alignment marker covers |
| [workflows/runtime/phases/phase_k_fingerprint_scan.py](workflows/runtime/phases/phase_k_fingerprint_scan.py) | Checks cached label inputs before training |
| [workflows/runtime/phases/centred_pae.py](workflows/runtime/phases/centred_pae.py) | Centred PAE loss and diagnostics |
| [workflows/runtime/phases/rank_loss.py](workflows/runtime/phases/rank_loss.py) | Within-seed DockQ coefficients and differentiable ipTM |
| [workflows/runtime/phases/epoch_plan.py](workflows/runtime/phases/epoch_plan.py) | Reproducible optimizer-step and epoch packing |
| [workflows/runtime/phases/lr_schedule.py](workflows/runtime/phases/lr_schedule.py) | Learning-rate and warmup schedules |
| [workflows/runtime/phases/lean_readouts.py](workflows/runtime/phases/lean_readouts.py) | Restricts confidence work to the active readouts |
| [workflows/runtime/phases/tm_centered_loss.py](workflows/runtime/phases/tm_centered_loss.py) | Supplies pair token normalization used by the ranking path |
| [workflows/runtime/phases/pae_row_weight.py](workflows/runtime/phases/pae_row_weight.py) | Shared PAE masking and row-weight helpers |
| [workflows/runtime/phases/pose_axes.py](workflows/runtime/phases/pose_axes.py) | Normalizes pose configuration and checkpoint metadata |
| [workflows/runtime/phases/copy_resolver.py](workflows/runtime/phases/copy_resolver.py) | Resolves equivalent chain copies for pose-specific PAE labels |
| [workflows/runtime/phases/phase_j_build_cache.py](workflows/runtime/phases/phase_j_build_cache.py) | Builds and validates pose and label caches |
| [workflows/runtime/phases/phase_j_dataset.py](workflows/runtime/phases/phase_j_dataset.py) | Builds the Protenix dataset configuration |
| [workflows/runtime/phases/phase_j_fill_scores.py](workflows/runtime/phases/phase_j_fill_scores.py) | Supplies sequence, CIF subset, and DockQ helpers |
| [workflows/runtime/phases/phase_j_job_cifs.py](workflows/runtime/phases/phase_j_job_cifs.py) | Records the reference CIF builder used by the label fingerprint |
| [workflows/runtime/phases/phase_j_replay.py](workflows/runtime/phases/phase_j_replay.py) | Replays cached poses for the loss-parity gate |
| [workflows/runtime/phases/phase_j_rescore_cache.py](workflows/runtime/phases/phase_j_rescore_cache.py) | Reads cached trunk features and scores the pairwise ipTM matrix |
