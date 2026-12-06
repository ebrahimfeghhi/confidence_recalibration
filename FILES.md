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

## Workflows

| File | Purpose |
| --- | --- |
| [workflows/README.md](workflows/README.md) | Commands, inputs, and outputs for the supported workflows |
| [workflows/SCORING.md](workflows/SCORING.md) | Chain mapping conventions and score table rebuild |
| [workflows/centred_pae_design.md](workflows/centred_pae_design.md) | Experimental design and the original matched-arm settings |
| [workflows/train.py](workflows/train.py) | Configures cropped PAE and within-seed ranking |
| [workflows/build_crop_pool_abag.py](workflows/build_crop_pool_abag.py) | Builds reproducible antibody–antigen crops |
| [workflows/diagnose.py](workflows/diagnose.py) | Runs and joins the fixed 200-blueprint evaluation |
| [workflows/diag200_forward.py](workflows/diag200_forward.py) | Scores one head on all poses and exports PAE and named ipTM cells |
| [workflows/recompute_results459_iptm.py](workflows/recompute_results459_iptm.py) | Reconciles the pose and score sources into one table |
| [workflows/repair_sequence_pairs.py](workflows/repair_sequence_pairs.py) | Audits chain identity and rescores contradicted pairs |
| [workflows/render_paper.py](workflows/render_paper.py) | Renders the selected Paper V2 figures from checked inputs |

## Paper V2

| File under `workflows/paper/` | Purpose |
| --- | --- |
| [figure1.py](workflows/paper/figure1.py) | Plots seed versus pose scaling |
| [figure1_controlled.py](workflows/paper/figure1_controlled.py) | Implements the fixed 15-by-15 sampling comparison |
| [figure2.py](workflows/paper/figure2.py) | Plots the relationship between agreement, DockQ, and ipTM |
| [figure3.py](workflows/paper/figure3.py) | Plots cross-blueprint scores for pair-checked cases |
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
| [eval/ost_dockq.py](eval/ost_dockq.py) | Calls OpenStructure and reads the reference-to-model mapping |
| [run_model/protenix_local.patch](run_model/protenix_local.patch) | Records the Protenix changes included in the cached-label fingerprint |
| [extra_training/analysis/diag200/plan_diag200.csv](extra_training/analysis/diag200/plan_diag200.csv) | Fixed evaluation blueprints, poses, and reference interfaces |
| [extra_training/analysis/asym_index_map.csv](extra_training/analysis/asym_index_map.csv) | Model CIF chain names and corresponding asym indices |
| [extra_training/train_val_splits/centred_pae_train80.csv](extra_training/train_val_splits/centred_pae_train80.csv) | Frozen training structures and seed depths |
| [extra_training/train_val_splits/cache_train_structures_extended.csv](extra_training/train_val_splits/cache_train_structures_extended.csv) | Manifest for crop regeneration |
| [extra_training/training/prep/rna_seq_index_empty.json](extra_training/training/prep/rna_seq_index_empty.json) | Empty RNA index required by the Protenix dataset loader |
| [extra_training/shell_scripts/numa_rank_wrap.sh](extra_training/shell_scripts/numa_rank_wrap.sh) | Optional CPU and memory binding per training rank |
| [extra_training/run_logging/launch.py](extra_training/run_logging/launch.py) | Records the run and launches its workers after preflight |
| [extra_training/run_logging/cards_busy.py](extra_training/run_logging/cards_busy.py) | Checks card occupancy while recognizing registered holders |
| [extra_training/run_logging/crop_itm_rank.py](extra_training/run_logging/crop_itm_rank.py) | Shared crop geometry and deterministic anchor sampling |
| [extra_training/run_logging/dockq_poses_extra.py](extra_training/run_logging/dockq_poses_extra.py) | Materializes extra coordinates on their original CIF template |
| [extra_training/run_logging/label_index.py](extra_training/run_logging/label_index.py) | Maps real sample IDs to label rows |
| [extra_training/run_logging/pae_eval_loss.py](extra_training/run_logging/pae_eval_loss.py) | Captures standard and centred PAE during evaluation |
| [extra_training/run_logging/rescue_ost_mapping.py](extra_training/run_logging/rescue_ost_mapping.py) | Supports explicit chain mapping for the cache resolver |
| [extra_training/run_logging/test_within_seed_quality.py](extra_training/run_logging/test_within_seed_quality.py) | Checks pose-pair attribution and the combined training gradient |
| [extra_training/phases/phase_k_train.py](extra_training/phases/phase_k_train.py) | Shared training engine for the active objectives |
| [extra_training/phases/phase_k_eval.py](extra_training/phases/phase_k_eval.py) | Shared pose-ID parsing, chain-pair resolution, and head evaluation |
| [extra_training/phases/phase_k_alignment_preflight.py](extra_training/phases/phase_k_alignment_preflight.py) | Verifies cached atom order against the dataset |
| [extra_training/phases/phase_k_preflight_cover.py](extra_training/phases/phase_k_preflight_cover.py) | Verifies what an alignment marker covers |
| [extra_training/phases/phase_k_fingerprint_scan.py](extra_training/phases/phase_k_fingerprint_scan.py) | Checks cached label inputs before training |
| [extra_training/phases/centred_pae.py](extra_training/phases/centred_pae.py) | Centred PAE loss and diagnostics |
| [extra_training/phases/rank_loss.py](extra_training/phases/rank_loss.py) | Within-seed DockQ coefficients and differentiable ipTM |
| [extra_training/phases/epoch_plan.py](extra_training/phases/epoch_plan.py) | Reproducible optimizer-step and epoch packing |
| [extra_training/phases/lr_schedule.py](extra_training/phases/lr_schedule.py) | Learning-rate and warmup schedules |
| [extra_training/phases/lean_readouts.py](extra_training/phases/lean_readouts.py) | Restricts confidence work to the active readouts |
| [extra_training/phases/tm_centered_loss.py](extra_training/phases/tm_centered_loss.py) | Supplies pair token normalization used by the ranking path |
| [extra_training/phases/pae_row_weight.py](extra_training/phases/pae_row_weight.py) | Shared PAE masking and row-weight helpers |
| [extra_training/phases/pose_axes.py](extra_training/phases/pose_axes.py) | Normalizes pose configuration and checkpoint metadata |
| [extra_training/phases/copy_resolver.py](extra_training/phases/copy_resolver.py) | Resolves equivalent chain copies for pose-specific PAE labels |
| [extra_training/phases/phase_j_build_cache.py](extra_training/phases/phase_j_build_cache.py) | Builds and validates pose and label caches |
| [extra_training/phases/phase_j_dataset.py](extra_training/phases/phase_j_dataset.py) | Builds the Protenix dataset configuration |
| [extra_training/phases/phase_j_fill_scores.py](extra_training/phases/phase_j_fill_scores.py) | Supplies sequence, CIF subset, and DockQ helpers |
| [extra_training/phases/phase_j_job_cifs.py](extra_training/phases/phase_j_job_cifs.py) | Records the reference CIF builder used by the label fingerprint |
| [extra_training/phases/phase_j_replay.py](extra_training/phases/phase_j_replay.py) | Replays cached poses for the loss-parity gate |
| [extra_training/phases/phase_j_rescore_cache.py](extra_training/phases/phase_j_rescore_cache.py) | Reads cached trunk features and scores the pairwise ipTM matrix |
