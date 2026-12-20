# SAbDab2 Train and Val experiments

This is the starting point for all experiments on the SAbDab2 v0.3.0 Train and Val split. Original frozen inputs: 2,135 Train and 364 Val (363 scoreable), after identical model inputs were consolidated. Confidence fine-tuning used five seeds × 30 poses, and later pose-ranking analyses used the expanded 15 × 30 bank. Each report retains its exact denominator and aggregation. Official Test was not used for these experiments.

## Confidence-head fine-tuning

[All confidence training runs, checkpoint metrics, losses and figures](confidence_finetuning/README.md) — baseline and full-head PAE, cropping, restricted readouts and transitions, held-out seed, DockQ percentile, LoRA, lower LR, and the half-epoch all-objectives experiment.

[Parameter movement audit](confidence_finetuning/weight_movement/README.md) · [Matched crop-context analysis](confidence_finetuning/crop_context/README.md) · [Initial matched uncropped PAE checkpoints](confidence_finetuning/01-pytorch-crop256-pose-readout/matched_pae_check/README.md).

Code snapshots and run specs: [main workflows](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/main/workflows/sabdab2/) · [DockQ percentile training](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/main/workflows/sabdab2/dockq_percentile) · [Triangle LoRA](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/triangle-lora/workflows/sabdab2/triangle_lora) · [Matched full-head lower-LR recipe](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/full-head-adam-lr1e4/workflows/sabdab2/triangle_lora) · [Queued extension](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/full-head-adam-epochs4/workflows/sabdab2/triangle_lora) · [All confidence losses](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/all-confidence-lr1e4/workflows/sabdab2/all_confidence)

## Data, scoring and pose-ranking experiments

| Experiment | Status | Issue | Results and implementation |
|---|---|---|---|
| Ground-truth iTM, mean/max/median | Completed | — | [Main report](../../workflows/sabdab2/ground_truth_itm/RESULTS.md) |
| Antigen similarity versus fine-tuning transfer | Completed | [# 20](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/20) | [Report](issue_reports/issue20-7750006986.md) · [Figure](antigen_similarity/paired_gains.png) |
| Geometric seed-aware percentile reranking | Completed | [# 21](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/21) | [Report](issue_reports/issue21-7753569395.md) · [Scorecard and figures](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/results/issue21-geometry-rank/results/issue21-geometry-rank) · [Implementation](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/geometry-pose-ranker/workflows/sabdab2/pose_rank) |
| Physics features and fallback audit | Cache completed; fit paused | [# 22](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/22) | [Report](issue_reports/issue22-7780702358.md) · [Code/schema](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/physics-iptm-v1/workflows/sabdab2/physics_rank) |
| Pose-to-pose DockQ agreement, Train/Val | Completed | — | [Report and data tables](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/train-val-pose-agreement/workflows/sabdab2/pose_agreement) |
| Train 15 × 30 shortlist scaling | Completed | [# 26](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/26) | [Report](issue_reports/issue26-7855617491.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/sabdab2-train-shortlists/workflows/sabdab2/train_shortlists) |
| Contact filter / contact-count baseline | Completed | [# 27](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/27) | [Report](issue_reports/issue27-7859754069.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/train-contact-filter-sweep/workflows/sabdab2/contact_filter_sweep) |
| Greedy diversity and threshold sweep | Completed | [# 28](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/28) | [Report](issue_reports/issue28-7860083178.md) · [Threshold results](issue_reports/issue28-7860222337.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/train-diversity-shortlists/workflows/sabdab2/diversity_shortlists) |
| Train-only static/structural agreement features | Completed | [# 34](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/34) | [Report](issue_reports/issue34-7880254429.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/issue34-full-train/workflows/sabdab2/issue34_full_train) |
| 50-complex pilot agreement features | Completed | [# 34](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/34) | [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/issue34-pilot-agreement/workflows/sabdab2/issue34_pilot_agreement) |
| 51-value neighborhood HGB ranking | Completed | [# 34](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/34) | [Report](issue_reports/issue34-7880717036.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/issue34-neighborhood-51/workflows/sabdab2/issue34_neighborhood) |
| Native pose-distance residual 100-step fit | Completed | [# 36](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/36) | [Report](issue_reports/issue36-7881208424.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/issue36-pose-distance-pilot/workflows/sabdab2/issue36_pose_distance_pilot) |
| Full Train sparse geometry cache | Completed | [# 36](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/36) | [Report](issue_reports/issue36-7881324355.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/analysis/issue36-full-geometry/workflows/sabdab2/issue36_full_geometry) |
| Uniform-family residual model, 50 epochs | Completed | [# 38](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/38) | [Report](issue_reports/issue38-7881860998.md) · [Rank backfill](issue_reports/issue38-7881991633.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue38-uniform-family/workflows/sabdab2/issue38_uniform_family) |
| Residual reranker sweep (96 feasible configurations) | Stopped after 24 complete screens; partial results | [# 39](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/39) | [Report](issue_reports/issue39-7883503243.md) · [Leaderboard and all completed metrics](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue39-overnight/workflows/sabdab2/issue39_overnight) |

## Molecular dynamics and BioEmu2

| Experiment | Status | Issue | Results and implementation |
|---|---|---|---|
| AutoHMD matched acceptable/incorrect comparison | Completed | [# 23](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/23) | [Report](issue_reports/issue23-7840883304.md) · [Raw metric summary](autohmd/comparison_metrics.json) |
| BioEmu2 matched-pose pilot | Completed | [# 24](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/24) | [Report](issue_reports/issue24-7845789707.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/bioemu2-matched-pose/workflows/sabdab2/bioemu2_pilot) |
| Balanced 50-round paired trajectory discrimination | Completed | [# 25](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/25) | [Report](issue_reports/issue25-7865116683.md) · [Final results and figures](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/bioemu2-balanced-cohort/workflows/sabdab2/bioemu2_cohort/results) |
| Native direct BioEmu2 throughput, three inputs | Completed | [# 31](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/31) | [Report](issue_reports/issue31-7873633150.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/bioemu2-native-trunk-cache32/workflows/sabdab2/bioemu2_native_benchmark) |
| Warm native trunk cache, 90 endpoints | Completed | [# 32](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/32) | [Report](issue_reports/issue32-7873866711.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/bioemu2-native-trunk-cache32/workflows/sabdab2/bioemu2_native_benchmark) |
| 50 clusters × 450 direct endpoints | Completed | [# 33](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/33) | [Report](issue_reports/issue33-7878696264.md) · [Displacement metrics](issue_reports/issue33-7879078014.md) · [Code and result files](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/bioemu2-native-pilot33/workflows/sabdab2/bioemu2_pilot33) |
| Adaptive horizons, sequential trajectories, replica sensitivity | Running; update automatically | [# 40](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/40) | [Live report, code and final results](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/issue40-adaptive-bioemu2/workflows/sabdab2/issue40_adaptive_bioemu2) |

## Dataset generation and evaluation protocol

[Dataset preparation and split definitions](../../workflows/sabdab2/README.md) · [Pose expansion with inline chain-matched DockQ/iPTM](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/experiment/pose30-train-val/workflows/sabdab2/generation/pose_waves) · [Corrected pose-mapped crop audit](../../workflows/sabdab2/dockq_percentile/analysis/crop_contact_loss/README.md). Large coordinate and trunk caches stay on Alderaan; the master CSV remains there. This catalog preserves experiment-level quantitative outcomes and reproducible code locations.

## Queued or withdrawn work

The following issue specifications are recorded for completeness. No completed result was located for the proposed runs in this list.

| Issue | Status |
|---|---|
| [#17 True-PAE oracle follow-up](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/17) | Proposed diagnostic; no separate completed result located |
| [#19 Pre/post-cutoff study](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/19) | Proposed analysis; no completed result located |
| [#29 Full-bank BioEmu2](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/29) | On hold; manifest preparation only |
| [#30 Train redundancy selection](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/30) | Revised CPU-only selection plan; no complete result located |
| [#35 Residual experiment](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/35) | Withdrawn |
| [#37 Residual training](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/37) | Withdrawn; superseded by authorized #38 |

## Reading the archive

Completed reports, compact data tables and final figures remain in their dedicated Git branches linked above. Selected final issue reports are additionally mirrored in [issue_reports](issue_reports/) so the results are discoverable directly from main. The confidence fine-tuning directory consolidates previously server-only checkpoint JSONs and training curves. Negative and partial runs are included. No raw megabyte-scale pose predictions or trainable checkpoints are committed here.
