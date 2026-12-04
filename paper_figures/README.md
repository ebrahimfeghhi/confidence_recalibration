# Figure index

Every figure this project generates is written here, by the script named beside it.
`paper_writing/figures/figure-N.png` are byte-identical copies of the ones marked in the
**In the paper** column -- the manuscript references them by relative path, so the copy
exists for the manuscript's sake and this folder stays the single source.

Regenerate any row by running its script; they take their inputs as flags and write both
the png and a csv of the values behind it.

| Figure | In the paper | Script | What it shows | Last built |
|---|---|---|---|---|
| `afilter_within_trunk_resolution.png` | — | `afilter_within_trunk_resolution.py` | Do physics features resolve pose quality within one trunk, where both scorers fail? | 2026-11-30 |
| `deeprank_pose_gains_by_seed.png` | — | `deeprank_pose_gains_by_seed.py` | Within-draw changes in DeepRank-selected quality as poses are added to fixed seeds. | 2026-11-30 |
| `deeprank_seed_scaling.png` | — | `deeprank_seed_scaling.py` | Draw the single-pose, DeepRank-selected curves from the Figure 2 results. | 2026-11-29 |
| `fig5_oldcohort_fixedscores.png` | — | `—` | — | 2026-12-01 |
| `figure1.png` | figure-1.png | `figure1.py` | Generate Figure 1 from extra_training/training/fold/abag_all_results.csv. | 2026-11-28 |
| `figure2.png` | figure-2.png | `figure2.py` | Four absolute quality curves, with the 15-pose minus 1-pose gaps at 15 seeds. | 2026-11-30 |
| `figure2_ab.png` | — | `figure2_ab.py` | Manuscript Figure 2: seed scaling (A) above ipTM pose gains by seed count (B). | 2026-11-30 |
| `figure2_deeprank_15poses.png` | — | `figure2.py` | Four absolute quality curves, with the 15-pose minus 1-pose gaps at 15 seeds. | 2026-11-29 |
| `figure2_deeprank_curves.png` | — | `figure2_deeprank_curves.py` | Reproduce the Figure 2 comparisons using saved DeepRank-Ab scores. | 2026-11-28 |
| `figure2_iptm_15poses.png` | — | `figure2_iptm_15poses.py` | Protenix seed and pose scaling on complete SAbDab2 interfaces. | 2026-11-29 |
| `figure2_iptm_paired15.png` | — | `figure2_iptm_paired15.py` | Figure 2B: the paired gain from fifteen versus one pose at each seed count. | 2026-11-29 |
| `figure2_pinned_noise.png` | — | `figure2_pinned_noise.py` | Seed scaling with the diffusion noise pinned, against the same curve with it free. | 2026-12-01 |
| `figure2_seed_curves.png` | — | `figure2_seed_curves.py` | Plot SAbDab2 oracle and selected quality at 1–15 seeds, using 1 or 10 poses per seed. | 2026-11-28 |
| `figure2ab_deeprank_preview.png` | — | `figure2.py` | Four absolute quality curves, with the 15-pose minus 1-pose gaps at 15 seeds. | 2026-11-29 |
| `figure2ab_iptm_preview.png` | — | `figure2.py` | Four absolute quality curves, with the 15-pose minus 1-pose gaps at 15 seeds. | 2026-11-29 |
| `figure3.png` | figure-3.png | `figure3.py` | Assemble manuscript Figure 3. Source-chart sampling notes appear in the caption. | 2026-11-29 |
| `figure3a_pose_overlay.png` | — | `figure3a_pose_overlay.py` | Four absolute quality curves, with the 15-pose minus 1-pose gaps at 15 seeds. | 2026-11-29 |
| `figure4.png` | figure-4.png | `figure4.py` | Reproduce Figure 4 from the accompanying per-pose SAbDab2 input table. | 2026-11-29 |
| `foldbench_oracle_selected.png` | — | `—` | — | 2026-11-28 |
| `interface_heterogeneity_selector_gap_ceiling.png` | — | `interface_heterogeneity_selector_gap.py` | Does the selector gap between trunk and diffusion diversity live in different interfaces? | 2026-12-01 |
| `interface_heterogeneity_selector_gap_quartiles.png` | — | `interface_heterogeneity_selector_gap.py` | Does the selector gap between trunk and diffusion diversity live in different interfaces? | 2026-12-01 |
| `interface_set_diversity_scaling.png` | — | `interface_set_diversity_scaling.py` | Does seed scaling explore more distinct epitopes than diffusion scaling? | 2026-12-01 |
| `interface_vdw_histogram.png` | — | `interface_vdw_histogram.py` | Overlay pooled mean energies from the matched 15-seed interface comparison. | 2026-11-29 |
| `iptm_pose_distance_ablation.png` | — | `iptm_pose_distance_ablation.py` | Paired Protenix seed scaling with and without the two pose-distance inputs. | 2026-11-29 |
| `iptm_pose_gains_by_seed.png` | — | `iptm_pose_gains_by_seed.py` | Within-draw changes in ipTM-selected quality as poses are added to fixed seeds. | 2026-11-30 |
| `iptm_sensitivity_within_vs_across_seed.png` | — | `—` | — | 2026-11-30 |
| `mean_candidate_dockq.png` | — | `mean_candidate_dockq.py` | Mean ground-truth DockQ of all candidates in the Protenix Figure 2 draws. | 2026-11-29 |
| `one_seed_pose_scaling.png` | — | `one_seed_pose_scaling.py` | At ONE seed, how much of the diffusion-scaling oracle gain does each selector actually take? | 2026-11-30 |
| `oracle_agreement_curves.png` | — | `oracle_agreement_curves.py` | Figure 2 draws with trunk agreement read from the DockQ-winning pose. | 2026-11-28 |
| `pxm_oracle_selected.png` | — | `—` | — | 2026-11-28 |
| `sabdab_oracle_selected.png` | — | `—` | — | 2026-11-28 |
| `score_sensitivity_iptm_deeprank.png` | figure-6.png | `—` | — | 2026-12-01 |
| `score_sensitivity_within_vs_across_seed.png` | — | `score_sensitivity_within_vs_across_seed.py` | Does a scorer move as much within a seed as across seeds, for the same change in DockQ? | 2026-11-30 |
| `spatial_resolution_full.png` | — | `—` | — | 2026-11-30 |
| `spatial_resolution_within_vs_across_seed.png` | — | `spatial_resolution_within_vs_across_seed.py` | Is the within-trunk failure a RESOLUTION failure? Two read-outs that are not summaries. | 2026-11-30 |
| `trunk_vs_diffusion_selectability.png` | figure-5.png | `trunk_vs_diffusion_selectability.py` | At matched oracle gain, how much of it does each selector actually take? | 2026-12-01 |
| `trunk_vs_diffusion_selectability_deeprank.png` | — | `trunk_vs_diffusion_selectability.py` | At matched oracle gain, how much of it does each selector actually take? | 2026-11-30 |
| `within_seed_variance_shares.png` | — | `within_seed_variance_shares.py` | Within-seed shares of population variance on balanced, paired 15 x 15 pose pools. | 2026-11-29 |
| `worst_candidate_dockq.png` | — | `worst_candidate_dockq.py` | Lowest ground-truth DockQ per interface in the Protenix Figure 2 draws. | 2026-11-29 |
