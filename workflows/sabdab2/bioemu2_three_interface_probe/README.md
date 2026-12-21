# BioEmu2 direct reranking on three selected iPTM failures

We selected three distinct Train interfaces where the top shipped iPTM pose had DockQ below 0.23 and the best pose in the available 18-seed × 30-pose pool had DockQ above 0.93. Each experiment includes the top-iPTM pose, the highest-DockQ pose and ten uniformly sampled additional poses (without replacement) from the remaining 538 candidates. All 36 selected poses had interface contacts. The fixed random seed is 20261220. No random pose needed exclusion.

BioEmu2 uses three independent direct 1 μs propagations per pose, with 200 denoising steps and persistent native inference/trunk caching. The fixed interface comprises the exact scored predicted chain pair. Residues are selected from any interchain heavy-atom distance below 8 Å in the starting pose; the corresponding Cα atoms are jointly superposed on the original pose for iRMSD. Average the three endpoint iRMSDs per pose and rank by increasing mean iRMSD. All 108 predictions completed in 55 seconds of GPU execution across GPUs 3, 4 and 7; folding was restored and verified.

| Interface | Shipped selected DockQ | BioEmu2 selected DockQ | Oracle DockQ | Shipped oracle rank | BioEmu2 oracle rank |
|---|---:|---:|---:|---:|---:|
| 1MLC C–F | 0.009 | 0.953 | 0.953 | 9 | 1 |
| 1JHL A–C | 0.012 | 0.941 | 0.941 | 12 | 1 |
| 2P43 A–B | 0.021 | 0.148 | 0.935 | 11 | 5 |

![Simplified selection and oracle rank comparison](summary.png)

This is an exploratory stress test deliberately selected for large iPTM failures, with only 12 candidates per complex. It does not estimate performance over all training interfaces or the entire 540-pose pool. Full-pool rankings and unbiased validation remain separate questions.

## Reproduction

- `selected_interfaces.csv` contains the verified full-pool selection and oracle records for the three interfaces.
- `manifest.json` freezes all 36 poses, exact input archive members, scores, coordinate hashes, chain mappings and RNG settings.
- `prepare.py` builds the CPU input cache on Alderaan from the frozen master-score snapshot parameters and archived structures, validating all pose/chain identities.
- `probe.py` runs only under explicit GPU authorization, reusing the existing AutoHMD direct benchmark's persistent native and folding-handoff helpers.
- `endpoint_records.json.gz` contains all 108 individual iRMSD outcomes with replica seeds and coordinate hashes.
- `analyze.py` and `plot_summary.py` reproduce the figures and rankings; run `python analyze.py . analysis`, then `python plot_summary.py analysis/per_pose.csv summary.png`.
- `analysis/per_pose.csv` contains all scores and ranks, `analysis/per_interface.csv` contains the summary, and `analysis/ranking_comparison.png` shows the complete rank profiles.
