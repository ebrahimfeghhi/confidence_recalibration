# BioEmu2 balanced cohort execution

Status: completed. Completed matched rounds: 50/50. Folding restored: **True**.

| Outcome | Group A rescue including first comparison | Group B retention |
|---|---:|---:|
| Success / evaluable | 28/49 (57.1%) | 30/47 (63.8%) |
| Eligible attempted | 49 | 47 |
| Zero-contact excluded | 2 | 3 |
| Planned completed | 51 | 50 |
| 95% Wilson interval | 43.3–70.0% | 49.5–76.0% |
| Reversal | 21 | 17 |
| Tie | 0 | 0 |
| Invalid | 0 | 0 |
| Geometry flagged | 20 | 24 |

Mean iRMSD uses each pose's own initial 8 Å interface Cα mask, held fixed and fitted to that pose’s own starting coordinates; averages exclude frame zero. Lower is favorable. Comparisons whose incorrect pose lacks any initial contacts are excluded; future such pairs are skipped before GPU initialization. One sequential 70-step trajectory per original pose. See `results.json` for replica-level and per-frame values, physicality, and strict sensitivities. `cumulative.csv` reports every completed matched round. Partial records after the last completed barrier are retained separately. The original comparison uses the first replica and is included only when evaluable. Matched-cohort rescue alone is 27/48 evaluable (48 eligible attempted). Both confidence interval definitions are in results.json. Earlier scoring and figures are superseded. The balanced cohort measures conditional rescue and retention rates.

Sampling wall time: 16.25 h. Observed resource peaks (bytes unless explicitly labeled): `{"account_ram_bytes": 156383039488, "account_cpu_cores": 43.52745657111189, "workspace_bytes": 14902738944, "output_bytes": 767582208, "min_host_available_ram_bytes": 682830458880, "max_gpu_used_mib": {"3": 41711, "4": 41703, "7": 13095}}`. Folding progress after restoration: `{"3": 1, "4": 1, "7": 1}`.

Final 70 ns frame only (secondary): rescue 24/49 (49.0%), retention 32/47 (68.1%). The same exclusion and pilot replica policies apply.

[Pose stability plot](bioemu2_scores.png) · [Cumulative rates](bioemu2_rates.png) · [Final-frame score plot](bioemu2_final_scores.png) · [Final-frame rates](bioemu2_final_rates.png)
