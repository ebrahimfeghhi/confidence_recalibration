# Completed Train and available Val pose-to-pose DockQ audit

Completed on December 18, 2026 at 7:38 PM EST. The snapshot covers all 15 Train seeds and every available Val seed (10 or 11 per input). Test was excluded.

| Split | Inputs | Poses | Scored interfaces | Directional non-self comparisons | Scoring failures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2,135 | 960,750 | 6,784 | 1,370,707,200 | 0 |
| Val | 364 | 114,570 | 1,029 | 102,566,580 | 0 |
| Total | 2,499 | 1,075,320 | 7,813 | 1,473,273,780 | 0 |

All 2,499 compressed matrices were published (5.01 GB). The enriched master contains 3,713,070 rows and 3,377,820 verified matrix links. Its source snapshot SHA-256 is `9207f7427c7e5b2732236096e9d160e8d0637aeda79e699c1a0d057326be4a35`.

| Split | Linked scored rows | Explicit no-native-contact rows | Pending scored rows |
| --- | ---: | ---: | ---: |
| Train | 3,052,800 | 312,300 | 0 |
| Val | 325,020 | 22,950 | 0 |

**Server data location:** relative to the existing `fold_preflight` data root, `train_pose15/sabdab2_train_val_master_with_agreement.csv`. Matrix links are relative to that same root. See [README](README.md) for the row and matrix semantics and refresh procedure.

Verification included the exact previous 150-pose matrix comparison (0.0 maximum absolute difference), source chain-pair/native-DockQ/iPTM checks for every linked row, and independent recomputation of the symmetric agreement from 24 randomly sampled matrix links (12 per split). All 17 sampled no-native-contact rows had blank matrix links as expected.

The CPU-only scoring and master publication took about 89 minutes wall time. One transient CPU-rate sampling anomaly stopped the initial job; completed matrices were preserved and resumed with a 32-worker cap and stable two-second CPU measurement windows. Observed peak account RAM was 157.8 GB, minimum host-available RAM 692 GB, and minimum account quota headroom 138.9 GB. Completed archive cache advice allowed scoring to return to full worker admission. The BioEmu2 experiment remained active throughout.

Val requires a later refresh after its five remaining/four remaining seed bundles are folded. The existing Train matrices will be reused when their source hashes match.
