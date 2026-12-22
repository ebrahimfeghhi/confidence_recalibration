# Original 15-seed global iPTM recovery

[Issue #45](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/45). CPU audit completed 22 December 2026. The original Train and Val inventory contains 2,499 distinct model inputs, 15 seeds per input and 30 poses per seed, totaling 1,124,550 unique poses. All 2,499 inputs retain all 150 verified global iPTM values for seeds 500000–500004. One Val input has no native antibody–antigen contacts.

## Coverage

| Split | Expected poses | Recovered global iPTM | Missing | Complete 30-pose seeds | Partial 5-pose seeds | Empty seeds |
|---|---:|---:|---:|---:|---:|---:|
| Train | 960,750 | 327,490 | 633,260 | 10,675 | 1,448 | 19,902 |
| Val | 163,800 | 54,600 | 109,200 | 1,820 | 0 | 3,640 |
| Total | 1,124,550 | 382,090 | 742,460 | 12,495 | 1,448 | 23,542 |

Of 382,090 recovered poses, 374,850 are original CUDA summary scalars and 7,240 are original PyTorch summary scalars for the first five samples of imported older seeds. Every archive was checked against its frozen plan and SHA-256. The PyTorch source coordinates were compared exactly with the renamed imported archive coordinates, and sample IDs were resolved using the explicit original archive member names. The native `iptm` scalar is retained at the precision available in the saved original summary. Confidence extraction uses input/sample identity and model-chain inventory. No DockQ score is used to derive confidence.

The 706,260 missing CUDA poses are from later pose-only archives. The original export wrote full summary confidence while folding, but the final archives retained only the CIF coordinates. Neither the full confidence output nor the matching trunk was retained. The remaining 36,200 missing PyTorch poses are diffusion-bank samples, for which the generation script saved coordinates and interface-specific confidence values only. The independently verified Naboo receipt inventory identifies original trunk archives for 25,675 of these PyTorch poses (1,027 seeds); the other 10,525 poses have no corresponding exact trunk found in the checked local directories or Naboo receipts. No values were estimated from chain-pair iPTM, ranking score, or DockQ.

The **primary master** is the balanced first-five-seed dataset: 374,850 unique poses and 1,286,550 evaluation interface rows. The separate **with-partial** master includes all 382,090 recovered poses and 1,317,110 evaluation interface rows, including 116,605 non-native-contact rows. The independent verifier streams the frozen source and both new CSVs and checks every retained original field, exact DockQ text and all scores against the provenance ledger. Both new CSVs contain only a `global_iptm` score column. The historical master and its dated archive retain their original interface-specific `iptm` column, explicitly identified as chain-pair iPTM in `master_csv_contract.json`. A separate missing-DockQ report includes the 343,800 original interface rows marked `no_native_contact`. Val input `msa_d44a53b6aa180a7b5129bb62` has no scorable native antibody–antigen interface for its 450 poses, including the 150 poses with recovered global iPTM.

## Server files and checksums

The original master remains at `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/train_pose15/sabdab2_train_val_master.csv`.

The frozen archive is `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/train_pose15/sabdab2_train_val_master.archive-20261222T210211Z.csv` (SHA-256 `1884be385669da35352660d0c6eff6e2fb32986a646334d98c6051480ac47163`). The primary master is `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/train_pose15/sabdab2_train_val_master_global_iptm.csv`. The separate extended master is `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/train_pose15/sabdab2_train_val_master_global_iptm_with_partial.csv`. `summary.json` records both SHA-256 checksums.

Full pose-level coverage, provenance, and no-native-contact reports are kept on Alderaan under `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue45-global-iptm/`. `summary.json` lists each absolute path and checksum. The large CSV files remain on the server.

## Reproduction

On Alderaan, run `python recover45.py --workers 12` to archive the source, check the original inventory, recover scores and save the resumable SQLite ledger. `python recover45.py --workers 8 --repair` re-examines archive-verification failures and residual summary candidates. On Naboo, run `python inventory_naboo.py > naboo_trunk_inventory.json` and transfer the resulting receipt index into the issue directory on Alderaan. Run `python publish45.py` and `python verify45.py` to atomically publish both masters and independently verify rows. Both scripts require only CPU. The source plan and archive digest records are the original 15-seed agreement-cache plans. `per_seed_coverage.csv` and `per_input_coverage.csv` contain the exact coverage counts, and `independent_verification.json` records the independent join check.

## Remaining recovery options and cost

No additional GPU computations were launched. For the 23,542 CUDA pose-only seed bundles, the measured recycling/confidence benchmark at each input's token count estimates 66.4 GPU hours of trunk computation plus 15.3 GPU hours of confidence computation, or 27.2 hours of ideal kernel time across three GPUs. Real end-to-end execution is estimated at 35–60 hours on three GPUs. The original logged full folds (23,533 bundles) consumed 74.7 hours on three GPUs, including diffusion. The original exact CUDA trunk is unavailable, so regenerated trunks need a fidelity pilot before any replay can be described as recovering the original confidence.

The 1,027 receipt-matched PyTorch seed trunks represent 329 GB uncompressed. They can be restored in chunks from Naboo after approval. A native CUDA confidence-only timing proxy for those sizes gives 0.75 GPU hours, but the actual original PyTorch implementation and transfer need a timing pilot. A provisional estimate is 2–4 GPU hours plus data transfer and setup. The remaining 421 imported seed trunks (10,525 poses) require further backup discovery or a separately approved trunk reconstruction study. The exact original global iPTM is currently unavailable for those cases.
