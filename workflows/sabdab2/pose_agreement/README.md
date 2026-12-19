# Train and Val pose-to-pose DockQ cache (15-seed expansion)

CPU-only extension of the earlier five-seed pose-to-pose cache. It uses the completed score/pose archive manifest and the established `workflows/paper/dockq_torch.py` directional DockQ implementation. The earlier five-seed matrices are retained. Existing folding and BioEmu2 jobs run independently.

## Frozen scope

The initial snapshot contains 2,135 Train model inputs with 450 poses each (960,750) and 364 Val inputs: 185 with 300 and 179 with 330 completed poses (114,570). All 6,784 Train and 1,029 Val native-contact reference interfaces are represented. There are 1,370,707,200 Train and 102,566,580 Val directional non-self comparisons planned. Later Val seeds require only refreshing the snapshot and rebuilding changed input plans; already valid matrices with the identical source hash are reused. No Test records are included.

`prepare.py` captures the atomic published score master and verifies exact completed seed grids, all expected interfaces, finite labels, per-pose allowed chain maps and one-to-one model/reference mappings, including the equivalent-chain provenance requirement. One compact compressed plan per input records archive paths/member names and directional model pairs for each reference interface and pose. `score.py` extracts the exact archived members in temporary per-input directories, verifies local archive hashes, uses the verified chain-pair mapping per pose, and writes directional `[interface, reference_pose, model_pose]` matrices to compressed NPZ files with source hash, pose axes, native DockQ, shipped iPTM, atom policy and no-contact-reference flags. Identical model-pair schedules across reference interfaces reuse a matrix. Matrix publication is atomic and file contents are flushed before replacement. The strict layout verifier now normalizes atom order and rejects absent backbone coordinates; if a real layout mismatch is resolved by uniformly omitting terminal OXT, that interface's policy is explicitly recorded. The reference no-contact convention stores zero in an undefined reference row, with its flag retained.

## Organized analysis master

`link_master.py` produces `train_pose15/sabdab2_train_val_master_with_agreement.csv` from the frozen source-score snapshot. It retains all original score rows and columns, including noncontacting native interfaces. The added columns identify matrix status, relative matrix file, zero-based interface and pose indices, pool size, atom policy, and the per-pose mean directional scores as model and reference and their symmetric average. The latter excludes the diagonal and uses the source scorer's flagged zero-reference convention. A matrix is linked only when source hash, native DockQ, shipped iPTM and the pose-specific model pair match the source row. Unavailable matrix links are explicitly marked pending; nonnative rows carry their existing no-contact status. The folding publisher continues maintaining its generation master, and the enriched analysis master is atomically refreshed after the scoring pass. On a later refresh, existing valid matrices stay available until their expanded replacement is committed.

## Resource safeguards

The job runs in its own user systemd service, capped at 32 CPU cores after the resumed run, 45 GiB soft / 55 GiB hard memory, one numerical thread per worker. The initial admission limit is 24 workers, reduced further by a conservative 45 GB predicted working-memory envelope across admitted inputs. It rises to at most 32 only when measured account RAM and CPU permit. Resource checks stop the scoring job if total account memory reaches 170 GB, host available RAM falls below 200 GB, account CPU exceeds 64 cores or quota headroom drops below 115 GB. The GPU workflow has its own independent, higher account guard. Temporary pose files are removed per input. Completed archive reads and flushed matrix writes now release their cached pages using file-specific Linux advice. No GPU use or other job changes are required.

## Run and resume

Define `FOLD_ROOT` as the existing fold-preflight data root and `OUTPUT` as its `training_ready/pose-to-pose-dockq-15seeds` directory (with `plans`, `train`, `val`, `tmp`, `logs` subdirectories). Use the existing Protenix Python and ensure GPU devices remain hidden.

```bash
python prepare.py "$FOLD_ROOT" "$OUTPUT"
bash run.sh "$FOLD_ROOT" "$OUTPUT"
```

After Val catch-up completes, create a renewed immutable snapshot with `prepare.py ... --refresh` (the default scope remains seeds 500000–500014, even if later folding waves have begun) and rerun the same bounded service. Only changed plan hashes recompute. `progress.json`, `summary.json`, `logs/results.jsonl` and `master_link_summary.json` are written in the matrix output directory. The raw matrix artifacts and snapshots remain server-side, outside Git.

Initial runtime verification: the first completed 450-pose input (`msa_f96b9cbc049e50074ff97108`) reproduced every old 150 × 150 directional DockQ value exactly (maximum absolute difference 0.0) with matching pose axes, model maps and no-contact flags. A separate master-link test confirmed all 450 scored rows link to their exact matrix indices and 450 no-native-contact rows retain their explicit status.

[Completed audit and coverage report](RESULTS.md).
