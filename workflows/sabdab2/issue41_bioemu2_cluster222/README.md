# Train-only BioEmu2 sampling, issue #41

## Cohort and protocol

The frozen cohort contains 222 distinct model inputs, one per merged Train group from issue #38. The representative maximizes the mean of the per-interface population standard deviations of ground-truth DockQ (equal interface weights, deterministic ascending input ID for exact ties). All original 15 seeds and their 30 poses are retained, including poses without interface contacts. This deliberately selects higher-variation training inputs. Val and Test are untouched.

Each of the 99,900 starting poses receives three independent direct 1 µs BioEmu2 predictions (299,700 endpoints, one propagation, 200 denoising steps, four trunk passes). The native persistent inference worker uses the optimized binary validated in issue #33, exact existing MSAs, a cached trunk per input, and newly written coordinates and centered conditioning for every start. The per-pose interface mask comprises Cα atoms corresponding to residues with any interchain heavy-atom contact strictly within 8 Å in the starting pose. Each iRMSD is independently aligned to that pose with its fixed mask. Empty masks and masks with fewer than three Cα atoms are recorded as undefined. No interface or prediction is removed based on its geometry or score.

## Files

- `select41.py`, `candidate_scores.csv`, `interface_variation.csv`: selection and all candidate scores from the frozen #38 Train index and original-pose scoring snapshot.
- `selection.json.gz`, `selection.sha256`: immutable original pose identifiers, chain mappings, DockQ/iPTM values and deterministic replica seeds. Verify the SHA256 after decompressing.
- `prepare41.py`, `manifest.json`, `manifest.sha256`: CPU preflight, archive checksums, chain/atom identity and MSA validation, individual fixed masks, exact storage budget and model binary/weights hashes.
- `run41.py`: GPU handoff, persistent inference, resumable coordinate writes, individual iRMSD and folding restoration; uses the existing issue #24 handoff implementation.
- `geometry41.py`: per-endpoint BioEmu2 high-quality all-atom physicality checks, including unknown protein residues supported by the model.
- `export41.py`: verify and reload any committed replica or original in PDB form with atom identities.
- `report41.py`: compact per-interface `features.csv.gz`, endpoint index `endpoints.csv.gz` and `coverage.json`.
- `health41.py`, `PROGRESS.md`, `health_latest.json`: independent 30-minute health reports and reproducible final publication.

## Storage and execution

All original pose archives and all model outputs are retained on Alderaan. The prepared input artifacts occupy 9.73 GB, the float32 endpoint arrays require 17.57 GB, and a conservative 10 GB overhead allowance leaves total additional storage at 27.58 GB. Preflight found 284.89 GB of quota headroom after preparation. Coordinates are stored at `extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue41-bioemu2-cluster222/results/<input_id>/displaced.npy`, indexed `[original_pose_index, replica, native_atom_index, xyz]` in Å, with SQLite commit records and immutable atom templates. Use the export tool to verify the digest before rescoring. The original structures contain terminal OXT atoms and, in seven inputs, an additional CG on an UNK residue that BioEmu2's native output atom schema does not represent. The complete original archives are retained and all native output atoms are saved. For 25 no-native-contact reference interfaces, ground-truth DockQ is undefined (11,250 rows); 627 other interfaces are scored. No pose was excluded, and 6,119 pose/interface starting masks are undefined (5,406 empty, 713 fewer than three Cα).

The launch requires the completed preflight manifest and user authorization. GPU 3, 4 and 7 folding workers pause at complete exports. The supervisor enforces account RAM/CPU and shared-host availability; a five-minute independent restoration watchdog and a 30-minute health publication timer remain armed until completion. Folding is restored and verified after any exit. The initial attempt saved three verified endpoints and safely restored folding after detecting unexpected confidence JSON sidecars. The resumed worker removes only its own transient sidecars after committing each endpoint and validates the previously committed coordinate digests.

Initial ETA 43–49 hours from earlier measured aggregate throughput. The user requested an early mixture of iPTM misses and successes, so `priority41.py` freezes the execution order in `priority_order.json` without changing cohort membership or any pose. Finish the three already-started inputs first. Next alternate the 50 inputs with at least one interface for which a pose above either DockQ threshold (0.23 or 0.49) exists but shipped iPTM selects below or at that threshold, and the 158 inputs with an acceptable pose and no such misses. Within each category order by token count, then input ID, to get useful completed comparisons sooner. The remaining 14 inputs have no acceptable pose and no miss at either threshold; they remain in the queue (one had already started). This ordering intentionally changes the early subset, so final cohort estimates must use all 222 inputs. The original pose and seed schedules are unchanged. Throughput depends on input size; early completed short inputs will make a raw rate extrapolation optimistic.

## Preliminary ranking results

See [the 49-input analysis](preliminary/49_inputs/README.md) and [the updated 79-input analysis](preliminary/79_inputs/README.md), including the fixed cohort, all percentile-blend weights, paired bootstrap intervals, per-interface and per-input metrics, and leave-one-input-out weight selection. Reproduce these analyses with `preliminary_ranking41.py`.
