# BioEmu2 versus AutoHMD on identical docking poses

## Data

The benchmark contains the same 30 published docking complexes, with one high-quality and one incorrect pose per complex. The primary cohort is the intersection of all four docking quality tiers in the published archives. We downloaded and checksum-verified only starting PDB archives initially. The high-quality archive has 32 poses and the incorrect archive has 34; the six extra poses are retained separately. All 60 primary structures contain heavy antibody chain H, light chain L, and antigen chain B, with identical sequence and residue correspondence between paired poses.

Sources: [AutoHMD paper](https://doi.org/10.1093/bioinformatics/btag757), [high-quality and incorrect](https://zenodo.org/records/20707612), [medium](https://zenodo.org/records/22750139), [acceptable and Boltz-2](https://zenodo.org/records/20722229), [published AutoHMD code](https://github.com/SFBBGroup/AutoHMD).

The CPU preflight verified all required heavy atoms against the BioEmu2 atom template, without changing their coordinates. Original residue numbering and insertion codes are mapped to contiguous model ordinals. All 78 unique MSAs are ready (76 cached or exactly projected from a longer query, two searched using the public ColabFold server). No benchmark pose was excluded. One paired complex (`8tui_1`) has an unusually long original H-chain first peptide C–N distance of 5.31/5.74 Å. Its coordinates and original chain assignment are preserved and documented. The input sizes span 279–474 residues.

## Protocols

- `direct.py` gives one propagation at each of 30, 70, 100, 250, 500 and 1,000 ns, three independent replicas per pose per lag, for 1,080 predictions. The direct endpoints retain the original pose as their conditioning structure. Use the previously validated optimized native worker, persistent sessions, and trunk caching. The six lag values are exact in ps (30,000–1,000,000). GPU approval is required.
- `run.py` implements the prepared 70 ns sequential experiment, three trajectories per pose, 70 consecutive 1 ns steps, each with 200 denoising steps. It is not used by the direct run. Estimated 12,600 propagation steps, about 1–1.3 wall-clock GPU hours with three GPUs from previous matched-size timing; saved coordinates plus features are under 1 GB. GPU approval is required.
- Both protocols use BioEmu2's equilibrium propagation, 200 denoising steps, four passes, FP8 disabled, independently seeded replicas, starting-structure iRMSD and atomic outputs. The GPU handoff pauses only our folding workers at exporter boundaries and restores them at completion or failure.

## Evaluation

The primary iRMSD mask contains the Cα atoms of residues with any atom within 8 Å of the opposite partner in that pose's original published PDB. Superpose all selected Cα atoms jointly on the original pose and compute unweighted RMSD. This follows the paper's fixed reference selection; heavy-atom-only and cap-excluded variants are available as sensitivity checks. All raw coordinates and atom correspondence are preserved. The paper's reference used prepared, protonated/capped MD coordinates and thermal equilibration; our primary reference is the unmodified public starting pose. BioEmu2 uses a lag-conditioned equilibrium generator without AutoHMD's temperature ramp. AutoHMD samples 5,600 frames in 70 ns (80 frames/ns), whereas the sequential BioEmu2 protocol samples 70. Direct endpoints do not provide trajectory-level maxima or standard deviations.

Mean direct endpoint iRMSD is computed separately for each pose across three replicas. For sequential trajectories, compute mean, maximum and population SD per replicate and average the descriptors over replicas. Report AUROC, leave-one-complex-out thresholded balanced accuracy and MCC, paired within-complex ranking, and paired-complex bootstrap confidence intervals. Threshold selection on the training complexes maximizes MCC then balanced accuracy, with deterministic tie handling. The paper also reported leave-one-antigen-out results; this implementation uses LOCO, and publishes its exact threshold rule. The paper's reported 70 ns mean-iRMSD classification benchmark is 90.0% accuracy, MCC 0.80, and AUROC 0.933.

## Files

- `download.py`, `source_manifest.json` — starting PDB archive selection, hashes and frozen cohort.
- `prepare_msa.py`, `msa_manifest.json`, `prepare_inputs.py`, `manifest.json`, `preflight_status.json` — CPU input preparation and verification.
- `direct.py`, `analyze_direct.py` — direct endpoint inference and analysis.
- `run.py`, `analyze.py` — sequential inference and time-series analysis.
- `download_trajectories.py`, `extract_autohmd.py` — resumable download of the two large published trajectory archives, selective nested-archive extraction and matched iRMSD calculation. The original prepared reference coordinate files are not present in the inspected packed archive. For comparison we map the prepared Amber topology's Cα atoms back to the original PDB, exclude positions capped away in the MD topology, and use the resulting shared mask for both methods. Native full-resolution MD and 1 ns subsampled results are kept separately.

Alderaan data root: `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/autohmd-bioemu2-benchmark`.
