# BioEmu2 matched-pose feasibility study (issue #24)

**Update:** The approved pilot finished on 18 December 2026. See [RESULTS.md](RESULTS.md) for outcomes and folding restoration, and [pilot-results.json](pilot-results.json) for complete metrics. The original CPU-only review plan is preserved below.

**Review only.** CPU preparation is complete. This directory contains a disabled experiment specification, not a job launcher. No inference (CPU or GPU), device probe, GPU reservation, benchmark or scheduled job was performed. Approval is required for the plan, experimental coordinate conversion and subsequent GPU setup. Folding and scoring were left running.

## Exact input and setup checks

The source is the saved Train comparison from [issue #23](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/23#issuecomment-7840883304), not a new selection. The original 420-pose pool was ranked by shipped chain-pair iPTM. The light–antigen interface uses reference A/C and model B/C. The model heavy, light and antigen chains are A, B, C (116, 108, 129 residues), while reference chains are B, A, C. Input `msa_d550a2c2087f3d6f42b97205`, instance `pdb_00001jhl_H_L`.

| | High DockQ (good) | Low DockQ (bad) |
|---|---:|---:|
| Seed | 500007 | 500006 |
| Sample | 17 | 11 |
| DockQ | 0.941 | 0.012 |
| Shipped chain-pair iPTM | 0.26718001471933467 | 0.8627040524173666 |
| Original iPTM rank | 375 | 1 |

`input_verification.json` records the absolute original coordinate paths, SHA-256 hashes, exact archive members, both interface scores, chain mappings, and local job/MSA checks. Both original CIFs are byte-identical to their archived members and AutoHMD sibling copies. Sequence identity, residue names, chains, contiguous 1-based numbering, atom uniqueness, and finite coordinates passed. The official `map_cif_atom_order` mapped both original CIFs in memory to the BioEmu2 topology with 2,742 heavy atoms. Each original has 2,745 atoms. The only extra atoms are terminal OXT at A116, B108 and C129. **No missing required atoms** and no reconstruction is needed. The API drops OXT because it is absent from its topology. Maximum common-atom Cartesian discrepancy after converting MDTraj nm back to Å was 0.00000191 Å or less, with no rigid transform or per-chain repositioning. No file conversion or experimental input modification has been applied. Approve omission of those three terminal oxygens before use.

The existing local Protenix A3Ms have matching queries and aligned lengths. Chain A/B/C have respectively 1,149/2,459/1,497 unpaired rows including query. The official `load_a3m_msa` accepts these together. The paired files also exist with matched queries, but their independent row counts (9,845/10,488/3,898) do not establish positionally paired cross-chain rows. The supported local loader treats files as unpaired; use only verified unpaired files identically for both arms. This leaves a pairing-quality gap relative to the default online heteromer workflow. Do not upload sequences or silently trigger an online MSA search.

Source [Microsoft BioEmu2](https://github.com/microsoft/bioemu2/tree/c87387a640c2a63d4a187f24c55e93552429903e), [MSA guide](https://github.com/microsoft/bioemu2/blob/c87387a640c2a63d4a187f24c55e93552429903e/docs/msa.md), [official model card and pinned weights](https://huggingface.co/microsoft/bioemu2/tree/dd4b0c1b69984b68edcb6200a544213be4d75242).

## AutoHMD measurement audit

The original scripts first image the solvated trajectory, strip solvent and ions, then autoimage the compact trajectory and fit to `nowat_system.rst7`. Their fixed prepared-start selection is

```
:1-129<:8.0&:130-245,246-353@CA|:130-245,246-353<:8.0&:1-129@CA
```

This selects CA of residues within 8 Å of any atom of the opposite partner in the prepared reference. The fit and RMSD use the same atoms, equal weights, one joint rotation and translation. The whole antibody (heavy + light) is one partner, so this is broader than the light–antigen DockQ used to select the pair. The prepared residue mapping is antigen 1–129 → C1–129, heavy 130–245 → A1–116, light 246–353 → B1–108. Static `cpptraj --mask` enumeration gave 85 good and 89 bad CA atoms (see mask logs). All map to the original CIF residues and are present in BioEmu2. Prepared reference CA coordinates and original CIF CA match to < 0.000001 Å after rigid fit in all six replicas. The selected mask excludes replaced residues. Protonation-specific residue names CYX, HID and ASH map to CYS, HIS and ASP. This check establishes the corresponding points and alignment reference; it does not make the simulated systems identical.

AutoHMD replaced antigen C1/C129 and antibody A116/B108 terminal residues with caps. On the original bad pose the two antigen termini approach the antibody at 2.858 and 5.481 Å. They contribute 14/194 (7.2%) interpartner residue pairs under 8 Å, 2/21 under 4 Å and 4/40 under 5 Å. On good, zero of 219 8 Å residue pairs involve any replaced residue. In BioEmu2 all four terminal residues remain, except its topology omits OXT. This asymmetry may affect actual motion even if the measurement uses exactly the same atoms. Analyze both with the exact masks, then report sensitivity with original-pose contact masks, with caps excluded, and with the intersection of exact masks. This controls which atoms are measured but cannot undo different molecular dynamics. An additional capped-system simulation would require a separate supported protocol and approval.

AutoHMD's three replicas each have 5,600 frames at 12.5 ps, or 70 ns of production with 30 ns at 310 K, 12.5 ns at 330 K, 12.5 ns at 360 K and 15 ns at 390 K. Original means, SDs (population within each replica) and maxima are averaged across three replicas. `autohmd_audit.json` records their SHA-256, replica-level metrics and sampled grid sensitivity. All six original traces are read-only. At matching 1 ns times, downsampling preserved ordering and reduced maxima. The native and coarser values in Å are:

| Grid | Good mean | Bad mean | Good − bad | Good mean max | Bad mean max |
|---|---:|---:|---:|---:|---:|
| 0.0125 ns | 2.2287 | 1.5426 | +0.6861 | 5.5068 | 3.7899 |
| 1 ns | 2.2554 | 1.5630 | +0.6924 | 5.2042 | 3.4692 |
| 5 ns | 2.3528 | 1.6177 | +0.7351 | 3.9571 | 3.3614 |
| 10 ns | 2.4471 | 1.6751 | +0.7720 | 3.8126 | 2.8490 |

At 1 ns, phase offsets give replica-averaged maxima 4.5432–5.2443 for good and 3.1428–3.6132 for bad. Maxima are particularly sampling-dependent. No BioEmu2 comparison may use AutoHMD's heating temperature labels or classification threshold.

## Proposed experiment (requires separate approval)

Use a single system constructed from the verified Protenix chain sequences, explicit local unpaired MSA, equilibrium-mode embedding and dynamics-conditioned preview checkpoint. Set no contact conditioning. The supplied starting geometry for each trajectory is that exact pose, mapped to the approved topology. Use the lower-level API so the local MSA is explicit. The top-level convenience trajectory call can fetch MSAs remotely. The following is an illustration for review, not a runnable entry point:

```text
system = System(entities=[Protein(asym_ids=[chain], sequence=sequence), ...])
msa = load_a3m_msa(system, local_unpaired_paths)
model = load_model(checkpoint_path=local_checkpoint, device="cuda",
                   precision="bf16-mixed", matmul_precision="high")
assert model.supports_propagation
embeddings = model.embed(system, msa=msa, mode="equilibrium", contacts=None)
x0 = map_cif_atom_order(system, original_cif)
for each pose and replica seed:
    trajectory = simulate_trajectory_with_embeddings(
        system, embeddings, x0=x0, lag_time_ns=1.0,
        num_trajectory_steps=70, model=model, batch_size=1,
        sampler=EDMSampler(num_steps=200, step_scale=1.0, noise_scale=1.0), seed=seed)
```

One original frame starts each independent trajectory; no fresh prediction, equilibrium sampling, resampling or energy steering. Reuse the identical embedding across poses and replicas. Use seed schedule 2026121801, 2026121802, 2026121803 independently within each pose and matched across poses. Every trajectory sequentially conditions its next endpoint on the preceding frame. A bulk call that conditions independent endpoints on the same initial frame is a different experiment. The returned trajectory includes t=0 (unchanged) and 70 post-start frames at 1 ns increments, corresponding to MDTraj time in ps. Lag 1 ns is the lower end recommended by the propagation guide and gives a 70 ns nominal horizon with 420 propagated endpoints total. BioEmu2 is a learned transition model rather than explicit-solvent heated MD, so neither temperatures nor the physical protocol are matched. See [propagation guide](https://github.com/microsoft/bioemu2/blob/c87387a640c2a63d4a187f24c55e93552429903e/docs/propagation.md).

**Primary outcome:** signed difference `mean_iRMSD_good - mean_iRMSD_bad` in Å. For each frame, compute equal-weight Kabsch fitted RMSD of the pose's exact mapped AutoHMD CA mask against that same pose's original geometry. Average frames t=1–70 ns within each replica, then average three replica means per pose, and subtract. Positive matches AutoHMD ordering (+0.6861 Å native, +0.6924 Å on the 1 ns grid). Negative favors the high-DockQ pose if less motion is interpreted as favorable. Keep experimental DockQ/iPTM reported separately. Report paired seeds, each replica's mean/SD/max, replica-averaged mean/SD/max and signed differences. Do not pool starting frames into means. For secondary measures use the unmodified initial heavy-atom geometry's 8 Å contact residue CA mask with replaced residues excluded, common intersection of the two AutoHMD masks, and the original light–antigen-only mask (the contact lists are in `autohmd_audit.json`). Report all together without selecting a favorable mask after seeing outcomes.

For all 71 frames per trajectory record physicality flags and causes using `check_allatom_physicality` with `PhysicalityFilterMode.HIGH_QUALITY`, matching upstream protein-only selection and expected extra bonds from the system. Report failures by pose/replica/time, including t=0. Preserve and flag finite failed frames in the fixed-grid primary metric; an additional valid-only sensitivity must disclose its denominator and never replace the primary. If any trajectory is missing frames or contains nonfinite coordinates, mark the full-grid primary undefined, identify failures and report available diagnostics separately. No imputation or quiet resampling. A one-pair case study tests feasibility and ordering only.

### Budget and minimal first run

The published [single B200 timing plot](https://github.com/microsoft/bioemu2/releases/download/readme-media/wall-clock-time-vs-tokens-b200.png) suggests roughly 2.5 seconds for one 200-step sample at 256–512 tokens. At 353 residues that would be about 18 minutes for 420 endpoints on that benchmark hardware, before embedding and other overhead. Alderaan GPU runtime has not been measured. Allow a conservative 5–20 s per endpoint (35–140 minutes, plus startup/embedding and checks). Propose one dedicated GPU, at most four GPU-hours, one CPU thread for numerical routines and local output ≤1 GB. With 6 × 71 × 2,742 × 3 float32 positions, raw coordinate storage is 14,017,104 bytes (14 MB), so the output budget covers topology, metrics, logs and trajectories. Model weights already occupy 2.05 GB. The source model card reports an 80 GB A100 as the smallest published tested GPU. Peak memory for this input/device has not been measured; reserve a conservative 80 GB VRAM envelope on a previously known 96 GB card, with actual peak recorded before extending. The model alone has approximately 0.5 billion parameters; activations and CUDA workspaces dominate uncertainty. Require a separate compatible GPU environment with official CUDA extras and confirm its disk budget before installation. No automatic continuation.

First, after approval only, run one 1 ns endpoint from each pose with the first matched seed, sequentially on one GPU, batch size one, max 30 minutes total. Check local MSA usage, model supports propagation, t=0 identity, identical topology, complete finite endpoints, physicality flags, elapsed embedding/denoising time, peak allocated/reserved VRAM and measured disk. Use actual timings to revise the full allocation and seek approval if the four-hour or VRAM envelope cannot be met. A single endpoint is a technical smoke check, not a biological result.

## Files and reproducibility

- `plan.json` is the non-launching configuration. No launch integration or CI GPU test exists.
- `input_verification.json`, `verify_cpu.py` attest identity and API compatibility without loading a model. `autohmd_audit.json`, `audit_autohmd.py`, and the two `autohmd-mask-*.txt` are the static correspondence and cadence audit.
- `metrics.py`, `test_metrics.py`, `cpu_tests.txt` cover proper-rotation RMSD and valid-grid summarization. The test suite uses three synthetic CPU tests.
- `ENVIRONMENT.md`, `requirements-cpu.in`, `requirements-cpu.lock`, `constraints-upstream-cpu.txt`, `wheel-artifacts.json`, `activate_cpu.sh`, `guard_install.py`, `pip-check.txt` describe the isolated installation and checks. No model weights, raw coordinates, sequences, environment, or trajectories are committed.
