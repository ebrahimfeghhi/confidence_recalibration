# BioEmu2 balanced Train cohort — issue #25

**The authorized cohort is running.** The CPU preparation described below preceded launch. The current independent-pose readout and zero-contact exclusion supersede the original scoring proposal.

## Cohort and reproducibility

The private immutable score snapshot contains the completed Train grid, 2,135 model inputs × 15 seeds (500000–500014) × 30 poses, totaling 3,365,100 reference-interface score rows. `freeze_train.py` reads one open descriptor of the atomically published master CSV, retains Train rows only and verifies the completed-stage receipt. The 55.46 MB compressed snapshot stays outside Git. The uncompressed CSV SHA-256 is `8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4`; `snapshot.json` records the inventory digest and receipt. Data generation branch revision `ca4e8d2389f33565ab36a0b3103f6a60f44ec269`; this review branches from the completed pilot `392eeb11784b18e22a68dc878a03714aa38cf66b`. Val and Test were not evaluated or included.

A complex is a distinct protein sequence multiset (including chain multiplicity), independent of reference multiplicity or model chain order. This collapses four duplicate-input representations. The original pilot input and any exact sequence or 1jhl reference duplicate are excluded; one input matched. One parent PDB accession, 9mth, contributes two different complexes, with different antibody sequences, model inputs, reference chains and interfaces. There are 100 unique references and model inputs, 100 unique sequence signatures and 99 parent PDB accessions. The manifest distinguishes these identities.

The eligibility threshold is DockQ acceptable ≥0.23, incorrect <0.23, acceptable minus incorrect ≥0.30, and strict opposite (A) or matching (B) iPTM ordering. The stored DockQ labels contain at most three decimal places. Parsing into exact integer thousandths uses the full stored labels, without rounding, and the gap boundary is tested exactly. iPTM uses the original binary64 scores. Reference pairs are normalized by ordering reference IDs and preserving the corresponding model IDs. For each reference and pose, every scored map must agree with the inventory's allowed chain correspondence and form a one-to-one assignment. Only source-scored, finite, in-range rows with recognized mapping provenance are used. Both poses must share the reference instance, normalized reference pair and model pair. Ranks are 1-based within the verified mapped interface pool independent of the selected model pair, descending by score with seed/sample tie-breaking, and the denominator is recorded.

| Eligibility after compatible-input exclusions and all score filters | Distinct complexes |
|---|---:|
| A only | 2 |
| B only | 178 |
| Both | 973 |
| Neither | 952 |
| Total | 2,105 |

The 2,135 Train inputs contain 2,131 sequence signatures. Twenty-five nonstandard-residue inputs and the original pilot were excluded before matching (26 inputs, 33,300 rows). The remaining inputs contribute 3,022,200 scored and 309,600 non-scored rows. Of scored rows, 19,650 have blank/unrecognized mapping-provenance labels and were excluded, even when other columns exist. The remaining 3,002,550 rows passed mapping and finite-score checks; no inconsistent global maps were found. Among 54,004,717 cross-threshold pairs meeting the gap requirement, 22 are exact iPTM ties and were excluded. `cohort_checks.json` records exclusions by ID and eligibility. There is no matched-cohort shortfall.

Each eligible complex/group gets a uniformly drawn reference-interface-specific qualifying pair (uniform over the labeled pair space, conditional on the complex, using exact gap and mapping requirements). Inputs representing the same sequence signature are combined by their qualifying-pair counts so that this draw stays uniform. The fixed seed 2026121825 and stable lexical ordering define draws and matching priorities. The matcher shuffles eligible complex priorities and matches without repeated sequence signatures. It minimizes the sum of absolute paired ΔDockQ differences. Here 50 feasible **zero-cost exact-gap matches** were found, proving the global optimum because the objective is nonnegative. A sparse MILP fallback implements the exact cardinality and matching objective for a nonzero case. Ties are resolved with seeded priorities. No preference for large DockQ or iPTM margins is applied. Match rounds are shuffled deterministically after matching and assigned IDs 1–50.

| ΔDockQ | Group A | Group B |
|---|---:|---:|
| Minimum | 0.303 | 0.303 |
| 25th percentile | 0.3365 | 0.3365 |
| Median | 0.3845 | 0.3845 |
| Mean | 0.46072 | 0.46072 |
| 75th percentile | 0.51975 | 0.51975 |
| Maximum | 0.863 | 0.863 |

The median and maximum absolute within-round ΔDockQ differences are both **0.000**. The independent snapshot audit verified all 200 selected rows against the original snapshot, exact scores and mapping, deterministic rematching, and 100 unique complex signatures. The manifest records each pair's gap and round difference, source rank and pool size, seeds/samples, paths relative to the stated data roots, member and archive SHA-256 hashes, original coordinate SHA-256, model/reference chains and protein sequence hashes. No poses or alignments are stored in Git.

## CPU preparation checks and proposed primary mask

All 100 selected complexes and 200 original archive members passed: local query matching and aligned-row lengths, official local unpaired-MSA API, sequence and atom identity, finite coordinates, source checksums, chain/residue correspondence and official BioEmu2 atom reorder/unit conversion. Maximum common-atom coordinate discrepancy was 0.0000076 Å, preserving all relative placements. No required atoms are missing. The only extra atoms in each file are the 2–5 terminal OXT atoms per complex that BioEmu2's topology omits, as in #24. Six initial parser exceptions concerned missing B factors (confidence/metadata, separate from coordinates). Parsing identity/XYZ directly from the mmCIF atom table resolved all six, and all 100 original selected pairs passed the official structure-mapping API on the corrected verification pass. No input files were modified and no sampled option was replaced. The CPU-only PyTorch build, hidden GPU devices, CPU API guards and local-only networking protections from the pilot were used. No model was loaded.

**Current primary readout (December 18 correction):** for each pose independently, compute the heavy-atom 8 Å contact-residue Cα mask for its selected model chain pair, hold that mask fixed over the trajectory, and fit every frame to that pose's own starting coordinates. Average fitted iRMSD over 1–70 ns. A secondary ranking uses the final 70 ns iRMSD alone with the identical mask and inclusion rules. Exclude a comparison if its incorrect pose has no initial antibody–antigen contacts; there are five such comparisons (two A, three B). Skip both trajectories for any such comparison that has yet to start. Other missing/insufficient masks or incomplete trajectories remain explicitly invalid. The original comparison uses its first replica and appears separately in the scatterplot. The rates, confidence intervals, geometry flags, and exports use only the pose-specific score. The earlier shared-mask reports are superseded. The immutable selection manifest remains unchanged for provenance; its individual contact masks are the only masks used by the corrected scorer.

The active supervisor had its previous barrier reader loaded before the correction. A private, temporary file-format adapter gives that reader identical independently calculated scores under its expected compatibility key, so existing GPU workers and the supervisor need no restart. The official aggregator reads only pose-specific measurements, preserves original pre-correction JSONs in the run archive, and refreshes the round barriers and reports. The finalizer removes the adapter.

## Execution settings

Use the pinned checkpoint/source and settings from #24. For each pose, use one independent 70-step sequential trajectory with lag 1 ns and the approved original CIF mapped to BioEmu2's topology. Do not replace the start with an equilibrium prediction. The official 200-step EDM sampler is unchanged, no steering or resampling, batch size one. Reuse the verified local unpaired MSA and equilibrium-mode embedding within each complex across the two poses where on the same GPU. Use deterministic matched seeds `2026122500 + 2*round_id + group_index` (A=0, B=1), same seed for both poses. Each matched round contains A and B, four trajectories total, and its four outcomes and both complex-level records must be durably saved before advancing. All 50 are one cohort, with no separate pilot. A failure record is a recorded outcome, never an excuse to replace a pose. For three GPUs, the proposed scheduler splits one pair across two cards and runs the other pair sequentially on the third, using the central model to decide which pair to split. The schedule is frozen in `resource_estimates.json`; zero-contact comparisons are skipped.

Lower mean iRMSD is preferred. Group A's success is a rescue (iPTM preferred the incorrect pose, BioEmu2 prefers acceptable), Group B's success is retention. Keep the sign `mean_iRMSD_acceptable - mean_iRMSD_incorrect` and report full-precision continuous values, each trajectory's mean/SD/max, time points and geometric validity flags. For a completed round, report cumulative numbers of successes, reversals, ties (within 10⁻⁶ Å), incomplete/nonfinite runs and geometrically flagged runs by group. As in #24, finite complete trajectories remain in the primary even if a frame is flagged, with an all-physical-only sensitivity. Define missing/nonfinite full grids as invalid/undefined and count them explicitly. Report success/all attempted matched rounds (with invalid/tied cases not counted as successes), conditional success among valid non-tied comparisons, and Wilson 95% binomial intervals for both denominators. This balanced 50/50 case-control sample measures rescue and retention separately and cannot estimate natural prevalence or population top-1 accuracy.

## Runtime and resource estimates

The measured #24 baseline was 4.93–5.00 seconds per 1 ns step at 353 residues, about 3.1 seconds to embed once per worker, 6.16 GB Torch peak reserved VRAM and roughly 8.18 GB total observed device memory including holder. Three-way matched-pilot wall time was about 12 minutes. These are measurements for that one system. There are no new benchmark measurements for this cohort.

| Input size (tokens) | Cohort |
|---|---:|
| Minimum | 308 |
| 25th percentile | 563.25 |
| Median | 591 |
| Mean | 629.9 |
| 75th percentile | 661.75 |
| Maximum | 1,618 |
| Above 768 / 1,024 / 1,400 | 16 / 5 / 1 |

Runtime scenarios anchor to 4.95 seconds/step and scale centrally using the official approximate single-B200 200-denoise-step timing curve (256 to 512 tokens approximately 2.45–2.55 s, 1,024 about 4.35 s and 2,048 about 11.4 s). This is a relative-size estimate, not a Blackwell Server Edition benchmark. The lower estimate is 0.85× that scaled rate with a 4.4 s floor; the conservative estimate takes the larger of 1.25× the central rate and an anchored mixed quadratic scaling. Embedding scales with size, approximate local MSA depth (bounded by minimum chain depth and the upstream 4,092-row cap), and cubic/quadratic trunk terms; all coefficients beyond the anchor are assumptions. The estimates allow 5–20 s per trajectory for I/O/checks and 5–30 s per round for a durable barrier, plus model startup. Each split pair duplicates an embedding; the sequential pair reuses it. Four trajectories with three GPUs require an uneven round makespan, so simply dividing the single-GPU time by three is optimistic. Full formulas, per-complex and per-round scenarios are in `estimate.py` and `resource_estimates.json`. Official [speed guide](https://github.com/microsoft/bioemu2/blob/c87387a640c2a63d4a187f24c55e93552429903e/docs/speed-and-capacity.md) and [timing plot](https://github.com/microsoft/bioemu2/releases/download/readme-media/wall-clock-time-vs-tokens-b200.png).

| Full 200-trajectory / 14,000-endpoint run | Lower | Central | Conservative |
|---|---:|---:|---:|
| One-GPU active GPU-hours | 20.87 | 24.70 | 38.58 |
| One-GPU wall hours | 20.94 | 24.84 | 39.00 |
| Three-GPU active GPU-hours | 21.05 | 24.96 | 39.11 |
| Three-GPU wall hours | 9.53 | **11.28** | 17.19 |
| Three-GPU reserved GPU-hours (round idle included) | 28.60 | 33.85 | 51.58 |
| All-three-card folding downtime incl. handoff | 9.57 h | 11.32 h | 17.23 h |

With one GPU, only one folding worker would be diverted for roughly 21–39 hours including handoff; the other two could continue. Three-card downtime assumes all three are borrowed for the full round schedule. Availability and workload state must be verified after explicit approval.

| Resource | Estimate / condition |
|---|---|
| Peak GPU memory | Size-dependent illustrative maximum 50.8 GB central, 81.4 GB conservative (including runtime/holder overhead); values beyond #24's anchor unmeasured |
| Outlier | Round 43 B, `msa_b785cc3e4f855a1e4a00fd46`, 1,618 tokens, 12,508 atoms, conservative 81.4 GB exceeds the prior 80 GB planning envelope; no cohort member is estimated above the previously known 96 GB card size. Needs guarded handling after approval. |
| Account host RAM | Existing account ~93.1 GB including cache at estimation; conservative largest concurrent round total ~153 GB. No modeled round ≥190 GB; enforce aggregate 200 GB ceiling and host headroom at launch. |
| CPU | One numerical thread per worker, modest CPU preparation/guard overhead; propose ≤4 new cores for three GPUs, aggregate ≤64 only with actual available headroom. |
| Raw full coordinate output | 828,050,280 B (0.828 GB), 200 × 71 frames, checked topology-specific sizes |
| Additional disk allowance | 2.33 GB including uncompressed positions plus 1.5 GB for metadata, logs, temporary/cache allowance |
| Current total isolated workspace | ~14.13 GB including prior pilot environments, weights, cached private snapshot, check worktree and preparation artifacts |
| Projected total | ~16.45 GB, within existing 20 GB total workspace budget; enforce cap and recheck quota before launch |

The VRAM model is explicitly heuristic, with fixed overhead, quadratic pair and MSA-depth components anchored to the pilot. For the largest input, monitor actual per-process and total GPU memory against the approved ceiling and stop or use an approved memory-saving configuration if needed. The estimate does not authorize an extra benchmark, shape-based exclusion or unapproved modification. The account RAM estimate conservatively scales the pilot's incremental memory across concurrent workers; monitor actual account memory including cache. Guarded corrected CPU verification finished in 59 seconds with a sampled workspace peak of 14.123 GB, one numerical thread and account RAM checked against the 190 GB preparation guard. Snapshotting/selection were single-thread-limited; no continuous RAM peak was logged for those short CPU-only stages. The active folding service was verified again after preparation.

## Files

- `cohort_manifest.csv` is the compact 200-row review table; `cohort_manifest.json` is the complete 50-round manifest with checksums, local relative MSA paths, masks and topology checks. `snapshot.json` binds it to the immutable Train score snapshot.
- `cohort_checks.json`, `manifest_audit.json` and `cpu_tests.txt` record eligibility, deterministic match proof, CPU verifications and independent score-row audit.
- `freeze_train.py`, `select_pairs.py`, `match_rounds.py`, `verify_cohort.py`, `audit_manifest.py` recreate the dataset and checks. `test_matching.py` checks exact and nonzero matching, exclusions and disjointness; `test_selection.py` checks the inclusive gap boundary and iPTM tie exclusion.
- `resource_estimates.json`, `estimate.py` give the scenarios; `experiment_plan.json` is disabled and awaits approval.

Reproduce with the existing isolated CPU environment from #24. Use the Protenix Python with pandas and CPU/thread restrictions for selection; CPU-only BioEmu2 Python for matching/verification/audit/estimate. Set `FOLD_ROOT` to the existing fold-preflight directory, `PRIVATE` to the isolated private cohort directory, and run from this directory. `freeze_train.py` only needs a fresh private snapshot on the first run; reruns use the saved snapshot hash. No sequence uploads.

```bash
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# After activating the pilot's CPU environment (and configuring local paths):
python freeze_train.py "$FOLD_ROOT" "$PRIVATE"
"$PROTENIX_PYTHON" select_pairs.py "$FOLD_ROOT" "$PRIVATE/train15_scores.csv.gz" "$PRIVATE/candidates.json"
python verify_cohort.py "$FOLD_ROOT" "$PRIVATE" .
python audit_manifest.py . "$PRIVATE"
python -m unittest -v test_matching
"$PROTENIX_PYTHON" -m unittest -v test_selection
python estimate.py cohort_manifest.json --workspace-bytes <measured-bytes> --baseline-ram-gb <observed-account-gb>
```

The active cohort runs under the separately approved GPU handoff. See [current corrected progress](live_progress/README.md).
