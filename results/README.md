# Paper figures and diagnostic results

[SAbDab2 Train/Val experiments and results](sabdab2/README.md)

The [SAbDab2 generation guide](../workflows/sabdab2/generation/) identifies the master DockQ and iPTM CSV for the new Train and Val data. The paper figures use the diagnostic inputs described below.

[results459_chain_pair_iptm.csv](results459_chain_pair_iptm.csv) covers 459 structures, all 15 seeds, and all 30 poses per seed. The table contains 432,000 unique interface rows. Both scores are present on 426,600 rows. The other 5,400 are marked `no_native_interface` because OpenStructure finds no native contact for those reference pairs.

| Columns | Meaning |
| --- | --- |
| `structure`, `seed`, `pose`, `interface` | Structure, blueprint, true sample ID, and reference interface |
| `dockq`, `iptm` | DockQ and the shipped head's pairwise ipTM on the same predicted chains |
| `dockq_chains`, `iptm_chains` | Model CIF chain names used by both scores |
| `iptm_status`, `dockq_source`, `iptm_source` | Verification status and Alderaan paths or source names for checking the scores |
| `*_previous` | Original input values and provenance retained for comparison |

The sequence audit corrected 274 DockQ mappings with exact evidence for both replacement chains. A repeat audit found zero contradictory mappings. SHA-256 `4ab09240353c2d600e34b6106eb9ef76682478d1b473bea2cb9f9fc7f6f3b3fd`.

## Paper V2

- [Figure 1](figure1.pdf) uses per-pose DockQ and iPTM.
- [Figure 2](figure2.pdf) uses per-pose DockQ, iPTM, and agreement.
- [Figure 3](figure3.pdf) uses a [case table](figure3_cases.csv) and [cross-blueprint iPTM scores](figure3_scores.csv).

## 200-blueprint diagnostic

[Metric comparison](diag200_paired_comparison.pdf) shows each head's mean and 95% structure-bootstrap interval with 10,000 draws. [Arm averages](diag200_summary.csv) and [paired blueprint rows](diag200_by_blueprint.csv) cover the shipped head and the three epoch-10 heads. Each blueprint contributes 30 uncropped poses. Selection averages eligible interfaces within each blueprint, then weights blueprints equally.

*The original epoch-10 runs used one seed each for 16 structures and 15 seeds each for the other 349.*

## Repeat-seed training diagnostic

[Metric comparison](diag1063_paired_comparison.pdf) compares the shipped head and the epoch-10 λ = 0, 0.1, and 1.0 heads in the original units of each metric. The [arm averages](diag1063_summary.csv), [per-structure metrics](diag1063_by_structure.csv), and [per-blueprint metrics](diag1063_by_blueprint.csv) use the [fixed plan](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/8fb0bbc2d416fe3f35468e0155f29b254ee56a91/workflows/manifests/diag1063_plan.csv).

The 1,063 blueprints cover 365 structures. Of those, 349 contribute three seeds and 16 contribute their single seed from the original manifest. Every blueprint has 30 uncropped poses. Selection uses the ipTM cell on the model chains selected by OpenStructure for that pose. The 25 blueprint-interface groups with no native contact contribute PAE but do not enter the selection statistics. The intervals bootstrap matched structures after averaging their seeds, so each structure has equal weight.

## Six-arm epoch-10 training diagnostic

The [six-arm plot](diag1063_six_arm_comparison.pdf) and [arm averages](diag1063_six_arm_summary.csv)
include the shipped head, the standard PAE arms at λ = 0, 0.1 and 1.0, the 20% trunk-pair-mask
arm, and the centred-PAE-only arm. Every head uses the same [1,063 blueprints](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/8fb0bbc2d416fe3f35468e0155f29b254ee56a91/workflows/manifests/diag1063_plan.csv)
from 365 complexes with all 30 uncropped poses. The two supplemental heads skip only
operations verified to have zero residuals in their loaded checkpoints.

## DockQ percentile experiment

The [DockQ percentile results](dockq-percentile/README.md) include uncropped comparisons with shipped iPTM and the per-epoch training loss against a constant-0.5 reference.

## Triangle LoRA and low-LR full-head PAE

The [Issue 18 results](issue18/README.md) include epoch-1 Val and random-500 Train metrics and separate cropped training loss curves for both arms.
