# Verified score table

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

- [Figure 1](figure1.pdf) uses corrected ipTM and DockQ for 211,725 training rows. The 31,725 validation rows retain their original values.
- [Figure 2](figure2.pdf) uses the verified pairs for all 211,635 training rows. Agreement was rebuilt for 101,220 training poses. The 31,725 validation rows retain their original values.
- Figure 3's revised selection needs 32 new cross-blueprint scores across 17 cases. Its refreshed result is deferred.
