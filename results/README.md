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
