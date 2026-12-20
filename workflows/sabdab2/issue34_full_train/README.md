# Train-only static, agreement and confidence reranker features

Issue #34. The frozen source is the #26 Train snapshot (uncompressed CSV SHA-256
`8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4`).
There are 2,135 distinct model inputs, 15 original seeds (500000–500014), 30
poses per seed, 6,784 scored reference interfaces and 3,052,800 interface-pose
rows. All scoring uses the verified pose-specific model-chain mapping and
original coordinates. Val, Test, newer seeds, and BioEmu2 endpoints are excluded.

## Files

- `extract.py`: streams original compressed poses and reads existing #28
  directional matrices. Writes one complete, atomic, resumable NPZ shard per
  input. Validates the frozen score snapshot, plan hash, pose order, reference
  pairs, model pairs, iPTM, native DockQ, and every archive hash.
- `test_features.py`: independent small-array distance, agreement, seed
  support, average-rank, and tie-breaking checks.
- `analyze.py`: verifies the 50-complex pilot and #26 shipped baseline, builds
  deterministic merged-cluster folds, fits and reports five-fold out-of-fold
  Ridge comparisons.
- `fold_assignments.csv`, `interface_index.csv`: reproducible group, fold,
  input and interface identifiers. The 50 pilot groups are marked.
- `summary.csv`, `paired_changes.csv`, `coefficients.csv`, and
  `per_interface_picks.csv.gz`: full-precision results for both candidate pools
  and the complete Train and outside-pilot-group populations.
- `fold_metrics.csv`, `group_metrics.csv`: per-fold and merged-group metrics.
- `report.py`: creates the concise report and resource audit.
- `coverage_audit.json`: counts, verification checks, mapping methods and
  feature missingness. `REPORT.md`: concise results and resource audit.

## Raw features

The cache is stored on Alderaan at
`~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue34-full-features/shards/`.
A shard uses arrays of shape `(number of interfaces, 450, features)`, with
`interfaces` containing instance and two reference chains,
`model_chain_pairs` containing the pose-specific mapped pair, and
`seed_ids`, `sample_ids`, `native_dockq`, `shipped_iptm`, input ID and
source hashes alongside. The feature column names are stored in the shard.
Derived density is C/max(R,1), where C is the strict 5 Å residue-pair count
and R is the strict 10 Å distinct-residue count across both chains.

Geometry uses the #33 native-layout convention (omit terminal OXT and cast
original coordinates to float32, then measure in float64). The corresponding
raw all-heavy-atom CIF features are also stored, using original decimal
coordinates including OXT, so either convention can be evaluated. For both
versions, save unique residue pairs and distinct interface residues at 5 and
10 Å, interchain heavy-atom pairs at strict distance <2 Å (clashes), and
minimum heavy-atom distance. Genuine zero contact or clash counts are
preserved. The #33 C and R values are checked on all 22,500 pilot poses.

Agreement uses the float64 arithmetic mean of the two directional cached
DockQ scores. Exclude self and any comparison with an undefined no-contact
direction. Save mean over all poses, within-seed mean, maximum, top-10 mean,
population SD and valid neighbor counts. If fewer than ten neighbors are
defined, average the defined nearest neighbors and save their count.
Undefined means, maxima and SD remain NaN in the cache. Distinct supporting
seed counts are provided at thresholds ≥0.23, 0.35, 0.49, 0.60, 0.70, 0.80,
0.90, both including and excluding the pose's own seed. Also save the number
of seeds (all and other) with any defined comparison. The primary Ridge
seed-support feature is the count of *other* seeds at ≥0.70; rank it as
missing if no other seed has a defined comparison. Missing ranks are 0.5
after ranking finite values.

The confidence array stores two columns in this order: mean and population SD
of the shipped iPTM over the 30 poses of that seed, within the same reference
interface. These values are repeated for each of its 30 poses.

Example (on Alderaan):

```python
import numpy as np
from pathlib import Path
root = Path.home() / "confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue34-full-features/shards"
with np.load(next(root.glob("*.npz")), allow_pickle=False) as shard:
    print(shard["interfaces"])
    print(shard["geometry_names"], shard["geometry"].shape)
    print(shard["agreement_names"], shard["agreement"].shape)
    print(shard["confidence"].shape)
```

## Evaluation

Use the exact validation group-merging procedure (same published cluster,
PDB ID, or model input). Assign merged groups in decreasing input count to
the least-loaded of five folds, deterministically breaking ties by group
ID and fold index. Train only on the other four folds. The pilot remains a
separate original-fold experiment. Rank all model features and native DockQ
independently within each interface using average ties, scaled to [0,1].
Ridge alpha=10, intercept, exact hierarchical training weights (equal inputs,
references within input, interfaces within reference, and eligible poses
within interface); normalize training weights to mean one. Tie-break by
decreasing shipped iPTM, then increasing seed and sample. The primary
comparison includes all 450 candidates. The C>0 sensitivity uses identical
eligible pools and assigns empty shortlists zero DockQ and zero success.

For top K=1,5,10, report the mean best DockQ and success at thresholds ≥0.23,
0.49 and 0.80, aggregated equally by interfaces within reference, references
within input and inputs. Also report equal-merged-group sensitivity, the
non-pilot groups, and paired percentile 95% intervals from 4,000 merged-group
bootstrap samples. No ranker is tuned on validation or test data.

Run the extraction with a CPU-limited user service (see extract.py for the
aggregate CPU, RAM and headroom guard). On the original server its command
was `python -u extract.py --workers 80` and the hard service CPU cap was
85 cores with dynamic reduction based on other workloads. Run
`python test_features.py` and `python -u analyze.py` after completion.
The raw shards remain on Alderaan and are reusable for future experiments;
no raw structures are stored in GitHub.
