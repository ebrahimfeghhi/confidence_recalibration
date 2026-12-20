# 51-value pose neighborhood reranker

Separate Train-only experiment requested in issue #34, comment 7880631409.
Uses the exact #34 frozen Train snapshot and same five outer folds,
2,135 distinct inputs, 6,784 scored reference interfaces, and the original
15 seeds × 30 samples. No Val, Test, later seeds, GPUs, or BioEmu2.

## Feature representation

For each pose and mapped reference interface, 51 raw values:

1. Own shipped iPTM.
2. iPTM of the ten closest other predictions, in distance order.
3. The corresponding ten symmetric DockQ distances, where
   d(i,j) = 1 − (DockQ(i,j) + DockQ(j,i))/2 in float64.
4. All 29 same-seed distances in increasing order.
5. The mean shipped iPTM over all 450 predictions in the interface pool.

Exclude the diagonal and any pair with either direction flagged undefined.
Sort tied nearest or sibling entries by seed then sample, preserving the
neighbor identity next to its confidence. Pad undefined slots with NaN, retain
every pose and save all selected indices. A missing pair need not equal a
measured distance of one.

Relative features transform own and neighbor iPTM on the same 450-value
average-tie empirical scale. For distances, rank all valid unordered
off-diagonal pairs in the 450-pose interface matrix once, divide average
zero-based ranks by n−1, and look up those ranks for the already-chosen
neighbors. A singleton ranks at 0.5. Keep the mean iPTM raw. The hybrid has
101 features since the same raw mean is included only once.

## Training and evaluation

Train sklearn HistGradientBoostingRegressor with max_depth 3, learning rate
0.05, 100 iterations, squared error, 255 bins, minimum leaf size 20,
no early stopping, no L2 regularization, random seed 20261219. The target
is the average-tie within-interface native DockQ percentile. Give each
merged antibody-antigen group equal total weight, each model input equal
weight within group, references equal weight within input, interfaces equal
weight within reference and all 450 poses equal weight within interface.
Normalize weights to mean one in each training fold. Use deterministic
original outer folds without fitting or selecting any hyperparameter based
on held-out outcomes. All poses of each complex stay in its one outer fold.

Compare shipped iPTM; three matched own-iPTM-only controls; raw, relative
and hybrid 51-value representations; and hybrid removal of each of the
five feature blocks. Tie-break scores by descending shipped iPTM then
ascending seed/sample. Report equal-group metrics first, followed by
input-weighted metrics, outside all prior pilot groups, excluding the two
largest groups, and unambiguous inputs (no equivalent-chain-copy ambiguity
flag in the source inventory). Each reference/interface hierarchy is retained
in the sensitivity evaluation. Report grouped paired 4,000-replicate
bootstrap intervals, changes and interface rescue/loss counts.

## Files

- `neighbors.py`: verifies #28 matrices, #34 raw feature and master
  provenance, pose axes and exact pose-specific model chains. Extracts
  all features into resumable NPZ shards and assembles read-only arrays.
- `test_neighbors.py`: independent direct calculation of pair ranks,
  missing slots, tie-breaking and frozen neighbor identities. Checks both
  synthetic input and the original matrices.
- `fit.py`: trains/resumes per-model per-fold fits, saves raw out-of-fold
  scores and model objects on the server, and reports all variants.
- `report.py`: renders compact tables, audit and interpretation.
- `fold_assignments.csv`, `interface_index.csv`: exact frozen outer-fold
  assignments and interface identifiers, including ambiguity sensitivity flag.
- `summary.csv`, `paired_changes.csv`, `fold_metrics.csv`,
  `group_metrics.csv`, and `per_interface_picks.csv.gz`: complete numerical
  output.
- `feature_audit.json`: feature definitions, counts of missing slots, cache
  provenance, equivalent-copy mapping and resource use.
- `REPORT.md` and `tests.log`: results and verification.

Server root:
`~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue34-neighborhood/`.
The per-input `shards/` store raw and relative arrays, keys, nearest and
sibling pose indices (0-based seed/sample ordering, −1 missing), valid
neighbor counts, and native labels. `raw.npy`, `relative.npy` are memory-mapped
arrays in interface_index order. `fits/` contains per-fold scores and
model objects. These large reusable data remain on Alderaan. No raw poses
or large feature files are uploaded to GitHub.

The code reuses the committed prior `../issue34_full_train` implementation
for plan, resource, weighting and top-K metrics (or the corresponding
server directory). Use the existing Protenix virtualenv and user services
with CPU quotas. Commands in order:

```sh
python neighbors.py extract --workers 72
python neighbors.py assemble
python test_neighbors.py
python fit.py fit --workers 5 --threads 12
python fit.py evaluate
python report.py
```
