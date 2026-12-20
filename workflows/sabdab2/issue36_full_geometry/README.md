# Complete issue #36 Train sparse geometry cache

The full cache builds the exact sparse coordinate inputs used in the
100-step #36 benchmark. It uses all 2,135 frozen Train inputs, all six thousand
seven hundred eighty-four scored reference interfaces, and the original
15 seeds × 30 poses. No Val, Test, later seeds, model forward, activation
cache, or GPU work. Folding continues independently.

## Data layout and sharing

Each input has a directory `shards/<input_id>/` containing:

- `metadata.npz`: reference keys, original pose-specific model chain mapping,
  seed/sample axes, full-precision shipped iPTM and native DockQ, per-pose
  pair counts, geometry IDs, source hash.
- `geometry_<id>.npz`: uncompressed FP32 representative coordinate
  differences for the selected 10 Å interacting residue pairs, ordered
  canonical model chain pair for each of the 450 poses, per-pose counts and
  source hash. The per-pose segments follow the original seed/sample order.
  Geometry ID is unique within an input. References with exactly the same
  unordered model-chain-pair sequence share a geometry array while retaining
  their own scores and reference identities. Orient each pair canonically by
  chain ID; reversal negates the vector and preserves its Euclidean norm.
- `interface_index.csv`: one row per scored reference interface, with the
  explicit metadata and geometry file paths, source hash and pair counts.

The cache retains the native confidence-head CB / GLY-CA representative atom
rule and strict cross-chain heavy-atom distance <10 Å. It uses the identical
sparse coordinate representation as the benchmark and no learned activations.
For each input read each original archive only once, parse each needed pose
once, and compute each distinct mapped pair once. Reuse already verified
pilot geometry arrays after canonicalizing orientation. The per-pose pair
counts must agree exactly with the #34 all-heavy geometry cache.

The data are stored uncompressed for fast input loading. The 4,214 distinct
full mapped-pair sequences represent 6,784 reference interfaces. They store
462,000,226 FP32 3-vectors instead of repeating 741,469,530 vectors, saving
3.35 GB in the geometry arrays alone.

## Loader

This loader supplies the same four arrays as the pilot's `load_batch`,
without invoking the model. Convert to tensors using the existing pinned
memory transfer approach when a training run is explicitly authorized.

```python
from full_cache import load_group
delta, counts, iptm, dockq = load_group("msa_006659b2a0ff5b1e6ac15029", 0)
# delta: (sum(counts), 3) float32
# counts: (450,) int64
# iptm and dockq: (450,) float32
```

Cache root on Alderaan:
`~/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue36-full-geometry/`.
Use the existing Protenix Python environment. The source pipeline reuses
`../issue36_pose_distance_pilot/stage.py` in the Git tree (or the previous
pilot directory on Alderaan).

- `full_cache.py` — resumable, atomic, bounded CPU extraction and complete
  raw geometry/metadata verification plus the group loader.
- `test_cache.py` — compare all 300 previously staged benchmark groups to
  their exact full-cache equivalents, including FP32 signed geometry.
- `summary.json`, `interface_index.csv`, `tests.log` — completed coverage,
  provenance, lookup and verification.
- `REPORT.md` — actual cache size and resource use.

Large geometry shards stay on Alderaan. No weights, coordinate arrays, or
training jobs are included in the Git commit.
