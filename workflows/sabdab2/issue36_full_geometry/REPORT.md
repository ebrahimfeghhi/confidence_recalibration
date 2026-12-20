# Complete issue #36 Train geometry cache

All original Train model inputs and scored reference interfaces are cached. Every original pose is included, with exact pose-specific chain mapping and labels validated against #34. All geometry is stored as uncompressed, lossless FP32 representative-coordinate differences. Folding continued throughout the CPU-only cache build.

| Measurement | Value |
|---|---:|
| Model inputs | 2,135 |
| Reference interfaces | 6,784 |
| Distinct shared geometry sequences | 4,214 |
| Original poses | 960,750 |
| Pose-interface examples | 3,052,800 |
| Pair instances across reference interfaces | 741,469,530 |
| Stored shared FP32 pair deltas | 462,000,226 |
| Empty masks retained with zero correction | 60,665 |
| Verified reused pilot geometries | 299 |
| Native representative-atom fallbacks | 0 |
| Actual NPZ cache size (decimal GB) | 5.739 |
| Size without geometry sharing (deltas only) | 8.898 GB |
| CPU cache extraction time | 4.85 min |
| CPU extraction and full audit | 5.16 min |
| Peak sampled user CPU | 72.2 cores |
| Peak sampled user RAM | 98.0 GB |
| Minimum sampled free host CPU | 187.5 cores |
| Remaining quota at verified completion | 108.67 GB |

The cache root is `/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready/issue36-full-geometry`. The explicit interface lookup is `interface_index.csv`. The loader reads an interface-specific metadata file plus its shared geometry file and yields the four arrays used by the pilot. No extra geometry preprocessing or trunk inference is required to use the cache. A later training run may reuse the same FP32 geometry without repeating extraction. No GPU training was launched.

## Verification

- Exact frozen Train snapshot SHA-256 `8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4`.
- All 6,784 interface keys, original model chain mappings, 450 seed/sample positions, full precision DockQ/iPTM labels, and per-pose counts matched #34.
- All 4,214 unique geometry arrays were read back, checked for finite FP32 values and validated against their source plan and counts.
- Exact pilot-cache recovery: 300 interfaces, 135,000 pose-interface examples, 33,191,329 sparse FP32 deltas, with canonical orientation.
- Source geometry uses canonical pair orientation. Reversing a chain pair only negates its coordinate difference and preserves the distance. No clipping or lossy compression.
