"""Compact coverage and resource report for the full sparse geometry cache."""
import json
from pathlib import Path
from full_cache import OUT

a=json.loads((OUT/'summary.json').read_text())
r=[json.loads(l) for l in (OUT/'resources.jsonl').open()]
assert a['inputs']==2135 and a['interfaces']==6784 and a['unique_geometries']==4214 and not a['failures']
assert 'Exact pilot-cache recovery' in (OUT/'tests.log').read_text()
peak=max(x['account_cores'] for x in r);ram=max(x['account_ram_gb'] for x in r);free=min(x['host_free_cores'] for x in r)
lines=['# Complete issue #36 Train geometry cache','',
       'All original Train model inputs and scored reference interfaces are cached. Every original pose is included, with exact pose-specific chain mapping and labels validated against #34. All geometry is stored as uncompressed, lossless FP32 representative-coordinate differences. Folding continued throughout the CPU-only cache build.','',
       '| Measurement | Value |','|---|---:|',
       f'| Model inputs | {a["inputs"]:,} |',
       f'| Reference interfaces | {a["interfaces"]:,} |',
       f'| Distinct shared geometry sequences | {a["unique_geometries"]:,} |',
       f'| Original poses | {a["physical_poses"]:,} |',
       f'| Pose-interface examples | {a["pose_interface_examples"]:,} |',
       f'| Pair instances across reference interfaces | {a["interface_pairs"]:,} |',
       f'| Stored shared FP32 pair deltas | {a["stored_pairs"]:,} |',
       f'| Empty masks retained with zero correction | {a["empty_poses"]:,} |',
       f'| Verified reused pilot geometries | {a["reused_pilot_geometries"]:,} |',
       f'| Native representative-atom fallbacks | {a["representative_fallbacks"]:,} |',
       f'| Actual NPZ cache size (decimal GB) | {a["cache_bytes"]/1e9:.3f} |',
       f'| Size without geometry sharing (deltas only) | {a["interface_pairs"]*12/1e9:.3f} GB |',
       f'| CPU cache extraction time | {a["build_seconds"]/60:.2f} min |',
       f'| CPU extraction and full audit | {a["total_seconds"]/60:.2f} min |',
       f'| Peak sampled user CPU | {peak:.1f} cores |',
       f'| Peak sampled user RAM | {ram:.1f} GB |',
       f'| Minimum sampled free host CPU | {free:.1f} cores |',
       f'| Remaining quota at verified completion | {a["quota_headroom_bytes"]/1e9:.2f} GB |',
       '',
       'The cache root is `'+str(OUT)+'`. The explicit interface lookup is `interface_index.csv`. The loader reads an interface-specific metadata file plus its shared geometry file and yields the four arrays used by the pilot. No extra geometry preprocessing or trunk inference is required to use the cache. A later training run may reuse the same FP32 geometry without repeating extraction. No GPU training was launched.',
       '',
       '## Verification','',
       f'- Exact frozen Train snapshot SHA-256 `{a["snapshot_sha256"]}`.',
       '- All 6,784 interface keys, original model chain mappings, 450 seed/sample positions, full precision DockQ/iPTM labels, and per-pose counts matched #34.',
       '- All 4,214 unique geometry arrays were read back, checked for finite FP32 values and validated against their source plan and counts.',
       '- '+(OUT/'tests.log').read_text().strip(),
       '- Source geometry uses canonical pair orientation. Reversing a chain pair only negates its coordinate difference and preserves the distance. No clipping or lossy compression.',
       '']
(OUT/'REPORT.md').write_text('\n'.join(lines))
print('\n'.join(lines))
