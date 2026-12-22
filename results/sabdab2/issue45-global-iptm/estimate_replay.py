"""Estimate GPU kernel time from archived CUDA measurements; no GPU work."""
import csv,json,re
import numpy as np
from recover45 import tasks,F,P,D

jobs,_=tasks()
with (F/'training_ready/cuda-recycle-diffusion-timing/timing_seconds_summary.csv').open() as f:
    rows=list(csv.DictReader(f))
tokens=np.array([float(r['target_tokens']) for r in rows])
curves={key:np.array([float(r[key]) for r in rows]) for key in ('initial_trunk_s','recycle_s','confidence_200_s')}


def estimate(n,key):
    values=curves[key]
    # Interpolate measured sizes; extrapolate beyond 1,500 tokens with a power law.
    return float(np.interp(n,tokens,values)) if n<=tokens[-1] else float(values[-1]*(n/tokens[-1])**2.5)


cuda=[j for j in jobs if j['backend']=='cuda_pose_only']
naboo=json.loads((D/'naboo_trunk_inventory.json').read_text())
old=[j for j in jobs if j['backend']=='pytorch_import' and f"{j['members'][0].split('_')[1]}:{j['seed']}" in naboo]
trunk=sum(estimate(j['tokens'],'initial_trunk_s')+9*estimate(j['tokens'],'recycle_s') for j in cuda)
confidence=sum(estimate(j['tokens'],'confidence_200_s') for j in cuda)
old_proxy=sum(estimate(j['tokens'],'confidence_200_s')*25/30 for j in old)
logs={}
for path in P.glob('*gpu*.log'):
    if not any(x in path.name for x in ('wave1-','wave2-')):continue
    for line in path.open(errors='ignore'):
        match=re.search(r'folded (msa_[a-f0-9]+-s\d+)\s*,\s*(\d+) tokens in ([\d.]+)s',line)
        if match and 500005<=int(match[1].rsplit('-s',1)[1])<=500014:logs[match[1]]=float(match[3])
print(json.dumps(dict(cuda_bundles=len(cuda),cuda_poses=30*len(cuda),benchmarked_trunk_gpu_hours=trunk/3600,
                      benchmarked_confidence_gpu_hours=confidence/3600,ideal_3gpu_hours=(trunk+confidence)/10800,
                      original_logged_full_fold_hours_3gpu=sum(logs.values())/10800,logged_bundles=len(logs),
                      old_naboo_bundles=len(old),old_naboo_missing_poses=25*len(old),old_cuda_proxy_confidence_gpu_hours=old_proxy/3600),indent=2))
