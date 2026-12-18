"""Summarize approved pilot without loading the GPU model or raw coordinates."""
import json
from pathlib import Path
import numpy as np

from metrics import summarize_replicas

ROOT=Path.home()/'bioemu2-issue24'
HERE=Path(__file__).resolve().parent
OUTPUT=ROOT/'pilot-results'


def summarize():
    report={'status':None,'full':{},'missing_trajectories':[]}
    if (OUTPUT/'handoff.json').exists():
        report['handoff']=json.loads((OUTPUT/'handoff.json').read_text())
        report['status']=report['handoff']['status']
    for mode,count in [('smoke',1),('full',3)]:
        items={}
        for pose in ('good','bad'):
            items[pose]=[]
            for replica in range(count):
                file=OUTPUT/f'{mode}-r{replica}-{pose}.json'
                if file.exists():items[pose].append(json.loads(file.read_text()))
                elif mode=='full':report['missing_trajectories'].append({'pose':pose,'replica':replica,'missing_post_start_frames':70})
        report[mode+'_runs']=items
        if mode=='full' and all(len(r)==count for r in items.values()):
            for pose,replicas in items.items():
                results={}
                for mask in replicas[0]['irmsd_angstrom']:
                    values=[x['irmsd_angstrom'][mask][1:] for x in replicas]
                    results[mask]=summarize_replicas(values)
                    valid_only=[np.asarray(value)[np.asarray(replica['physicality_passed'][1:])] for value,replica in zip(values,replicas)]
                    results[mask]['valid_only_frame_counts']=[len(v) for v in valid_only]
                    results[mask]['valid_only_replica_means']=[float(v.mean()) if len(v) else None for v in valid_only]
                report['full'][pose]=results
            report['signed_mean_good_minus_bad']={mask:report['full']['good'][mask]['replica_averaged_mean']-report['full']['bad'][mask]['replica_averaged_mean'] for mask in report['full']['good']}
    for pattern in ('smoke-r*-complete.json','full-r*-complete.json'):
        report[pattern]=[json.loads(p.read_text()) for p in sorted(OUTPUT.glob(pattern))]
    telemetry=OUTPUT/'telemetry.jsonl'
    if telemetry.exists():
        samples=[json.loads(line) for line in telemetry.read_text().splitlines()]
        if samples:
            report['telemetry']={'samples':len(samples),'max_account_ram_bytes':max(s['account_ram'] for s in samples),
                                 'max_account_cpu_cores':max(s['account_cpu_cores'] for s in samples),
                                 'max_workspace_bytes':max(s['workspace_bytes'] for s in samples),
                                 'max_output_bytes':max(s['output_bytes'] for s in samples),
                                 'peak_gpu_memory_mib':{card:max(s['cards'][card]['memory_mib'] for s in samples if card in s['cards']) for card in sorted({c for s in samples for c in s['cards']})}}
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':summarize()
