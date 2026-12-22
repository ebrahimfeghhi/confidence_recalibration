"""Write matched per-input and grouped pose-count timing comparisons."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(root, mode):
    timings = {}
    for backend in ('cuda','anthropic'):
        archive = root/'records'/backend
        receipt_dir = archive if archive.is_dir() else root/'results'/backend/mode
        for path in receipt_dir.glob('*/*/complete.json'):
            result = json.loads(path.read_text())
            key = (result['input_id'],result['poses'])
            timings.setdefault(key,{})[backend] = result
    pairs = []
    for key, records in sorted(timings.items()):
        if set(records) != {'cuda','anthropic'}:
            continue
        cuda, official = records['cuda'], records['anthropic']
        for field in ('input_id','actual_tokens','target_tokens','poses','steps','cycles','seed','gpu_uuid'):
            assert cuda[field] == official[field], (key,field)
        row = {field: cuda[field] for field in ('input_id','target_tokens','actual_tokens','poses','steps','cycles','seed','gpu_uuid')}
        for backend, result in records.items():
            for field in ('trunk_s','sampler_s','conf_s','compute_stage_sum_s','wall_seconds','peak_process_mib_sampled'):
                row[f'{backend}_{field}'] = result[field]
        row['anthropic_full_forward_s'] = official['fwd_s']
        row['anthropic_predict_s'] = official['total_s']
        row['anthropic_batch_wall_s'] = official['group_wall_seconds']
        row['anthropic_batch_size'] = official['group_size']
        row['anthropic_peak_reserved_gib'] = official['reserved_gib']
        row['anthropic_disabled_levers'] = official['disabled_levers']
        row['cuda_initial_trunk_s'] = cuda['initial_trunk_ms']/1000
        row['cuda_recycle_s'] = cuda['recycle_update_ms']/1000
        row['cuda_vs_official_stage_sum_speedup'] = official['compute_stage_sum_s']/cuda['compute_stage_sum_s']
        pairs.append(row)
    if not pairs:
        raise RuntimeError('No complete matched conditions yet.')
    write_csv(root/f'comparison_{mode}.csv',pairs)
    groups = []
    metrics = ['cuda_trunk_s','cuda_sampler_s','cuda_conf_s','cuda_compute_stage_sum_s','anthropic_trunk_s','anthropic_sampler_s','anthropic_conf_s','anthropic_compute_stage_sum_s','anthropic_full_forward_s','cuda_wall_seconds','anthropic_predict_s','cuda_vs_official_stage_sum_speedup']
    for size, poses in sorted({(r['target_tokens'],r['poses']) for r in pairs}):
        rows = [r for r in pairs if (r['target_tokens'],r['poses'])==(size,poses)]
        group = {'target_tokens':size,'poses':poses,'n':len(rows)}
        for metric in metrics:
            values = [r[metric] for r in rows]
            group[f'{metric}_mean'] = mean(values)
            group[f'{metric}_sd'] = stdev(values) if len(values)>1 else ''
        groups.append(group)
    write_csv(root/f'comparison_{mode}_summary.csv',groups)
    print(f'{len(pairs)}/108 matched input and pose-count conditions.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--mode',choices=['fast','exact','big'],default='fast')
    args=parser.parse_args()
    compare(args.root,args.mode)
