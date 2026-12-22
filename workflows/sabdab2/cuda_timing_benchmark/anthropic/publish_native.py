"""Collect the verified native sweep, partial official-kit pilot and reproducibility evidence."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean


def publish(source,destination):
    state=json.loads((source/'handoff/state.json').read_text())
    resumed=json.loads((source/'handoff/resume_verified.json').read_text())
    assert state['status']=='complete' and state['restored']
    assert resumed['state']=='bioemu2_running' and {w['card'] for w in resumed['workers']}=={3,4,7}
    assert all(w['predictions']>0 for w in resumed['workers'])
    assert len(list((source/'results/cuda/fast').glob('*/*/complete.json')))==108
    results=destination/'results'
    results.mkdir(parents=True,exist_ok=True)
    for name in ('README.md','run.py','run_parallel.py','handoff.py','reuse_native30.py','compare.py','plot_native.py','publish_native.py'):
        shutil.copy2(source/name,destination/name)
    for name in ('cuda_pose_count_timings.csv','cuda_pose_count_summary.csv','cuda_pose_count_scaling.png','cuda_pose_count_vs_recycle.png','comparison_fast.csv','comparison_fast_summary.csv'):
        shutil.copy2(source/name,results/name)
    rows=list(csv.DictReader((results/'cuda_pose_count_timings.csv').open()))
    summary=list(csv.DictReader((results/'cuda_pose_count_summary.csv').open()))
    assert len(rows)==108 and len(summary)==36 and all(int(row['n'])==3 for row in summary)
    for input_id in {r['input_id'] for r in rows}:
        group=[r for r in rows if r['input_id']==input_id]
        assert len(group)==6
        assert len({r['pair_sha256'] for r in group})==1 and len({r['single_sha256'] for r in group})==1, input_id
    for backend in ('cuda','anthropic'):
        for marker in sorted((source/'results'/backend/'fast').glob('*/*/complete.json')):
            record=json.loads(marker.read_text())
            out=results/'records'/backend/record['input_id']/str(record['poses'])
            out.mkdir(parents=True,exist_ok=True)
            shutil.copy2(marker,out/'complete.json')
            shutil.copy2(record['log'],out/'run.log')
    for name in ('state.json','resume_verified.json'):
        shutil.copy2(source/'handoff'/name,results/name)
    pilot=list(csv.DictReader((results/'comparison_fast.csv').open()))
    assert len(pilot)==3
    cuda=mean(float(r['cuda_compute_stage_sum_s']) for r in pilot)
    official=mean(float(r['anthropic_compute_stage_sum_s']) for r in pilot)
    elapsed=(state['benchmark_end']-state['benchmark_start'])/60
    restore=(resumed['time']-state['benchmark_end'])/60
    gpu_mem_missing=sum(float(r['peak_process_mib_sampled'])==0 for r in rows)
    peak_ram=max(float(row['peak_account_ram_bytes'])/1e9 for row in rows)
    peak_cores=max(float(row['peak_account_cpu_cores']) for row in rows)
    min_free=min(float(row['min_host_free_cores']) for row in rows)
    report=[
        '# 20-step CUDA pose-count scaling', '',
        'Both backends first completed a matched 250-token, five-pose pilot on the same three complexes. The Anthropic Fast compatibility configuration used the official kit’s documented ablation option to disable `blk2_block_path`, `blk2_chunked_k2b`, and `k2b_flash_triattention` for sm120; LayerNorm used the kit’s PyTorch fallback. This tests the compatible subset of the kit on these cards. The reported paper speedups used other hardware.', '',
        f'The pilot mean compute-stage sum was {cuda:.3f} s for native CUDA and {official:.3f} s for the compatible Anthropic configuration. At the user’s direction, the remaining sweep used CUDA only. The verified existing 30-pose, 20-step results were reused for the same 18 inputs; the other five pose counts were timed using the same CUDA backend, frozen features and seed.', '',
        '## Results', '',
        'The time below is diffusion alone (seconds), excluding confidence and trunk computation. Each cell averages three distinct complexes. All conditions use 20 denoising steps.', '',
        '| Target tokens | 5 poses | 10 poses | 15 poses | 20 poses | 25 poses | 30 poses |', '|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for target in sorted({int(row['target_tokens']) for row in summary}):
        items=sorted([row for row in summary if int(row['target_tokens'])==target],key=lambda row:int(row['poses']))
        report.append('| '+str(target)+' | '+' | '.join(f"{float(row['sampler_s_mean']):.3f}" for row in items)+' |')
    report.extend(['','![CUDA pose-count scaling](cuda_pose_count_scaling.png)','','![Recycling and diffusion on the same scale](cuda_pose_count_vs_recycle.png)','','## Verification','',
                   f'- All 108 input/pose-count conditions completed (18 inputs × six pose counts), with the requested sample files verified or imported from the previous validated native benchmark. For every input, both the pair and single trunk tensor SHA-256 digests agree across all six pose counts.',
                   f'- The final CUDA-only benchmark phase took {elapsed:.2f} minutes across three cards and BioEmu2 was verified running on all three {restore:.2f} minutes afterward.',
                   f'- Peak sampled account RAM was {peak_ram:.1f} GB, maximum sampled CPU use was {peak_cores:.1f} cores and minimum available host cores was {min_free:.1f}.',
                   f'- NVML polling did not observe the native GPU process in {gpu_mem_missing} short timing conditions. These are recorded as zero in the raw measurements and excluded from memory summary means. Timing measurements are from the synchronized native timers.',
                   '- Prior launch attempts reveal the unsupported optimization routes; the measured pilot is from the compatible, active kit configuration. No stock fallback was used as an official optimization measurement.', '',
                   '## Reproduce', '',
                   'From the parent benchmark folder, run `python plot_native.py results` to recreate the two figures and CSVs, or `python compare.py results --mode fast` to recreate the three matched pilot rows. The scripts read the archived per-condition `complete.json` receipts and use pandas and Matplotlib for plotting. The frozen input manifest and CPU setup verification are in the parent directory.', '',
                   '- `cuda_pose_count_timings.csv`: raw condition measurements.',
                   '- `cuda_pose_count_summary.csv`: grouped means and sample standard deviations.',
                   '- `comparison_fast.csv` and `comparison_fast_summary.csv`: three valid matched pilot observations.',
                   '- `records/`: individual receipts and native or official inference logs.',
                   '- `state.json` and `resume_verified.json`: final GPU handoff and restoration evidence.',''])
    (results/'README.md').write_text('\n'.join(report))
    print('\n'.join(report[:19]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    args=parser.parse_args()
    publish(args.source,args.destination)
