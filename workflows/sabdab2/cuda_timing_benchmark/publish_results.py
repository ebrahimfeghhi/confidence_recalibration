"""Collect completed benchmark evidence in the dedicated review worktree."""
import argparse
import csv
import json
from pathlib import Path
import shutil


def collect(source, destination):
    state=json.loads((source/'handoff/state.json').read_text())
    resumed=json.loads((source/'handoff/resume_verified.json').read_text())
    assert state['status']=='complete' and state['restored']
    assert resumed['state']=='bioemu2_running' and {w['card'] for w in resumed['workers']}=={3,4,7}
    assert all(w['predictions']>0 for w in resumed['workers'])
    rows=list(csv.DictReader((source/'timings.csv').open()))
    assert len(rows)==36 and len({r['input_id'] for r in rows})==18
    checks=list(csv.DictReader((source/'trunk_consistency.csv').open()))
    assert len(checks)==18 and all(float(r['pair_relative_l2'])<=.002 and float(r['single_relative_l2'])<=.002 for r in checks)
    result=destination/'results'
    result.mkdir(parents=True,exist_ok=True)
    for name in ('README.md','run.py','run_parallel.py','handoff.py','plot.py'):
        shutil.copy2(source/name,destination/name)
    for name in ('timings.csv','summary.csv','recycling_summary.csv','trunk_consistency.csv','timing_seconds_summary.csv','cuda_timing.png','cuda_recycle_vs_diffusion.png'):
        shutil.copy2(source/name,result/name)
    for p in sorted((source/'results').glob('*/complete.json')):
        target=result/'native_logs'/p.parent.name
        target.mkdir(parents=True,exist_ok=True)
        for name in ('complete.json','fold_20.log','fold_200.log'):
            shutil.copy2(p.parent/name,target/name)
    for p in sorted(source.glob('gpu_environment_rep*.json')):
        env=json.loads(p.read_text())
        # Avoid including unrelated processes from the full-server nvidia-smi snapshot.
        env.pop('nvidia_smi',None)
        (result/p.name).write_text(json.dumps(env,indent=2)+'\n')
    for name in ('state.json','resume_verified.json'):
        shutil.copy2(source/'handoff'/name,result/name)
    for p in (source/'parallel_logs').glob('*.log'):
        shutil.copy2(p,result/p.name)
    table=list(csv.DictReader((source/'timing_seconds_summary.csv').open()))
    exact=sum(r['pair_exact']=='True' and r['single_exact']=='True' for r in checks)
    max_pair=max(float(r['pair_relative_l2']) for r in checks)
    max_single=max(float(r['single_relative_l2']) for r in checks)
    peak_ram=max(float(r['peak_account_ram_bytes'])/1e9 for r in rows)
    cores=max(float(r['peak_account_cpu_cores']) for r in rows)
    free=min(float(r['min_host_free_cores']) for r in rows)
    elapsed=(state['benchmark_end']-state['benchmark_start'])/60
    restore=(resumed['time']-state['benchmark_end'])/60
    content=['# CUDA Protenix timing results', '', 'The benchmark measured three distinct Train complexes at each of six target token counts, with 30 poses per input at 20 and 200 denoising steps. Both conditions replayed identical features and the same initial seed. Each condition had one initial trunk pass and one additional recycling update. All runs were made on an exclusive NVIDIA RTX PRO 6000 Blackwell Server Edition GPU, with both conditions for a complex assigned to the same card.', '', '## Results', '', 'Times are means in seconds over three distinct complexes. Confidence readout is reported separately from diffusion. The combined total after trunk computation is the sum of diffusion and confidence.', '', '| Target tokens | Actual tokens | Initial pass | One recycle | Diffusion (20) | Diffusion (200) | Confidence (20) | Confidence (200) | Combined (20) | Combined (200) |', '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        cells=[r['target_tokens'],f"{r['actual_token_min']}–{r['actual_token_max']}"]+[f'{float(r[k]):.2f}' for k in ('initial_trunk_s','recycle_s','diffusion_20_s','diffusion_200_s','confidence_20_s','confidence_200_s','post_trunk_20_s','post_trunk_200_s')]
        content.append('| '+' | '.join(cells)+' |')
    content+=['', '![CUDA timing curves](cuda_timing.png)', '', '![Recycling versus 20-step diffusion](cuda_recycle_vs_diffusion.png)', '', 'To regenerate both figures from the saved measurements, run `python plot.py results` from the benchmark folder (requires pandas and Matplotlib).', '', 'Error bars are sample standard deviations across the three independent inputs. The recycling mean combines the two technical repeats per input before aggregating across inputs.', '', '## Verification and resource use', '', f'- All 36 timing conditions completed. Exact final pair and single tensor agreement held for {exact}/18 input pairs. Maximum relative L2 differences were {max_pair:.6g} for the pair and {max_single:.6g} for the single tensor.', f'- The benchmark phase took {elapsed:.2f} minutes on the three cards, including readiness checks, initialization, exports, capture validation and I/O. BioEmu2 was verified running again on GPUs 3, 4 and 7 {restore:.2f} minutes after the benchmark finished.', f'- Peak sampled account RAM was {peak_ram:.1f} GB, maximum sampled account CPU use was {cores:.1f} cores, and minimum available host cores was {free:.1f}.', '- An initial launch refused the reserved folding locks and restored BioEmu2 without producing any timing records. The retry verified the exact suspended lock owners before running. The refusal had no effect on the measured scientific conditions.', '', '## Files', '', '- `timings.csv`: per-input per-condition stage timings, GPU memory and resource samples.', '- `summary.csv`: condition-level means, sample standard deviations and extrema.', '- `recycling_summary.csv`: independent-input initial and recycling summaries.', '- `timing_seconds_summary.csv`: compact summary in seconds, including speedup and memory estimates.', '- `trunk_consistency.csv`: final pair and single tensor comparison for both conditions.', '- `native_logs/`: the original native timing logs and committed per-input records.', '- `gpu_environment_rep*.json`: assigned GPU identity and hardware metadata.', '- `state.json` and `resume_verified.json`: queue handoff and resumed BioEmu2 evidence.', '- `replicate*.log`: benchmark worker progress.', '']
    (result/'README.md').write_text('\n'.join(content))
    print('\n'.join(content[:len(table)+12]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('destination',type=Path)
    arguments=parser.parse_args()
    collect(arguments.source,arguments.destination)
