"""Render the verified 100-step issue #36 timing report."""
import json
import statistics
from datetime import datetime
from pathlib import Path
from stage import OUT

m=json.loads((OUT/'manifest.json').read_text())
p=json.loads((OUT/'model_preflight.json').read_text())
t=json.loads((OUT/'train_summary.json').read_text())
st=json.loads((OUT/'stage_summary.json').read_text())
h=json.loads((OUT/'handoff/handoff.json').read_text())
g=[json.loads(l) for l in (OUT/'gpu_telemetry.jsonl').open()]
ss=[json.loads(l) for l in (OUT/'stage_resources.jsonl').open()]
steps=[json.loads(l) for l in (OUT/'steps.jsonl').open()]
assert t['global_steps']==len(steps)==100 and [s['step'] for s in steps]==list(range(1,101))
assert h['status']=='completed' and h['verified_after_restore'] and h['stop_guard_sha256_before']==h['stop_guard_sha256_after']
assert all(x['fold_count_delta']>=2 for x in h['new_folding_progress'].values())
assert all(row['initial_identity'] and row['frozen_unchanged'] and row['steps']==100 for row in t['rank_summaries'])
assert all(x['finite_gradients'] for r in steps for x in r['ranks'])
downtime={c:v['resumed_at']-v['gpu_ready_at'] for c,v in h['cards'].items()}
wall=max(v['resumed_at'] for v in h['cards'].values())-min(v['pause_requested_at'] for v in h['cards'].values())
vram={c:max(row['gpus'][c]['memory_mib'] for row in g) for c in h['cards']}
stage_peak=max(x['account_cores'] for x in ss); stage_ram=max(x['account_ram_gb'] for x in ss)
train_peak=max(x['account_cores'] for x in g); train_ram=max(x['account_ram_gb'] for x in g)
first10=statistics.mean(x['loss'] for x in steps[:10]);last10=statistics.mean(x['loss'] for x in steps[-10:])
grad_max=max(r['grad_norm'] for r in steps)
first=steps[0]['ranks'][0]['first_step_gradient_norms'];second=steps[1]['ranks'][0]['first_step_gradient_norms']
lines=['# Issue #36: completed 100 global optimizer steps on GPUs 3, 4 and 7','',
       '**Folding was restored and new exports verified on all three GPUs before the report was generated.** No additional training occurred.','',
       '## Timing and data coverage','',
       '| Measurement | Result |','|---|---:|',
       f'| Optimizer updates | {t["global_steps"]} |',
       f'| Trainable parameters | {t["trainable_parameters"]:,} |',
       f'| Global batch | 3 × 450 = 1,350 pose-interface examples |',
       f'| Sample | {m["selected_inputs"]} inputs, {len(m["groups"])} interfaces, {m["selected_families"]} merged families |',
       f'| Total distinct physical poses / pose-interface examples | {t["unique_physical_poses"]:,} / {t["total_pose_interface_examples"]:,} |',
       f'| Total selected residue pairs | {t["total_pairs"]:,} |',
       f'| Empty masks (zero correction) | {t["empty_poses"]:,} |',
       f'| CPU staging and manifest selection | {st["seconds"]:.2f} s |',
       f'| Separate CPU model preflight | {p["seconds"]:.2f} s |',
       f'| First 10 updates, mean inclusive step wall | {t["actual_warmup_mean_step_seconds"]*1000:.2f} ms |',
       f'| Next 90 updates, mean inclusive step wall | {t["steady_mean_step_seconds"]*1000:.2f} ms |',
       f'| Next 90 updates, median load/compute/sync wall | {t["steady_median_step_seconds"]*1000:.2f} ms |',
       f'| 100-step training loop wall (all ranks) | {t["training_loop_seconds"]:.3f} s |',
       f'| Mean throughput (100 steps) | {t["total_examples_per_second"]:,.0f} examples/s; {t["unique_poses_per_second"]:,.0f} unique poses/s |',
       f'| Steady-state throughput | {t["steady_examples_per_second"]:,.0f} examples/s |',
       f'| Distributed rank job wall (init, pre/post eval, training) | {t["job_wall_seconds"]:.2f} s |',
       f'| torchrun process wall (including launch/exit) | {h["benchmark_end"]-h["benchmark_start"]:.2f} s |',
       f'| Estimated cached-data full Train epoch, 2,262 updates | {t["estimated_full_epoch_seconds"]:.2f} s |',
       '',
       f'The full epoch definition is all 6,784 scored interfaces, each with 450 poses ({t["full_epoch_examples"]:,} pose-interface examples; {t["full_epoch_unique_poses"]:,} distinct physical poses). At three interfaces per synchronized update, ceil(6,784/3) = 2,262 updates; multiply by the measured steady loop time including staged-data load, gradient checks and synchronization. Full-epoch padding/last update is a negligible difference in this extrapolation. The full bank contains {m["full_pair_count"]:,} selected pairs, mean {m["full_pair_count"]/6784:,.0f} per interface; the pilot averaged {m["selected_pairs"]/300:,.0f}. The largest group ({m["selected_pair_quantiles"][-1]:,.0f} pairs) was included. The small staged bank has favorable recent file-cache locality. This is a cached-coordinate-geometry training estimate, not a measurement of a full epoch or CIF streaming; full preprocessing has not been run. Independent per-interface staging scaled by 6,784/300 would take about {st["seconds"]*6784/300/60:.1f} minutes one time at the measured CPU rate, and reuse of parsed poses across reference interfaces could lower this cost. Only the 300 pilot geometry groups were staged.',
       '',
       '## GPU memory','',
       '| GPU | PyTorch peak allocated (MiB) | Peak reserved (MiB) | Sampled device used incl. holder (MiB) | GPU idle/borrowed (s) |',
       '|---|---:|---:|---:|---:|']
for card,r in zip(('3','4','7'),t['rank_summaries'],strict=True):
    lines.append(f'| {card} | {r["peak_allocated_mib"]:.0f} | {r["peak_reserved_mib"]:.0f} | {vram[card]} | {downtime[card]:.1f} |')
lines+=['',f'Total pause-request to last resumed parent wall time: {wall:.1f}s; sum of card idle/borrowed intervals {sum(downtime.values()):.1f} GPU-seconds. No folding worker was killed; all 30 coordinates and 30 score files were verified at each draining boundary. All original parents were resumed and each card logged two additional folds (one drained export, then at least one new export). The original 20-seed guard remained active with an identical SHA-256.','',
        '## Loss and gradient checks','',
        f'- Exact step-zero equality to shipped iPTM on all ranks; frozen checkpoint-derived buffers bitwise unchanged. CPU native one-hot projection difference {p["max_native_projection_difference"]:.1g}. Every staged per-pose pair count matches the #34 cache; native representative fallback count {st["representative_fallbacks"]}.',
        f'- Same fixed three-interface Train batch loss: {t["initial_fixed_batch_loss"]:.8f} before and {t["final_fixed_batch_loss"]:.8f} after (+{100*(t["final_fixed_batch_loss"]/t["initial_fixed_batch_loss"]-1):.2f}%). No extra optimizer updates. This short pilot validates execution, and does not demonstrate an optimization gain.',
        f'- First-ten training-batch average {first10:.6f}; last-ten {last10:.6f}. Different interfaces are used and these are not a matched evaluation.',
        f'- All losses and gradients finite. At step 1, readout weight grad norm {first["readout.weight"]:.6g}; gate/value/out weight grad norms all 0, expected from zero readout. After the first optimizer update (step 2), gate {second["gate.weight"]:.6g}, value {second["value.weight"]:.6g}, out {second["out.weight"]:.6g}, readout {second["readout.weight"]:.6g}. All gate, value, out and other trainable weights changed by the end.',
        f'- Max pre-clipping global gradient norm {grad_max:.3f}. Gradient clipping at 1.0 was active; this is a correctness/timing result, not evidence that the chosen LR is optimal.',
        '',
        '## Resources and restoration','',
        f'- Peak sampled account CPU/RAM during staging {stage_peak:.1f} cores / {stage_ram:.1f} GB, during training {train_peak:.1f} cores / {train_ram:.1f} GB. Minimum sampled free host CPU cores {min([x["host_free_cores"] for x in ss]+[x["host_free_cores"] for x in g]):.1f}.',
        f'- Folding service main PID stayed {h["before"]["service_main_pid"]}; project workers remained {", ".join(str(v["worker_pid"]) for v in h["cards"].values())}. The 20-seed stop guard hash remained `{h["stop_guard_sha256_before"]}`. New exporter PIDs are in handoff.json.',
        '- GPU job ended successfully after exactly 100 synchronized steps. Folding restored and verified before this report. No follow-on training launched.','']
(OUT/'REPORT.md').write_text('\n'.join(lines))
print('\n'.join(lines),flush=True)
