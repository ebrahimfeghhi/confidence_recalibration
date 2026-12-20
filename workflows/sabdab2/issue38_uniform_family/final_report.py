"""Audit the completed fixed 50-epoch schedule and summarize final Train/Val results."""
import json
from pathlib import Path
from collections import Counter
import hashlib
import numpy as np
import pandas as pd
import torch

from prepare import OUT,EPOCHS,DRAWS,KEY,sha
from train38 import ready,METRICS,STEPS

def main():
    info,tr,va,schedule=ready()
    completion=json.loads((OUT/'completion.json').read_text())
    handoff=json.loads((OUT/'handoff/handoff.json').read_text())
    assert completion['epochs']==EPOCHS and completion['actual_draws']==EPOCHS*DRAWS and completion['global_steps']==EPOCHS*STEPS
    assert completion['frozen_unchanged'] and handoff['status']=='completed' and handoff['verified_after_restore']
    assert handoff['stop_guard_sha256_before']==handoff['stop_guard_sha256_after']
    assert set(handoff['cards'])=={'3','4','7'}
    assert all(v['fold_count_delta']>=2 for v in handoff['new_folding_progress'].values()) or handoff.get('natural_stop')
    timings=[];all_metrics=[]
    for ep in range(EPOCHS+1):
        rec=json.loads((OUT/'epochs'/f'epoch{ep:03d}.json').read_text())
        assert rec['epoch']==ep and rec['actual_draws']==(0 if ep==0 else DRAWS)
        assert rec['global_optimizer_steps']==ep*STEPS
        if ep:assert rec['schedule_epoch_sha256']==hashlib.sha256(schedule[ep-1].tobytes()).hexdigest()
        cp=OUT/'checkpoints'/f'epoch{ep:03d}.pt';assert cp.is_file() and cp.stat().st_size>0
        timings.append({k:v for k,v in rec.items() if k!='metrics'})
        for split,idx in [('Train',tr),('Val',va)]:
            df=pd.read_csv(OUT/'eval'/f'epoch{ep:03d}_{split}.csv.gz',keep_default_na=False,dtype={k:str for k in KEY},
                           na_values={'spearman':['']})
            assert len(df)==len(idx) and df[KEY].values.tolist()==idx[KEY].values.tolist()
            assert not df.duplicated(KEY).any()
            assert np.isfinite(df[[m for m in METRICS if m!='spearman']].to_numpy(float)).all()
            for w,v in rec['metrics'][split].items():all_metrics.append(dict(epoch=ep,split=split,weighting=w,**v))
    initial=torch.load(OUT/'checkpoints/epoch000.pt',map_location='cpu',weights_only=True)
    final=torch.load(OUT/'checkpoints/epoch050.pt',map_location='cpu',weights_only=True)
    assert initial['global_step']==0 and final['global_step']==EPOCHS*STEPS
    frozen=['bin_weight','continuous_weight','lower','upper']
    assert all(torch.equal(initial['model'][k],final['model'][k]) for k in frozen)
    assert all(v.isfinite().all() for v in final['model'].values())
    opt=final['optimizer']['state'];assert opt and all(int(v['step'].item())==EPOCHS*STEPS for v in opt.values())
    real=schedule[schedule>=0]
    family=Counter(tr.iloc[real].merged_group)
    draws=dict(total=len(real),unique_interfaces=len(np.unique(real)),unique_inputs=tr.iloc[real].input_id.nunique(),
               families_sampled=len(family),min_family_draws=min(family.values()),max_family_draws=max(family.values()),
               mean_family_draws=float(np.mean(list(family.values()))))
    assert len(real)==EPOCHS*DRAWS
    metrics=pd.DataFrame(all_metrics);times=pd.DataFrame(timings)
    g=[json.loads(l) for l in (OUT/'gpu_telemetry.jsonl').open()]
    gpu_max={card:max(x['gpus'][card]['memory_mib'] for x in g) for card in ('3','4','7')}
    report=dict(epochs=EPOCHS,global_steps=EPOCHS*STEPS,draws=draws,pose_interface_examples=EPOCHS*DRAWS*450,
                cpu_peak=max(x['account_cores'] for x in g),ram_peak_gb=max(x['account_ram_gb'] for x in g),
                minimum_free_cpu=min(x['host_free_cores'] for x in g),gpu_peak_sampled_mib=gpu_max,
                training_wall_seconds=handoff['benchmark_end']-handoff['benchmark_start'],
                folding_paused_wall_seconds=max(x['resumed_at'] for x in handoff['cards'].values())-min(x['pause_requested_at'] for x in handoff['cards'].values()),
                mean_training_seconds=float(times.loc[times.epoch>0,'training_seconds'].mean()),
                mean_train_eval_seconds=float(times.loc[times.epoch>0,'train_eval_seconds'].mean()),
                mean_val_eval_seconds=float(times.loc[times.epoch>0,'val_eval_seconds'].mean()),
                checkpoints=51,full_evaluations_per_split=51,optimizer_steps_verified=EPOCHS*STEPS,
                frozen_checkpoint_buffers_bitwise_equal=True,folding_restored=True)
    from prepare import atomic_json
    atomic_json(OUT/'final_audit.json',report)
    lines=['# Issue #38: 50-epoch uniform-family run completed','',
           'All 50 epochs and the complete epoch-zero and end-of-epoch evaluations finished. Folding was restored and verified before this report. The final checkpoint is epoch 50. No validation-based checkpoint selection or continuation was performed.','',
           '| Quantity | Result |','|---|---:|',
           f'| Real interface draws | {draws["total"]:,} |',f'| Global optimizer steps | {EPOCHS*STEPS:,} |',
           f'| Training pose-interface examples | {report["pose_interface_examples"]:,} |',
           f'| Unique interfaces sampled across run | {draws["unique_interfaces"]:,} of 6,784 |',
           f'| Unique inputs sampled | {draws["unique_inputs"]:,} of 2,135 |',
           f'| Family draw count min / mean / max | {draws["min_family_draws"]} / {draws["mean_family_draws"]:.1f} / {draws["max_family_draws"]} |',
           f'| Mean Train epoch time | {report["mean_training_seconds"]:.2f}s |',
           f'| Mean full Train evaluation | {report["mean_train_eval_seconds"]:.2f}s |',
           f'| Mean full Val evaluation | {report["mean_val_eval_seconds"]:.2f}s |',
           f'| Complete distributed job | {report["training_wall_seconds"]/60:.2f} min |',
           f'| Folding pause wall | {report["folding_paused_wall_seconds"]/60:.2f} min |',
           f'| Restartable checkpoints | {report["checkpoints"]} including epoch zero |',
           '',
           '## Fixed final checkpoint vs shipped','',
           '| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for split in ('Train','Val'):
        for w in ('equal_family','equal_input'):
            for ep in (0,50):
                r=metrics[(metrics.split==split)&(metrics.weighting==w)&(metrics.epoch==ep)].iloc[0]
                lines.append(f'| {split} | {w} | {ep} | {r.centered_mse:.5f} | {r.top1_dockq:.4f} | {100*r["success_0.23"]:.2f}% | {100*r["success_0.49"]:.2f}% | {100*r["success_0.80"]:.2f}% | {r.spearman:.4f} |')
    lines+=['','## Verification and resources','',
            '- Exactly 6,784 actual interface draws and 2,262 global optimizer steps in every epoch. Two zero-weight final padding slots per epoch were excluded from counts and online loss. Final AdamW step counters all equal 113,100.',
            '- All 51 full evaluations on each split checked for identical, unique ordered interface keys. Val includes all 1,029 scored interfaces; one of its 364 input instances has no native-contact target.',
            '- Frozen checkpoint buffers bitwise equal from epoch zero to epoch 50. Final model parameters finite.',
            f'- Peak sampled aggregate RAM {report["ram_peak_gb"]:.1f} GB and CPU {report["cpu_peak"]:.1f} cores; minimum host free CPU {report["minimum_free_cpu"]:.1f}. Sampled device memory peaks including holders: {gpu_max}.',
            f'- Original folding service and workers restored, stop guard unchanged, fresh export progress on all cards: {handoff["new_folding_progress"]}.',
            f'- Final checkpoint: `{completion["final_checkpoint"]}`. All checkpoint weights remain on Alderaan. Complete metrics, plots and schedule in this branch.',
            '']
    (OUT/'FINAL_REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines),flush=True)


if __name__=='__main__':main()
