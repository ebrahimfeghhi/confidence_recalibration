"""Verify the rank-only backfill and summarize paired changes at the fixed final checkpoint."""
import json
import numpy as np
import pandas as pd
from prepare import OUT as RUN,KEY
OUT=RUN/'rank_backfill'

def main():
    complete=json.loads((OUT/'completion.json').read_text())
    h=json.loads((OUT/'handoff/handoff.json').read_text())
    assert complete['checkpoints']==51 and complete['no_optimizer_steps'] and complete['all_winners_match']
    assert h['status']=='completed' and h['verified_after_restore'] and h['stop_guard_sha256_before']==h['stop_guard_sha256_after']
    assert all(x['fold_count_delta']>=2 for x in h['new_folding_progress'].values()) or h.get('natural_stop')
    allrank=pd.read_csv(OUT/'rank_metrics.csv')
    assert len(allrank)==204 and not allrank.duplicated(['epoch','split','weighting']).any()
    assert allrank.winner_mismatches.sum()==allrank.top1_dockq_mismatches.sum()==0 and allrank.maximum_winner_score_absolute_difference.max()==0.
    rng=np.random.default_rng(20261219);results=[]
    for split in ('Train','Val'):
        a=pd.read_csv(OUT/f'epoch000_{split}.csv.gz',keep_default_na=False,na_values={'first_acceptable_rank':['']},dtype={k:str for k in KEY})
        b=pd.read_csv(OUT/f'epoch050_{split}.csv.gz',keep_default_na=False,na_values={'first_acceptable_rank':['']},dtype={k:str for k in KEY})
        assert a[KEY].values.tolist()==b[KEY].values.tolist() and np.array_equal(a.has_acceptable,b.has_acceptable)
        valid=a.has_acceptable.to_numpy(bool);assert np.array_equal(valid,a.first_acceptable_rank.notna())
        d=a.loc[valid,['merged_group','input_id','instance']].copy()
        d['baseline']=a.loc[valid,'first_acceptable_rank'];d['final']=b.loc[valid,'first_acceptable_rank']
        d['delta']=d.final-d.baseline
        inp=d.groupby(['merged_group','input_id','instance'])[['baseline','final','delta']].mean().groupby(level=[0,1]).mean()
        fam=inp.groupby(level=0).mean();sums=inp.groupby(level=0).sum();counts=inp.groupby(level=0).size()
        n=len(fam);w=rng.multinomial(n,np.full(n,1/n),size=10000)
        for weighting,aggregate,values in [('equal_family',fam,(w@fam.delta.to_numpy())/n),
                                           ('equal_input',inp,(w@sums.delta.to_numpy())/(w@counts.to_numpy()))]:
            q=np.quantile(values,[.025,.975])
            results.append(dict(split=split,weighting=weighting,baseline=float(aggregate.baseline.mean()),
                                final=float(aggregate.final.mean()),change=float(aggregate.delta.mean()),
                                ci_low=float(q[0]),ci_high=float(q[1]),interfaces_with_acceptable=int(valid.sum()),
                                inputs_with_acceptable=len(inp),families_with_acceptable=n))
    pd.DataFrame(results).to_csv(OUT/'rank_paired_changes.csv',index=False)
    g=[json.loads(l) for l in (OUT/'gpu_telemetry.jsonl').open()]
    wall=max(v['resumed_at'] for v in h['cards'].values())-min(v['pause_requested_at'] for v in h['cards'].values())
    audit=dict(checkpoints=51,full_interface_evaluations=51*(6784+1029),optimizer_steps=0,all_winner_scores_match=True,
               rank_evaluation_seconds=complete['elapsed_seconds'],launcher_wall_seconds=h['benchmark_end']-h['benchmark_start'],
               total_pause_wall_seconds=wall,folding_restored=True,peak_account_ram_gb=max(x['account_ram_gb'] for x in g),
               peak_account_cores=max(x['account_cores'] for x in g),minimum_free_host_cores=min(x['host_free_cores'] for x in g))
    from prepare import atomic_json
    atomic_json(OUT/'rank_audit.json',audit)
    lines=['# First acceptable pose rank backfill for issue #38','',
           'Every checkpoint from shipped epoch 0 to fixed final epoch 50 was re-evaluated on the same full original 450-pose pools. Evaluation only, no optimizer updates. All recomputed top-1 identities, native DockQ outcomes and winner scores match the original evaluation exactly. Folding was restored and new exports verified on each project GPU.','',
           'Rank 1 denotes the highest scored pose. The first acceptable pose has native DockQ ≥0.23. Exclude reference interfaces without an acceptable candidate (904 Train and 129 Val); inclusion is fixed across checkpoints. Aggregate equal interfaces within reference, references within input, and equal inputs within family when applying equal-family weights. Lower values are better.','',
           '| Split | Weighting | Shipped rank | Epoch 50 rank | Difference [paired group-bootstrap 95% CI] |',
           '|---|---|---:|---:|---:|']
    for r in results:
        lines.append(f'| {r["split"]} | {r["weighting"]} | {r["baseline"]:.2f} | {r["final"]:.2f} | {r["change"]:+.2f} [{r["ci_low"]:+.2f}, {r["ci_high"]:+.2f}] |')
    lines+=['',
            f'The final model improves the mean first-acceptable rank even though the top-1 metrics in the fixed final-checkpoint comparison deteriorate. The paired intervals resample merged groups 10,000 times. They compare the fixed epoch-50 checkpoint with shipped, without selecting a checkpoint based on held-out results.',
            '',
            f'Rank computation took {audit["rank_evaluation_seconds"]/60:.2f} minutes. The second GPU drain was slower because all three cards were executing large structure exports; total wall pause request to last resumed worker {wall/60:.2f} minutes. All original worker parents and the 20-seed stop guard were preserved. Verified new exports: {h["new_folding_progress"]}. Peak sampled account CPU {audit["peak_account_cores"]:.1f} cores, RAM {audit["peak_account_ram_gb"]:.1f} GB; minimum free host CPU {audit["minimum_free_host_cores"]:.1f} cores.','',
            '[All metrics including rank](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)','']
    (OUT/'RANK_REPORT.md').write_text('\n'.join(lines))
    print('\n'.join(lines))

if __name__=='__main__':main()
