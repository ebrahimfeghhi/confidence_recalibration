"""Summarize all-contact capping and compare contact-feature preferences with observed acceptability."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
KEY=['folder','graph','seed','pose','archived_score']
trials=pd.read_csv(OUT/'pool-trials.csv')
pool=pd.read_csv(OUT/'pool-poses.csv.gz')
scores=pd.read_csv(OUT/'capped-scores.csv')
# Text round trips can alter the last float digit, so join on pose identity and verify scores separately.
merged=pool.merge(scores,on=KEY[:-1],validate='many_to_one',suffixes=('','_check'))
assert len(merged)==len(pool) and np.allclose(merged.archived_score,merged.archived_score_check,atol=1e-10,rtol=1e-10)
rows=[]
for i,g in merged.groupby('trial'):
    g=g.sort_values(['seed','pose'])
    before=g.iloc[g.archived_score.argmax()]
    after=g.iloc[g.capped_score.argmax()]
    positive=g.q.to_numpy()>=.23
    good,bad=np.where(positive)[0],np.where(~positive)[0]
    better_score=g.archived_score.to_numpy()[good,None]-g.archived_score.to_numpy()[None,bad]
    row=dict(trial=i,original_hit=before.q>=.23,capped_hit=after.q>=.23,original_q=before.q,capped_q=after.q,
             changed_pose=(before.seed,before.pose)!=(after.seed,after.pose),
             changed_inputs=(g.clashes>0).sum())
    for feat,direction in [('max_vdw',-1),('clashes',-1),('area',1),('contacts',1)]:
        delta=direction*(g[feat].to_numpy()[good,None]-g[feat].to_numpy()[None,bad])
        row[feat+'_acceptable_has_favored_value']=((delta>0)+.5*(delta==0)).mean()
        # Pairs whose features differ: agreement between DeepRank and the feature-based ordering.
        informative=(delta!=0)&(better_score!=0)
        row[feat+'_deep_agrees']=((delta*better_score)[informative]>0).mean() if informative.any() else np.nan
    rows.append(row)
a=trials.merge(pd.DataFrame(rows),on='trial',validate='one_to_one')
assert a.hit.eq(a.original_hit).all() and len(a)==len(trials)
a.to_csv(OUT/'clash-test-trials.csv',index=False)
a['flipped']=a.capped_hit!=a.original_hit
a['dq_change']=a.capped_q-a.original_q
print(a.groupby(['route','hit']).agg(n=('hit','size'),flips=('flipped','sum'),winner_changed=('changed_pose','mean'),
                 n_changed_inputs=('changed_inputs','median'),dq_gain=('dq_change','mean')).round(3))
cols=[c for c in a if c.endswith('favored_value') or c.endswith('deep_agrees')]
print(a.groupby(['route','hit'])[cols].mean().round(3).T)
print('max score absolute replay error',scores.replay_error.max())
