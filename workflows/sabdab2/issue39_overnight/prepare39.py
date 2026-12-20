"""Freeze the #39 Train-only monitor, fixed diagnostic and sweep schedules."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
OUT=F/'training_ready/issue39-overnight'
PREV=F/'training_ready/issue38-uniform-family'
TRAIN=F/'training_ready/issue36-full-geometry'
legacy=Path(__file__).resolve().parent.parent/'issue38_uniform_family'
sys.path.insert(0,str(legacy if legacy.exists() else PREV))
from train38 import GeometryBank,KEY,sha,atomic_json,ready,VAL
from prepare import resource,quota_headroom
EPOCHS=50;DRAWS=6784;STEPS=2262;SEED=20261220;INIT_SEED=20261219


def prepare():
    assert (OUT/'deadline.json').is_file()
    original,index,val,schedule=ready()
    fit=sorted(index.merged_group.unique().tolist())
    assert len(fit)==222 and len(index)==6784 and len(val)==1029
    index['internal_split']='Train';val['internal_split']='Val'
    index.to_csv(OUT/'interface_index.csv',index=False)
    val.to_csv(OUT/'val_index.csv',index=False)
    rng=np.random.default_rng(SEED)
    bank=GeometryBank(TRAIN,index,0)
    # Pick one informative complete interface from each of 30 distinct fitting families.
    variable=np.ptp(bank.labels,axis=1)>=.10
    eligible=[g for g in fit if np.any(variable & (index.merged_group.to_numpy()==g))]
    chosen=sorted(rng.choice(eligible,size=30,replace=False).tolist())
    diag=[int(rng.choice(np.flatnonzero(variable&(index.merged_group.to_numpy()==g)))) for g in chosen]
    assert len(diag)==len(set(diag))==30
    passes=[rng.permutation(diag).reshape(10,3) for _ in range(30)]
    diag_schedule=np.concatenate(passes).astype(np.int32)
    assert diag_schedule.shape==(300,3)
    audit=[]
    for e in range(EPOCHS):
        real=schedule[e][schedule[e]>=0]
        assert len(real)==DRAWS and set(index.iloc[real].merged_group)<=set(fit)
        audit.append(dict(epoch=e+1,hash=hashlib.sha256(schedule[e].tobytes()).hexdigest(),draws=len(real),
                          unique_interfaces=len(set(real.tolist())),family_draw_counts=dict(Counter(index.iloc[real].merged_group))))
    pools=['max','attention','logsumexp','max_std'];widths=[16,64];trainable=[False,True];targets=['raw','percentile'];lrs=[.0001,.0003,.001]
    configs=[]
    for i,(p,w,t,y,lr) in enumerate(itertools.product(pools,widths,trainable,targets,lrs),1):
        configs.append(dict(run=i,pooling=p,width=w,trainable_projections=t,target=y,lr=lr,triangle=False))
    for i,(t,y) in enumerate(itertools.product(trainable,targets),97):
        configs.append(dict(run=i,pooling='attention',width=16,trainable_projections=t,target=y,lr=.0003,triangle=True))
    assert len(configs)==100
    lut={(x['pooling'],x['width'],x['trainable_projections'],x['target'],x['lr']):x['run'] for x in configs[:96]}
    order=[]
    for block in range(8):
        b=[]
        for pi,pool in enumerate(pools):
            for li,lr in enumerate(lrs):
                mask=(pi&1)|(((pi>>1)&1)<<1)|((((pi&1)^((pi>>1)&1))&1)<<2)
                bit=block^mask
                b.append(lut[pool,widths[bit&1],trainable[(bit>>1)&1],targets[(bit>>2)&1],lr])
        rng.shuffle(b);order+=b
    assert sorted(order)==list(range(1,97))
    np.save(OUT/'schedule.npy',schedule);np.save(OUT/'fit_check_schedule.npy',diag_schedule)
    index.iloc[diag].to_csv(OUT/'fit_check_interfaces.csv',index=False)
    split=dict(seed=SEED,fit_groups=fit,
               populations={s:dict(groups=int(x.merged_group.nunique()),inputs=int(x.input_id.nunique()),interfaces=len(x))
                            for s,x in [('Train',index),('Val',val)]},
               val_total_inputs=364,
               index_sha256=sha(OUT/'interface_index.csv'),val_index_sha256=sha(OUT/'val_index.csv'),
               schedule_sha256=sha(OUT/'schedule.npy'),
               fit_check_schedule_sha256=sha(OUT/'fit_check_schedule.npy'),fit_check_groups=chosen,fit_check_indices=diag,
               train_cache_sha256=sha(TRAIN/'summary.json'),val_cache_sha256=sha(VAL/'summary.json'))
    atomic_json(OUT/'split.json',split)
    atomic_json(OUT/'schedule_audit.json',dict(seed=20261219,source='issue38 exact schedule',epochs=audit))
    atomic_json(OUT/'manifest.json',dict(configurations=configs,screen_order=order,triangle_order=list(range(97,101)),
                                           init_seed=INIT_SEED,head_decay=.01,betas=[.9,.999],clip=1.,
                                           target_losses={'raw':'within-interface centered MSE','percentile':'ordinary MSE'},fit_steps=300,screen_epochs=8,extensions=[15,25,50]))
    print(json.dumps({k:v for k,v in split.items() if k not in ('fit_groups','monitor_groups','fit_check_groups','fit_check_indices')},indent=2),flush=True)

if __name__=='__main__':prepare()
