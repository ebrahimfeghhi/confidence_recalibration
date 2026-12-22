"""Freeze score-independent cluster rounds and compare cached fixed-10 candidates."""
import hashlib,json,os
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

F=Path.home()/'confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight'
D=F/'training_ready/issue46-adaptive';D.mkdir(exist_ok=True)
MASTER=F/'train_pose15/sabdab2_train_val_master_global_iptm.csv'
SHA='50f5db887387a20a54ac3627e3a74768a570acae1d9727ff3bfc0be6bda2e89a'
KEY=['input_id','instance','ref_chain1','ref_chain2'];IDS=['input_id','seed','sample_id']
METRICS=['mean_top1_dockq','frac_ge_023','frac_ge_049','frac_ge_080']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def main():
    assert sha(MASTER)==SHA
    cols=['split',*KEY,'seed','sample_id','global_iptm','dockq','status','pose_archive','pose_member']
    raw=pd.concat([d[d.sample_id<5] for d in pd.read_csv(MASTER,usecols=cols,keep_default_na=False,chunksize=100000)],ignore_index=True)
    assert len(raw)==1286550//6 and raw.input_id.nunique()==2499 and set(raw.seed)==set(range(500000,500005)) and set(raw.sample_id)==set(range(5))
    raw['global_iptm']=pd.to_numeric(raw.global_iptm,errors='raise');assert raw.global_iptm.between(0,1).all()
    assert not raw.duplicated(KEY+['seed','sample_id']).any()
    assert (raw.pose_member==raw.sample_id.map(lambda i:f'pose_sample{i}.cif')).all()
    assert (raw.pose_archive=='train_generation/cache/'+raw.input_id+'-s'+raw.seed.astype(str)+'/poses.tar.zst').all()
    assert (raw.groupby(IDS).global_iptm.nunique()==1).all()
    candidates=raw[['split',*IDS,'global_iptm','pose_archive','pose_member']].drop_duplicates();assert not candidates.duplicated(IDS).any() and candidates.groupby('input_id').size().eq(25).all()
    assert (candidates.groupby('input_id').split.nunique()==1).all()
    # Eligibility depends only on the pre-existing scorable benchmark inventory.
    scored=raw[raw.status=='scored'].copy();scored['dockq']=pd.to_numeric(scored.dockq,errors='raise');assert scored.dockq.between(0,1).all()
    reference_index=F/'training_ready/issue38-uniform-family'
    index=pd.concat([pd.read_csv(reference_index/f'{split}_index.csv',usecols=KEY+['merged_group'],dtype=str,keep_default_na=False).assign(split=split) for split in ('train','val')],ignore_index=True)
    assert not index.duplicated(KEY).any()
    observed=scored[KEY+['split']].drop_duplicates();assert len(observed)==len(index)==7813
    ref=index.merge(observed,on=KEY+['split'],how='outer',indicator=True,validate='one_to_one');assert ref['_merge'].eq('both').all()
    groups=index[['split','input_id','merged_group']].drop_duplicates();assert not groups.input_id.duplicated().any() and len(groups)==2498
    assert groups.groupby('split').merged_group.nunique().to_dict()=={'train':222,'val':82}
    candidates=candidates.merge(groups,on=['split','input_id'],how='inner',validate='many_to_one');assert len(candidates)==2498*25
    winner=candidates.sort_values(['input_id','global_iptm','seed','sample_id'],ascending=[True,False,True,True],kind='stable').drop_duplicates('input_id');assert len(winner)==2498
    winner[['split','input_id','merged_group','seed','sample_id','global_iptm','pose_archive','pose_member']].to_csv(D/'cached_baseline_selected_poses.csv',index=False,lineterminator='\n')
    rows=scored.merge(winner[IDS],on=IDS,validate='many_to_one').merge(index,on=KEY+['split'],validate='one_to_one');assert len(rows)==7813
    rows['mean_top1_dockq']=rows.dockq
    for t,name in zip((.23,.49,.80),METRICS[1:]):rows[name]=(rows.dockq>=t).astype(float)
    ref=rows.groupby(['split','merged_group','input_id','instance'])[METRICS].mean();inputs=ref.groupby(level=['split','merged_group','input_id']).mean().reset_index();assert len(inputs)==2498
    inputs.to_csv(D/'cached_baseline_per_input.csv',index=False,lineterminator='\n')
    report=[]
    for split in ('train','val','pooled'):
        r=rows if split=='pooled' else rows[rows.split==split];i=inputs if split=='pooled' else inputs[inputs.split==split];c=i.groupby(['split','merged_group'])[METRICS].mean()
        for name,table in [('interface_balanced',r),('input_balanced',i),('cluster_balanced',c)]:
            report.append(dict(split=split,weighting=name,inputs=len(i),clusters=len(c),interfaces=len(r),unique_candidates=len(i)*25,**table[METRICS].mean().to_dict()))
    df=pd.DataFrame(report);df.to_csv(D/'cached_baseline_metrics.csv',index=False,lineterminator='\n')
    # Independently randomized within each merged family; no DockQ or iPTM enters ordering.
    round_rows=[]
    for (split,cluster),g in groups.groupby(['split','merged_group'],sort=True):
        seed=int.from_bytes(hashlib.sha256(f'issue46-v1:round:{split}:{cluster}'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
        ordered=rng.permutation(sorted(g.input_id))
        for i,ident in enumerate(ordered,1):round_rows.append(dict(split=split,merged_group=cluster,input_id=str(ident),round=i,order_seed=seed))
    schedule=pd.DataFrame(round_rows).sort_values(['round','split','merged_group']);assert len(schedule)==2498 and schedule.groupby('round').size().iloc[0]==304
    schedule.to_csv(D/'round_schedule.csv',index=False,lineterminator='\n')
    result=dict(master_sha256=SHA,unscorable_input_ids=sorted(set(raw.input_id)-set(groups.input_id)),inputs=2498,candidates=2498*25,rounds=int(schedule['round'].max()),round_one_inputs=304,seed_ids=list(range(500000,500005)),sample_ids=list(range(5)),score_precision='original two-decimal summary; preliminary until verified four-decimal replay',cluster_index_hashes={s:sha(reference_index/f'{s}_index.csv') for s in ('train','val')},schedule_sha256=sha(D/'round_schedule.csv'),metrics=report)
    (D/'cached_baseline_report.json').write_text(json.dumps(result,indent=2)+'\n')
    a=df[df.weighting=='input_balanced'];fig,axes=plt.subplots(1,4,figsize=(10,4),sharey=True);labels=['Train','Val','Pooled'];colors=['#3977A7','#D1884C','#707883']
    for ax,key,title in zip(axes,METRICS,['Mean top-1 DockQ','DockQ ≥ 0.23','DockQ ≥ 0.49','DockQ ≥ 0.80'],strict=True):
        values=a[key].to_numpy();bars=ax.bar(labels,values,color=colors,width=.66);ax.set_title(title,fontsize=10.5,fontweight='bold');ax.set_ylim(0,1);ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False);ax.grid(axis='y',color='#eee');ax.set_axisbelow(True);ax.tick_params(axis='x',labelsize=9);ax.bar_label(bars,labels=[f'{x:.3f}' for x in values],padding=3,fontsize=10)
    fig.suptitle('Fixed 10-pass baseline · global iPTM',fontsize=16,fontweight='bold',x=.09,ha='left');fig.text(.09,.88,'25 original candidates per input · 2,135 Train + 363 Val · input-balanced · original two-decimal scores',fontsize=10,color='#555555');fig.subplots_adjust(top=.77,bottom=.16,left=.08,right=.98,wspace=.27);fig.savefig(D/'cached_baseline.png',dpi=200,bbox_inches='tight');plt.close(fig)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
