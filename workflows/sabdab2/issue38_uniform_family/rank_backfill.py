"""Evaluation-only backfill of the rank of first acceptable pose for every #38 checkpoint."""
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

import train38 as t
from prepare import OUT as RUN,TRAIN,VAL,EPOCHS,KEY,SEEDS,SAMPLES,atomic_json
OUT=RUN/'rank_backfill'
THRESHOLD=.23


def per_interface(indices,scores,bank):
    ids=np.asarray(indices,dtype=np.int64);pred=np.asarray(scores,dtype=np.float64)
    truth=bank.labels[ids];shipped=bank.confidence[ids]
    assert pred.shape==truth.shape==(len(ids),450)
    order=np.lexsort((np.broadcast_to(np.arange(450),pred.shape),-shipped,-pred),axis=1)
    ranked=np.take_along_axis(truth,order,axis=1)
    acceptable=ranked>=THRESHOLD
    has=acceptable.any(1)
    first=np.where(has,acceptable.argmax(1)+1,np.nan)
    win=order[:,0]
    return pd.DataFrame(dict(row=ids,first_acceptable_rank=first,has_acceptable=has,
                             winner_seed=SEEDS[win],winner_sample=SAMPLES[win],
                             winner_score=pred[np.arange(len(ids)),win],top1_dockq=ranked[:,0]))


def evaluate(model,bank,rank,device,split,epoch):
    dist.barrier();start=time.monotonic()
    ids=bank.assignment(rank);scores=[]
    model.eval()
    with torch.no_grad():
        for i in ids:
            d,c,s,y=bank.batch(i,device)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(d,c,s)
            assert torch.isfinite(pred).all()
            if epoch==0:
                assert torch.equal(pred,s);scores.append(bank.confidence[i])
            else:scores.append(pred.float().cpu().numpy())
    local=per_interface(ids,scores,bank)
    gather=[None]*3;dist.all_gather_object(gather,local)
    records=None
    if rank==0:
        df=pd.concat(gather,ignore_index=True).sort_values('row').reset_index(drop=True)
        assert np.array_equal(df.row.to_numpy(),np.arange(len(bank.index)))
        df=pd.concat([bank.index[KEY+['merged_group']],df],axis=1)
        old=pd.read_csv(RUN/'eval'/f'epoch{epoch:03d}_{split}.csv.gz',keep_default_na=False,dtype={k:str for k in KEY},float_precision='round_trip')
        assert df[KEY].values.tolist()==old[KEY].values.tolist()
        mismatch=(df.winner_seed.to_numpy()!=old.winner_seed.to_numpy())|(df.winner_sample.to_numpy()!=old.winner_sample.to_numpy())
        top1_mismatch=int((df.top1_dockq.to_numpy()!=old.top1_dockq.to_numpy()).sum())
        delta=np.abs(df.winner_score.to_numpy()-old.winner_score.to_numpy())
        # Measured parity of the recomputed winners against the original complete evaluation.
        assert not mismatch.any() and top1_mismatch==0,(epoch,split,int(mismatch.sum()),top1_mismatch)
        valid=df[df.has_acceptable]
        ref=valid.groupby(['merged_group','input_id','instance']).first_acceptable_rank.mean()
        inp=ref.groupby(level=['merged_group','input_id']).mean()
        fam=inp.groupby(level='merged_group').mean()
        records=[]
        for name,values in [('equal_family',fam),('equal_input',inp)]:
            records.append(dict(epoch=epoch,split=split,weighting=name,first_acceptable_rank=float(values.mean()),
                                interfaces_with_acceptable=len(valid),interfaces_without_acceptable=int((~df.has_acceptable).sum()),
                                inputs_with_acceptable=valid.input_id.nunique(),families_with_acceptable=valid.merged_group.nunique(),
                                winner_mismatches=int(mismatch.sum()),top1_dockq_mismatches=top1_mismatch,
                                maximum_winner_score_absolute_difference=float(delta.max())))
        tmp=OUT/f'epoch{epoch:03d}_{split}.part';df.to_csv(tmp,index=False,compression={'method':'gzip','mtime':0})
        tmp.replace(OUT/f'epoch{epoch:03d}_{split}.csv.gz')
    dist.barrier();return records,time.monotonic()-start


def render(merged):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    order=['centered_mse','top1_dockq','spearman','first_acceptable_rank','success_0.23','success_0.49','success_0.80']
    titles=['Centered MSE','Mean top-1 DockQ','Within-interface Spearman','Mean rank of first acceptable ↓','Top-1 ≥0.23','Top-1 ≥0.49','Top-1 ≥0.80']
    colors={'equal_family':'#2469b1','equal_input':'#c07825'};names={'equal_family':'Equal family','equal_input':'Equal input'}
    for split in ('Train','Val'):
        fig,axs=plt.subplots(2,4,figsize=(15.4,6.5))
        fig.subplots_adjust(left=.055,right=.985,top=.79,bottom=.09,wspace=.35,hspace=.46)
        for ax,metric,title in zip(axs.ravel(),order,titles):
            for w,col in colors.items():
                data=merged[(merged.split==split)&(merged.weighting==w)].sort_values('epoch')
                ax.plot(data.epoch,data[metric],color=col,lw=1.6,marker='.',ms=3,label=names[w])
                ax.axhline(data.loc[data.epoch==0,metric].iloc[0],ls='--',lw=.9,color=col,alpha=.5)
            ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.18)
        axs.ravel()[-1].axis('off')
        fig.suptitle(f'{split} · All 450-pose interface pools',y=.96,fontsize=15)
        handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.90),frameon=False,ncol=2)
        fig.savefig(OUT/f'{split.lower()}_learning_curves.png',dpi=180);plt.close(fig)


def run():
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==3
    device=torch.device('cuda',rank);torch.cuda.set_device(device);torch.set_num_threads(1)
    dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    try:
        info,tr,va,_=t.ready()
        complete=json.loads((RUN/'completion.json').read_text());assert complete['epochs']==50 and complete['global_steps']==113100
        train=t.GeometryBank(TRAIN,tr,byte_limit=4_000_000_000);val=t.GeometryBank(VAL,va,byte_limit=1_000_000_000)
        model=t.pilot.PoseCorrection(t.pilot.shipped_weights()).to(device)
        allrows=[];begin=time.monotonic()
        for epoch in range(EPOCHS+1):
            ck=torch.load(RUN/'checkpoints'/f'epoch{epoch:03d}.pt',map_location=device,weights_only=True)
            assert ck['epoch']==epoch and ck['global_step']==epoch*t.STEPS
            assert ck['schedule_sha256']==info['schedule_sha256']
            model.load_state_dict(ck['model']);del ck
            epochrows=[]
            for split,bank in [('Train',train),('Val',val)]:
                if rank==0:atomic_json(OUT/'progress.json',dict(epoch=epoch,phase=split,total_checkpoints=51,elapsed_seconds=time.monotonic()-begin))
                result,elapsed=evaluate(model,bank,rank,device,split,epoch)
                if rank==0:
                    for row in result:row['eval_seconds']=elapsed
                    epochrows+=result
            if rank==0:
                allrows+=epochrows
                temp=OUT/'rank_metrics.csv.tmp';pd.DataFrame(allrows).to_csv(temp,index=False);temp.replace(OUT/'rank_metrics.csv')
                print(f'Rank backfill epoch {epoch}/50 complete; elapsed {time.monotonic()-begin:.1f}s',flush=True)
                atomic_json(OUT/'progress.json',dict(epoch=epoch,phase='complete',total_checkpoints=51,elapsed_seconds=time.monotonic()-begin))
        if rank==0:
            rank_metrics=pd.DataFrame(allrows)
            old=pd.read_csv(RUN/'metrics.csv')
            merged=old.merge(rank_metrics,on=['epoch','split','weighting'],validate='one_to_one')
            assert len(merged)==len(old)==204
            merged.to_csv(OUT/'metrics_with_rank.csv',index=False)
            render(merged)
            atomic_json(OUT/'completion.json',dict(checkpoints=51,train_interfaces=6784,val_interfaces=1029,
                         epoch_count=51,threshold=THRESHOLD,no_optimizer_steps=True,all_winners_match=True,
                         elapsed_seconds=time.monotonic()-begin))
    finally:
        dist.destroy_process_group()

if __name__=='__main__':run()
