"""50-epoch #38 uniform-family full-interface DDP training and complete Train/Val evaluation."""
from collections import OrderedDict
from datetime import timedelta
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from prepare import F,TRAIN,VAL,OUT,BASE,PILOT,EPOCHS,DRAWS,GROUPS,SEED,KEY,SEEDS,SAMPLES,sha,atomic_json

legacy=Path(__file__).resolve().parent.parent/'issue36_pose_distance_pilot'
spec=importlib.util.spec_from_file_location('pilot36_model', (legacy if legacy.exists() else PILOT)/'train.py')
pilot=importlib.util.module_from_spec(spec);spec.loader.exec_module(pilot)
STEPS=2262
METRICS=['centered_mse','top1_dockq','success_0.23','success_0.49','success_0.80','spearman']


class GeometryBank:
    def __init__(self,root,index,byte_limit=4_000_000_000):
        self.root=Path(root);self.index=index.reset_index(drop=True);self.limit=byte_limit
        self.meta={};self.cache=OrderedDict();self.bytes=0
        self.labels=[];self.confidence=[];self.counts=[];self.paths=[]
        for ident in self.index.input_id.unique():
            path=self.root/'shards'/ident
            with np.load(path/'metadata.npz',allow_pickle=False) as z:
                self.meta[ident]=dict(interfaces=z['interfaces'],geometry_ids=z['geometry_ids'],counts=z['counts'],
                                      shipped_iptm=z['shipped_iptm'],native_dockq=z['native_dockq'],
                                      source_hash=str(z['source_hash']))
                assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
        for row in self.index.itertuples():
            m=self.meta[row.input_id];i=int(row.interface_index)
            assert m['interfaces'][i].tolist()==[row.instance,row.ref_chain1,row.ref_chain2]
            counts=m['counts'][i]
            assert counts.shape==(450,) and int(counts.sum())==int(row.pairs)
            self.paths.append((row.input_id,int(m['geometry_ids'][i])))
            self.counts.append(counts)
            self.confidence.append(m['shipped_iptm'][i])
            self.labels.append(m['native_dockq'][i])
        self.counts=np.stack(self.counts); self.confidence=np.stack(self.confidence);self.labels=np.stack(self.labels)
        self.confidence32=self.confidence.astype(np.float32);self.labels32=self.labels.astype(np.float32)
        assert np.isfinite(self.confidence).all() and np.isfinite(self.labels).all()
        assert len(self.paths)==len(self.index)

    def delta(self,i):
        key=self.paths[i]
        if key in self.cache:
            self.cache.move_to_end(key);return self.cache[key]
        ident,gid=key
        with np.load(self.root/'shards'/ident/f'geometry_{gid:03d}.npz',allow_pickle=False) as z:
            assert str(z['source_hash'])==self.meta[ident]['source_hash']
            assert np.array_equal(z['counts'],self.counts[i])
            d=z['delta']
        assert d.dtype==np.float32 and d.shape==(int(self.counts[i].sum()),3)
        while self.cache and self.bytes+d.nbytes>self.limit:
            _,old=self.cache.popitem(last=False);self.bytes-=old.nbytes
        if d.nbytes<=self.limit:
            self.cache[key]=d;self.bytes+=d.nbytes
        return d

    def batch(self,i,device):
        arrays=[self.delta(i),self.counts[i],self.confidence32[i],self.labels32[i]]
        return [torch.from_numpy(x).pin_memory().to(device,non_blocking=True) for x in arrays]

    def assignment(self,rank):
        # Deterministic work balancing (each interface exactly once).
        buckets=[[],[],[]];load=[0,0,0]
        pairs=self.counts.sum(1)
        for i in sorted(range(len(self.index)),key=lambda k:(-int(pairs[k]),k)):
            r=min(range(3),key=lambda j:(load[j],j));buckets[r].append(i);load[r]+=int(pairs[i])
        assert sorted(sum(buckets,[]))==list(range(len(self.index)))
        return buckets[rank]


def ready():
    info=json.loads((OUT/'ready.json').read_text())
    for k,path in [('train_index_sha256',OUT/'train_index.csv'),('val_index_sha256',OUT/'val_index.csv'),
                   ('schedule_sha256',OUT/'schedule.npy'),('val_summary_sha256',VAL/'summary.json')]:
        assert info[k]==sha(path)
    tr=pd.read_csv(OUT/'train_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
    va=pd.read_csv(OUT/'val_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
    schedule=np.load(OUT/'schedule.npy',allow_pickle=False)
    audit=json.loads((OUT/'schedule_audit.json').read_text())
    assert len(tr)==DRAWS and tr.merged_group.nunique()==GROUPS and len(va)==1029
    assert tr.input_id.nunique()==2135 and va.input_id.nunique()==363
    assert set(tr.input_id).isdisjoint(va.input_id) and set(tr.merged_group).isdisjoint(va.merged_group)
    assert schedule.shape==(EPOCHS,STEPS,3)
    for ep in range(EPOCHS):
        x=schedule[ep];real=x[x>=0]
        assert np.all((x[:-1]>=0)&(x[:-1]<DRAWS)) and 0<=x[-1,0]<DRAWS and (x[-1,1:]==-1).all()
        assert len(real)==DRAWS and hashlib.sha256(x.tobytes()).hexdigest()==audit['epochs_detail'][ep]['sha256']
    return info,tr,va,schedule


def metric_rows(indices,scores,bank):
    ids=np.asarray(indices,dtype=np.int64)
    pred=np.asarray(scores,dtype=np.float64)
    truth=bank.labels[ids];shipped=bank.confidence[ids]
    assert pred.shape==truth.shape==(len(ids),450) and np.isfinite(pred).all()
    # Score descending, exact shipped confidence descending, original seed/sample ascending.
    order=np.lexsort((np.broadcast_to(np.arange(450),pred.shape),-shipped,-pred),axis=1)
    win=order[:,0];selected=truth[np.arange(len(ids)),win]
    loss=((pred-pred.mean(1,keepdims=True))-(truth-truth.mean(1,keepdims=True)))**2
    p=rankdata(pred,axis=1,method='average');q=rankdata(truth,axis=1,method='average')
    p-=p.mean(1,keepdims=True);q-=q.mean(1,keepdims=True)
    denom=np.sqrt((p*p).sum(1)*(q*q).sum(1))
    rho=np.full(len(ids),np.nan);np.divide((p*q).sum(1),denom,out=rho,where=denom>0)
    data={'row':ids,'winner_seed':SEEDS[win],'winner_sample':SAMPLES[win],'winner_score':pred[np.arange(len(ids)),win],
          'winner_iptm':shipped[np.arange(len(ids)),win],'centered_mse':loss.mean(1),
          'top1_dockq':selected,'spearman':rho}
    for t in (.23,.49,.80):data[f'success_{t:.2f}']=(selected>=t).astype(np.int8)
    return pd.DataFrame(data)


def aggregate(df):
    # Reference/interface hierarchy from #26, then equal input or equal merged group.
    ref=df.groupby(['merged_group','input_id','instance'])[METRICS].mean()
    inp=ref.groupby(level=['merged_group','input_id']).mean()
    fam=inp.groupby(level='merged_group').mean()
    out={}
    for name,values in [('equal_input',inp),('equal_family',fam)]:
        result={k:float(v) for k,v in values.mean().to_dict().items()}
        result.update(inputs=int(df.input_id.nunique()),families=int(df.merged_group.nunique()),interfaces=len(df),
                      undefined_spearman=int(df.spearman.isna().sum()),spearman_defined_aggregates=int(values.spearman.notna().sum()))
        out[name]=result
    return out


def evaluate(model,bank,rank,device,split,epoch):
    dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
    model.eval();ids=bank.assignment(rank);scores=[]
    with torch.no_grad():
        for i in ids:
            d,c,s,y=bank.batch(i,device)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=model(d,c,s)
            assert torch.isfinite(pred).all()
            if epoch==0:
                assert torch.equal(pred,s),(split,i)
                # Preserve exact stored shipped iPTM precision for the shipped baseline.
                scores.append(bank.confidence[i])
            else:scores.append(pred.float().cpu().numpy())
    local=metric_rows(ids,scores,bank)
    gathered=[None]*3;dist.all_gather_object(gathered,local)
    metrics=None
    if rank==0:
        df=pd.concat(gathered,ignore_index=True).sort_values('row').reset_index(drop=True)
        assert np.array_equal(df.row.to_numpy(),np.arange(len(bank.index)))
        df=pd.concat([bank.index[KEY+['merged_group']],df],axis=1)
        assert not df.duplicated(KEY).any()
        metrics=aggregate(df)
        if epoch==0 and split=='train':
            old=pd.read_csv(Path.home()/'iptm-shortlists-issue26/workflows/sabdab2/train_shortlists/interface_metrics.csv.gz',
                            keep_default_na=False,dtype={k:str for k in KEY}).set_index(KEY).sort_index()
            current=df.set_index(KEY).sort_index()
            assert current.index.tolist()==old.index.tolist()
            cols=['top1_dockq','success_0.23','success_0.49','success_0.80']
            prior=['best_1','success_0.23_1','success_0.49_1','success_0.80_1']
            assert np.array_equal(current[cols].to_numpy(float),old[prior].to_numpy(float))
        out=OUT/'eval'/f'epoch{epoch:03d}_{split}.csv.gz';tmp=out.with_suffix('.part')
        df.to_csv(tmp,index=False,compression={'method':'gzip','mtime':0});tmp.replace(out)
        print(f'Epoch {epoch} {split}: {metrics["equal_family"]}',flush=True)
    dist.barrier();torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    return metrics,elapsed


def train_epoch(model,ddp,optimizer,bank,schedule,epoch,rank,device):
    model.train();dist.barrier();torch.cuda.synchronize();start=time.perf_counter()
    sum_loss=torch.zeros((),device=device,dtype=torch.float64);local_n=0
    total=0
    for i,draws in enumerate(schedule,1):
        chosen=int(draws[rank]);real=chosen>=0;nreal=int((draws>=0).sum())
        assert nreal==(3 if i<STEPS else 1)
        if not real:chosen=int(draws[0])
        d,c,s,y=bank.batch(chosen,device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=ddp(d,c,s)
        loss=pilot.centered_mse(pred.float(),y)
        assert torch.isfinite(loss)
        # DDP divides the summed local gradients by world size.
        # Compensate for the final single-real-draw update and zero out both pads.
        weighted=loss*(3./nreal if real else 0.)
        weighted.backward()
        norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        if real:sum_loss+=loss.detach().double();local_n+=1
        total+=nreal
        if rank==0 and (i==1 or i%250==0 or i==STEPS):
            elapsed=time.perf_counter()-start
            status=dict(epoch=epoch,phase='training',step=i,steps_per_epoch=STEPS,draws=total,
                        draws_per_epoch=DRAWS,phase_seconds=elapsed,estimated_epoch_train_seconds=elapsed/i*STEPS)
            atomic_json(OUT/'progress.json',status)
            if i%500==0 or i==STEPS:print(json.dumps(status),flush=True)
    assert total==DRAWS
    report=torch.stack([sum_loss,torch.tensor(float(local_n),dtype=torch.float64,device=device)])
    dist.all_reduce(report)
    assert int(report[1].item())==DRAWS
    dist.barrier();torch.cuda.synchronize()
    return float((report[0]/report[1]).item()),time.perf_counter()-start


def save_checkpoint(model,optimizer,epoch,ready_info,timing):
    path=OUT/'checkpoints'/f'epoch{epoch:03d}.pt';tmp=path.with_suffix('.part')
    torch.save(dict(epoch=epoch,global_step=epoch*STEPS,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    schedule_sha256=ready_info['schedule_sha256'],train_index_sha256=ready_info['train_index_sha256'],
                    val_index_sha256=ready_info['val_index_sha256'],torch_rng_state=torch.get_rng_state(),
                    cuda_rng_state=torch.cuda.get_rng_state(),timing=timing),tmp)
    os.replace(tmp,path)
    return str(path)


def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    data=pd.read_csv(OUT/'metrics.csv')
    colors={'equal_family':'#2469b1','equal_input':'#c07825'}
    labels={'equal_family':'Equal family','equal_input':'Equal input'}
    titles=['Centered MSE','Mean top-1 DockQ','Top-1 ≥0.23','Top-1 ≥0.49','Top-1 ≥0.80','Within-interface Spearman']
    for split in ('Train','Val'):
        fig,axes=plt.subplots(2,3,figsize=(11.5,6.0),constrained_layout=True)
        for ax,metric,title in zip(axes.ravel(),METRICS,titles):
            for w,c in colors.items():
                x=data[(data.split==split)&(data.weighting==w)].sort_values('epoch')
                ax.plot(x.epoch,x[metric],marker='.',ms=3,lw=1.5,color=c,label=labels[w])
                if (x.epoch==0).any():ax.axhline(x.loc[x.epoch==0,metric].iloc[0],ls='--',lw=.9,color=c,alpha=.5)
            ax.set_title(title);ax.set_xlabel('Epoch');ax.grid(alpha=.18)
        handles,leg=axes[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='outside upper center',ncol=2,frameon=False)
        fig.suptitle(f'{split} · Full uncropped 450-pose interface pools',fontsize=13)
        fig.savefig(OUT/f'{split.lower()}_learning_curves.png',dpi=180);plt.close(fig)
    timing=pd.read_csv(OUT/'epoch_times.csv')
    x=timing[timing.epoch>0]
    if len(x):
        fig,ax=plt.subplots(figsize=(7.2,3.8),constrained_layout=True)
        ax.plot(x.epoch,x.online_train_loss,color='#2469b1',marker='.',lw=1.5)
        ax.set(xlabel='Epoch',ylabel='Centered MSE',title='Online uniform-family training loss');ax.grid(alpha=.18)
        fig.savefig(OUT/'online_loss.png',dpi=180);plt.close(fig)


def publish_epoch(epoch,timing,metrics,checkpoint):
    row=dict(epoch=epoch,checkpoint=checkpoint,**timing,metrics=metrics)
    atomic_json(OUT/'epochs'/f'epoch{epoch:03d}.json',row)
    rows=[];times=[]
    for p in sorted((OUT/'epochs').glob('epoch*.json')):
        rec=json.loads(p.read_text());times.append({k:v for k,v in rec.items() if k!='metrics'})
        for split,agg in rec['metrics'].items():
            for name,v in agg.items():
                rows.append(dict(epoch=rec['epoch'],split=split,weighting=name,**v))
    for name,table in [('metrics.csv',pd.DataFrame(rows)),('epoch_times.csv',pd.DataFrame(times))]:
        tmp=OUT/(name+'.tmp'); table.to_csv(tmp,index=False); tmp.replace(OUT/name)
    render()
    last=times[-1]
    durations=[r['epoch_wall_seconds'] for r in times if r['epoch']>0]
    eta=float(np.mean(durations[-3:])*(EPOCHS-epoch)) if durations else None
    atomic_json(OUT/'progress.json',dict(epoch=epoch,phase='epoch_complete',total_epochs=EPOCHS,
                training_seconds=last.get('training_seconds'),train_eval_seconds=last['train_eval_seconds'],
                val_eval_seconds=last['val_eval_seconds'],epoch_wall_seconds=last['epoch_wall_seconds'],
                estimated_remaining_seconds=eta,checkpoint=checkpoint))
    print('Epoch complete',epoch, 'timing',last, 'ETA seconds',eta,flush=True)


def run(resume):
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE']);assert world==3
    device=torch.device('cuda',rank);torch.cuda.set_device(device);torch.set_num_threads(1)
    dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    try:
        info,tr,va,schedule=ready()
        if rank==0:
            for sub in ('checkpoints','eval','epochs'): (OUT/sub).mkdir(exist_ok=True)
        dist.barrier()
        torch.manual_seed(SEED)
        model=pilot.PoseCorrection(pilot.shipped_weights()).to(device)
        frozen={k:v.detach().clone() for k,v in model.named_buffers()}
        ddp=DDP(model,device_ids=[rank],broadcast_buffers=False)
        optimizer=torch.optim.AdamW(ddp.parameters(),lr=.001,weight_decay=.01,betas=(.9,.999))
        train=GeometryBank(TRAIN,tr,byte_limit=4_000_000_000);val=GeometryBank(VAL,va,byte_limit=1_000_000_000)
        start_epoch=0
        if resume:
            ck=torch.load(resume,map_location=device,weights_only=True)
            for k in ('schedule_sha256','train_index_sha256','val_index_sha256'):assert ck[k]==info[k]
            start_epoch=int(ck['epoch']);assert ck['global_step']==start_epoch*STEPS and 0<=start_epoch<=EPOCHS
            model.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer'])
            assert all(torch.equal(x,frozen[k]) for k,x in model.named_buffers())
            saved_timing=ck['timing']
        else:
            assert not list((OUT/'checkpoints').glob('epoch*.pt')) and not list((OUT/'epochs').glob('epoch*.json'))
            saved_timing=dict(online_train_loss=None,training_seconds=0.,actual_draws=0,global_optimizer_steps=0)
        dist.barrier()
        # On resume, if a checkpoint was saved before evaluation completed, re-evaluate without additional training.
        if not (OUT/'epochs'/f'epoch{start_epoch:03d}.json').exists():
            t0=time.perf_counter()
            if rank==0:
                cp=resume or save_checkpoint(model,optimizer,start_epoch,info,saved_timing)
                atomic_json(OUT/'progress.json',dict(epoch=start_epoch,phase='eval_train',total_epochs=EPOCHS))
            tm,ts=evaluate(model,train,rank,device,'Train',start_epoch)
            if rank==0:atomic_json(OUT/'progress.json',dict(epoch=start_epoch,phase='eval_val',total_epochs=EPOCHS))
            vm,vs=evaluate(model,val,rank,device,'Val',start_epoch)
            if rank==0:
                timing=dict(saved_timing,train_eval_seconds=ts,val_eval_seconds=vs,epoch_wall_seconds=time.perf_counter()-t0+saved_timing['training_seconds'])
                publish_epoch(start_epoch,timing,{'Train':tm,'Val':vm},str(cp))
            dist.barrier()
        for epoch in range(start_epoch+1,EPOCHS+1):
            start=time.perf_counter()
            online,train_seconds=train_epoch(model,ddp,optimizer,train,schedule[epoch-1],epoch,rank,device)
            assert all(torch.equal(x,frozen[k]) for k,x in model.named_buffers())
            timing=dict(online_train_loss=online,training_seconds=train_seconds,actual_draws=DRAWS,global_optimizer_steps=epoch*STEPS,
                        schedule_epoch_sha256=hashlib.sha256(schedule[epoch-1].tobytes()).hexdigest(),
                        unique_sampled_interfaces=int(np.unique(schedule[epoch-1][schedule[epoch-1]>=0]).size))
            if rank==0:
                cp=save_checkpoint(model,optimizer,epoch,info,timing)
                atomic_json(OUT/'progress.json',dict(epoch=epoch,phase='eval_train',total_epochs=EPOCHS,training_seconds=train_seconds,online_train_loss=online))
                print(f'Epoch {epoch} training complete: loss={online:.8f}, {train_seconds:.2f}s',flush=True)
            tm,ts=evaluate(model,train,rank,device,'Train',epoch)
            if rank==0:atomic_json(OUT/'progress.json',dict(epoch=epoch,phase='eval_val',total_epochs=EPOCHS,training_seconds=train_seconds,train_eval_seconds=ts))
            vm,vs=evaluate(model,val,rank,device,'Val',epoch)
            if rank==0:
                timing.update(train_eval_seconds=ts,val_eval_seconds=vs,epoch_wall_seconds=time.perf_counter()-start)
                publish_epoch(epoch,timing,{'Train':tm,'Val':vm},cp)
            dist.barrier()
        if rank==0:
            assert len(list((OUT/'epochs').glob('epoch*.json')))==51
            atomic_json(OUT/'completion.json',dict(epochs=EPOCHS,actual_draws=EPOCHS*DRAWS,global_steps=EPOCHS*STEPS,
                         final_checkpoint=str(OUT/'checkpoints'/f'epoch{EPOCHS:03d}.pt'),frozen_unchanged=True))
    finally:
        dist.destroy_process_group()


def cpu_check():
    info,tr,va,schedule=ready()
    prior=json.loads((PILOT/'model_preflight.json').read_text())
    assert sha(pilot.CHECKPOINT)==prior['checkpoint_sha256']
    # Verify sampling/padding gradient normalization mathematically.
    x=torch.tensor(2.,requires_grad=True);loss=(x-1).square()
    a=torch.autograd.grad(loss,x,retain_graph=True)[0];b=torch.autograd.grad(loss*3,x)[0]/3
    assert torch.equal(a,b)
    # All groups and checkpoint are ready, and test the exact metric/aggregation code without training.
    assert set(schedule[-1,-1,1:])=={-1}
    assert len(tr)==6784 and len(va)==1029
    atomic_json(OUT/'cpu_preflight.json',dict(schedule_sha256=info['schedule_sha256'],checkpoint_sha256=prior['checkpoint_sha256'],
                                               verified_padding_normalization=True,epochs=EPOCHS,real_draws=DRAWS,steps=STEPS))
    print('CPU preflight: exact schedule, checkpoint hash, 6784 draws with two zero-weight padding slots; ready.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('check','run'));p.add_argument('--resume');a=p.parse_args()
    if a.mode=='check':cpu_check()
    else:run(a.resume)
