"""Persistent three-GPU #39 fixed-budget screen and round-robin extensions."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn
import torch.nn.functional as TF
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from prepare39 import OUT,TRAIN,KEY,GeometryBank,EPOCHS,DRAWS,STEPS,INIT_SEED,sha,atomic_json,PREV,VAL
import train38 as t38

COMMON=['raw_mse','percentile_mse','top1_dockq','success_0.23','success_0.49','success_0.80','spearman','first_acceptable_rank','changed_winner','correction_sd','correction_abs']


class Correction(nn.Module):
    def __init__(self,cfg,weights):
        super().__init__()
        b,c,lo,hi=weights
        if cfg['trainable_projections']:
            self.bin_weight=nn.Parameter(b.T.contiguous())
            self.continuous_weight=nn.Parameter(c[:,0].contiguous())
        else:
            self.register_buffer('bin_weight',b.T.contiguous())
            self.register_buffer('continuous_weight',c[:,0].contiguous())
        self.register_buffer('lower',lo);self.register_buffer('upper',hi)
        width=cfg['width'];self.pooling=cfg['pooling']
        self.score_embed=nn.Linear(1,256);self.norm=nn.LayerNorm(256)
        self.value=nn.Linear(256,width);self.gate=nn.Linear(256,width);self.out=nn.Linear(width,256)
        if self.pooling=='attention':self.attention=nn.Linear(256,1)
        self.readout=nn.Linear(513 if self.pooling=='max_std' else 257,1)
        nn.init.zeros_(self.readout.weight);nn.init.zeros_(self.readout.bias)

    def embed(self,ds):
        idx=torch.bucketize(ds,self.upper,right=False).clamp_max(len(self.upper)-1)
        valid=(ds>self.lower[idx])&(ds<self.upper[idx])
        return TF.embedding(idx,self.bin_weight)*valid[:,None]+ds[:,None]*self.continuous_weight

    def pool(self,z,counts,pose):
        n=counts.clamp_min(1).float()[:,None];nonempty=counts[:,None]>0
        def segment(x,reduce):return torch.segment_reduce(x,reduce=reduce,lengths=counts,axis=0)
        if self.pooling=='attention':
            logit=self.attention(z).float()
            mx=torch.where(nonempty,segment(logit,'max'),0.)
            a=torch.exp(logit-mx[pose]);den=segment(a,'sum').clamp_min(1e-20)
            pooled=segment(z*a,'sum')/den
        else:
            mx=torch.where(nonempty,segment(z,'max'),0.)
            if self.pooling=='max':pooled=mx
            elif self.pooling=='logsumexp':
                pooled=mx+torch.log((segment(torch.exp(z-mx[pose]),'sum')/n).clamp_min(1e-20))
                pooled=torch.where(nonempty,pooled,0.)
            elif self.pooling=='max_std':
                mu=segment(z,'sum')/n
                variance=segment((z-mu[pose]).square(),'sum')/n
                sd=torch.where(variance>0,variance.clamp_min(1e-12).sqrt(),0.)
                pooled=torch.cat((mx,sd),dim=-1)
            else:raise ValueError(self.pooling)
        return pooled

    def forward(self,delta,counts,s):
        ds=torch.linalg.vector_norm(delta.float(),dim=-1)
        pose=torch.repeat_interleave(torch.arange(len(s),device=s.device),counts,output_size=len(delta))
        z=self.embed(ds)+self.score_embed(s[:,None]).float()[pose]
        h=self.norm(z)
        z=z+self.out(TF.silu(self.gate(h))*self.value(h)).float()
        pooled=self.pool(z,counts,pose)
        correction=self.readout(torch.cat((pooled,torch.log1p(counts.float())[:,None]),dim=1)).flatten().float()
        return s+torch.where(counts>0,correction,torch.zeros_like(correction))


def make_optimizer(model,cfg):
    head=[];projection=[]
    for name,p in model.named_parameters():
        (projection if name in ('bin_weight','continuous_weight') else head).append(p)
    groups=[{'params':head,'lr':cfg['lr']}]
    if projection:groups.append({'params':projection,'lr':cfg['lr']*.1})
    assert bool(projection)==cfg['trainable_projections']
    return torch.optim.AdamW(groups,lr=cfg['lr'],weight_decay=.01,betas=(.9,.999))


def new_model(cfg,device,rank):
    torch.manual_seed(INIT_SEED)
    model=Correction(cfg,t38.pilot.shipped_weights()).to(device)
    ddp=DDP(model,device_ids=[rank],broadcast_buffers=False)
    opt=make_optimizer(model,cfg)
    return model,ddp,opt


def get_target(bank,i,device,target):
    y=bank.labels32[i] if target=='raw' else bank.percentiles32[i]
    return torch.from_numpy(y).pin_memory().to(device,non_blocking=True)


def metric_rows(index,score,bank,shipped_win):
    ix=np.asarray(index,dtype=np.int64);pred=np.asarray(score,np.float64)
    true=bank.labels[ix];ship=bank.confidence[ix];pct=bank.percentiles[ix]
    assert pred.shape==true.shape==(len(ix),450)
    order=np.lexsort((np.broadcast_to(np.arange(450),pred.shape),-ship,-pred),axis=1)
    win=order[:,0];top1=true[np.arange(len(ix)),win]
    acceptable=np.take_along_axis(true,order,axis=1)>=.23
    rank=np.where(acceptable.any(1),acceptable.argmax(1)+1,np.nan)
    z=pred-pred.mean(1,keepdims=True)
    raw=((z-(true-true.mean(1,keepdims=True)))**2).mean(1)
    relative=((pred-pct)**2).mean(1)
    r=rankdata(pred,axis=1,method='average');q=rankdata(true,axis=1,method='average')
    r-=r.mean(1,keepdims=True);q-=q.mean(1,keepdims=True)
    de=np.sqrt((r*r).sum(1)*(q*q).sum(1));rho=np.full(len(ix),np.nan);np.divide((r*q).sum(1),de,out=rho,where=de>0)
    corr=pred-ship
    values=dict(row=ix,raw_mse=raw,percentile_mse=relative,top1_dockq=top1,spearman=rho,
                first_acceptable_rank=rank,changed_winner=(win!=shipped_win[ix]).astype(float),correction_sd=corr.std(1),correction_abs=np.abs(corr).mean(1))
    for k in (.23,.49,.80):values[f'success_{k:.2f}']=(top1>=k).astype(float)
    return pd.DataFrame(values)


def aggregate(df):
    family=[];out={}
    for pop,x in df.groupby('internal_split',sort=False):
        ref=x.groupby(['merged_group','input_id','instance'])[COMMON].mean()
        inp=ref.groupby(level=['merged_group','input_id']).mean()
        fam=inp.groupby(level='merged_group').mean()
        fs=fam.reset_index().assign(population=pop)
        fs['inputs']=inp.groupby(level='merged_group').size().reindex(fam.index).to_numpy()
        family.append(fs)
        out[pop]={}
        for name,v in [('equal_family',fam),('equal_input',inp)]:
            out[pop][name]={k:(float(val) if np.isfinite(val) else None) for k,val in v.mean().items()}
            out[pop][name].update(interfaces=len(x),inputs=x.input_id.nunique(),groups=x.merged_group.nunique())
    return out,pd.concat(family,ignore_index=True)


def subsample_assignment(bank,indices,rank):
    bins=[[],[],[]];load=[0,0,0];pairs=bank.counts.sum(1)
    for i in sorted(indices,key=lambda j:(-int(pairs[j]),j)):
        r=min(range(3),key=lambda k:(load[k],k));bins[r].append(int(i));load[r]+=int(pairs[i])
    assert sorted(sum(bins,[]))==sorted(indices)
    return bins[rank]


def evaluate(model,bank,indices,rank,device,ship_win,parity=False,diagnostic=False):
    dist.barrier();start=time.monotonic()
    model.eval();ids=subsample_assignment(bank,indices,rank);predictions=[]
    with torch.no_grad():
        for i in ids:
            d,c,s,y=bank.batch(i,device)
            with torch.autocast('cuda',dtype=torch.bfloat16):pred=model(d,c,s)
            if parity:
                assert torch.equal(pred,s)
                predictions.append(bank.confidence[i])
            else:
                assert torch.isfinite(pred).all()
                predictions.append(pred.float().cpu().numpy())
    local=metric_rows(ids,predictions,bank,ship_win)
    gathered=[None]*3;dist.all_gather_object(gathered,local)
    metrics=group=None
    if rank==0:
        df=pd.concat(gathered,ignore_index=True).sort_values('row').reset_index(drop=True)
        assert df.row.tolist()==sorted(indices)
        meta=bank.index.iloc[df.row.to_numpy()][KEY+['merged_group','internal_split']].reset_index(drop=True)
        df=pd.concat([meta,df],axis=1)
        if diagnostic:df['internal_split']='fit_check'
        metrics,group=aggregate(df)
    dist.barrier()
    return metrics,group,time.monotonic()-start


def train_steps(ddp,opt,bank,draws,rank,device,cfg,stage,run,epoch,check_grad=False):
    ddp.train();dist.barrier();start=time.monotonic()
    totals=torch.zeros(3,dtype=torch.float64,device=device);total=0
    param_grad={}
    for step,slots in enumerate(draws,1):
        i=int(slots[rank]);real=i>=0;nreal=int((slots>=0).sum())
        assert nreal==3 or (nreal==1 and step==len(draws))
        if not real:i=int(slots[0])
        d,c,s,y=bank.batch(i,device)
        if cfg['target']=='percentile':y=get_target(bank,i,device,'percentile')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):pred=ddp(d,c,s)
        loss=TF.mse_loss(pred.float(),y.float()) if cfg['target']=='percentile' else t38.pilot.centered_mse(pred,y)
        # Consensus avoids a rank proceeding to DDP backward after another detects nonfinite loss.
        finite=torch.isfinite(loss).to(torch.int32);dist.all_reduce(finite,op=dist.ReduceOp.MIN)
        if not bool(finite):raise FloatingPointError('Nonfinite loss')
        (loss*(3./nreal if real else 0.)).backward()
        norm=torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.,error_if_nonfinite=True)
        if check_grad and step<=2:
            g={k:float(p.grad.norm().item()) for k,p in ddp.module.named_parameters()}
            assert all(np.isfinite(list(g.values())))
            if step==1:assert g['readout.weight']>0 and all(g[n+'.weight']==0 for n in ('gate','value','out'))
            elif step==2:
                assert all(g[n+'.weight']>0 for n in ('gate','value','out'))
                if cfg['trainable_projections']:assert g['bin_weight']>0 and g['continuous_weight']>0
                if cfg['pooling']=='attention':assert g['attention.weight']>0
            param_grad[str(step)]=g
        opt.step();total+=nreal
        if real:
            totals[0]+=loss.detach().double();totals[1]+=1
        if rank==0:totals[2]+=(norm.detach()>1).double()
        if rank==0 and (step%250==0 or step==len(draws)):
            atomic_json(OUT/'progress.json',dict(run=run,stage=stage,epoch=epoch,step=step,steps=len(draws),
                                               elapsed_seconds=time.monotonic()-start,real_draws=total))
    dist.all_reduce(totals);assert int(totals[1].item())==total
    torch.cuda.synchronize();dist.barrier()
    return dict(loss=float((totals[0]/totals[1]).item()),real_draws=total,steps=len(draws),
                clipping_rate=float(totals[2].item()/len(draws)),seconds=time.monotonic()-start,gradient_checks=param_grad)


def checkpoint(path,model,opt,cfg,epoch,split):
    tmp=path.with_suffix('.part')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),cfg=cfg,epoch=epoch,steps=epoch*STEPS,
                    schedule_sha256=split['schedule_sha256'],val_index_sha256=split['val_index_sha256'],rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
    tmp.replace(path)


def enough(seconds=0):
    remain=json.loads((OUT/'deadline.json').read_text())['dispatch_deadline']-time.time()
    return remain>seconds


def enough_all(seconds=0):
    flag=torch.tensor([int(enough(seconds)) if dist.get_rank()==0 else 0],device=torch.cuda.current_device())
    dist.broadcast(flag,src=0)
    return bool(flag.item())


def state(run,stage,epoch=0):
    atomic_json(OUT/'active.json',dict(run_id=run,stage=stage,epoch=epoch,time=time.time()))
    atomic_json(OUT/'progress.json',dict(run=run,stage=stage,epoch=epoch,time=time.time()))


def fit_check(cfg,bank,diag,diag_draws,ship_win,rank,device,root):
    if rank==0:state(cfg['run'],'fit_check')
    model,ddp,opt=new_model(cfg,device,rank)
    before,_,_=evaluate(model,bank,diag,rank,device,ship_win,parity=True,diagnostic=True)
    stats=train_steps(ddp,opt,bank,diag_draws,rank,device,cfg,'fit_check',cfg['run'],0,True)
    after,groups,_=evaluate(model,bank,diag,rank,device,ship_win,diagnostic=True)
    if rank==0:
        a=before['fit_check']['equal_family'];b=after['fit_check']['equal_family']
        target='raw_mse' if cfg['target']=='raw' else 'percentile_mse'
        atomic_json(root/'fit_check.json',dict(run=cfg['run'],config=cfg,before=before,after=after,
                                              relative_loss_reduction=1-b[target]/a[target],**stats))
    del ddp,opt,model
    torch.cuda.empty_cache();dist.barrier()


def run_epochs(cfg,bank,schedule,ship_win,rank,device,root,split,first,last,baseline,val,val_ship_win):
    model,ddp,opt=new_model(cfg,device,rank)
    if first>1:
        ck=torch.load(root/'latest.pt',map_location=device,weights_only=True)
        assert ck['cfg']==cfg and ck['epoch']==first-1 and ck['schedule_sha256']==split['schedule_sha256'] and ck['val_index_sha256']==split['val_index_sha256']
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['rng'].cpu());torch.cuda.set_rng_state(ck['cuda_rng'].cpu(),device=device)
    else:
        # New main weights, never fit-check weights. Actual parity on a nonempty full group per rank.
        i=int(schedule[0,0,rank]);d,c,s,y=bank.batch(i,device)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):pred=model(d,c,s)
        assert torch.equal(pred,s)
        d,c,s,y=val.batch(rank,device)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):pred=model(d,c,s)
        assert torch.equal(pred,s)
        if rank==0:atomic_json(root/'epoch000.json',dict(epoch=0,metrics=baseline,reused_shipped_after_parity=True))
    frozen={k:v.detach().clone() for k,v in model.named_buffers()}
    step_est=40.
    for epoch in range(first,last+1):
        if not enough_all(max(30.,step_est*1.4)):break
        began=time.monotonic()
        if rank==0:state(cfg['run'],'screen' if epoch<=8 else 'extension',epoch)
        stats=train_steps(ddp,opt,bank,schedule[epoch-1],rank,device,cfg,'screen' if epoch<=8 else 'extension',cfg['run'],epoch,first==1 and epoch==1)
        assert stats['real_draws']==DRAWS and stats['steps']==STEPS
        assert all(torch.equal(x,frozen[k]) for k,x in model.named_buffers())
        if rank==0:
            checkpoint(root/'latest.pt',model,opt,cfg,epoch,split)
            if epoch in (8,15,25,50):checkpoint(root/f'epoch{epoch:03d}.pt',model,opt,cfg,epoch,split)
            state(cfg['run'],'evaluation',epoch)
        metrics,groups,ev=evaluate(model,bank,list(range(len(bank.index))),rank,device,ship_win)
        if rank==0:state(cfg['run'],'evaluation_val',epoch)
        vm,vg,ve=evaluate(model,val,list(range(len(val.index))),rank,device,val_ship_win)
        if rank==0:
            metrics.update(vm);groups=pd.concat([groups,vg],ignore_index=True)
        ev+=ve
        elapsed=time.monotonic()-began;step_est=elapsed
        if rank==0:
            groups.to_csv(root/f'groups{epoch:03d}.csv.gz',index=False,compression={'method':'gzip','mtime':0})
            atomic_json(root/f'epoch{epoch:03d}.json',dict(epoch=epoch,run=cfg['run'],metrics=metrics,train=stats,evaluation_seconds=ev,seconds=elapsed))
            print(f'Run {cfg["run"]:03d} epoch {epoch}: {elapsed:.2f}s; Val {metrics["Val"]["equal_family"]}',flush=True)
            atomic_json(OUT/'progress.json',dict(run=cfg['run'],stage='epoch_complete',epoch=epoch,seconds=elapsed))
        dist.barrier()
    del ddp,opt,model;torch.cuda.empty_cache();dist.barrier()
    return


def ranking(manifest,baseline):
    rows=[]
    target=baseline['Val']['equal_family']
    for cfg in manifest['configurations']:
        root=OUT/'runs'/f'{cfg["run"]:03d}'
        if not all((root/f'epoch{e:03d}.json').is_file() for e in (6,7,8)):continue
        es=[json.loads((root/f'epoch{e:03d}.json').read_text())['metrics'] for e in (6,7,8)]
        dock=float(np.mean([a['Val']['equal_family']['top1_dockq'] for a in es]))
        suc=float(np.mean([a['Val']['equal_family']['success_0.23'] for a in es]))
        spear=float(np.mean([a['Train']['equal_family']['spearman'] for a in es]))
        rows.append(dict(run=cfg['run'],val_dockq=dock,val_acceptable=suc,fit_spearman=spear,
                         improves=dock>target['top1_dockq'] or suc>target['success_0.23']))
    rows.sort(key=lambda x:(-x['val_dockq'],-x['val_acceptable'],x['run']))
    if not rows:return []
    fitbest=min(rows,key=lambda x:(-x['fit_spearman'],x['run']))
    selected=rows[:8] if any(x['improves'] for x in rows) else rows[:1]
    if fitbest['run'] not in [r['run'] for r in selected]:selected.append(fitbest)
    selected.sort(key=lambda x:(not x['improves'],-x['val_dockq'],-x['val_acceptable'],x['run']))
    atomic_json(OUT/'promotion.json',dict(ranking=rows,selected=selected,best_fit=fitbest,shipped_val=target))
    return [x['run'] for x in selected]


def run():
    rank=int(os.environ['LOCAL_RANK']);assert int(os.environ['WORLD_SIZE'])==3
    device=torch.device('cuda',rank);torch.cuda.set_device(device);torch.set_num_threads(1)
    dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    try:
        manifest=json.loads((OUT/'manifest.json').read_text());split=json.loads((OUT/'split.json').read_text())
        assert sha(OUT/'interface_index.csv')==split['index_sha256'] and sha(OUT/'schedule.npy')==split['schedule_sha256']
        idx=pd.read_csv(OUT/'interface_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
        assert len(idx)==6784 and idx.merged_group.nunique()==222
        assert sha(OUT/'val_index.csv')==split['val_index_sha256']
        vi=pd.read_csv(OUT/'val_index.csv',keep_default_na=False,dtype={k:str for k in KEY})
        assert len(vi)==1029 and vi.input_id.nunique()==363
        val=GeometryBank(VAL,vi,byte_limit=1_000_000_000)
        val.percentiles=(rankdata(val.labels,axis=1,method='average')-1)/449.
        val_ship_win=np.argmax(val.confidence,axis=1)
        bank=GeometryBank(TRAIN,idx,byte_limit=4_000_000_000)
        bank.percentiles=(rankdata(bank.labels,axis=1,method='average')-1)/449.
        bank.percentiles32=bank.percentiles.astype(np.float32)
        ship_win=np.argmax(bank.confidence,axis=1)
        schedule=np.load(OUT/'schedule.npy',allow_pickle=False);diag_draws=np.load(OUT/'fit_check_schedule.npy',allow_pickle=False)
        diag=split['fit_check_indices'];assert len(diag)==30 and schedule.shape==(50,2262,3)
        if rank==0:
            (OUT/'runs').mkdir(exist_ok=True)
            df=metric_rows(list(range(len(idx))),bank.confidence,bank,ship_win)
            baseline,groups=aggregate(pd.concat([idx[KEY+['merged_group','internal_split']],df],axis=1))
            vf=metric_rows(list(range(len(vi))),val.confidence,val,val_ship_win)
            vb,vg=aggregate(pd.concat([vi[KEY+['merged_group','internal_split']],vf],axis=1))
            baseline.update(vb);groups=pd.concat([groups,vg],ignore_index=True)
            atomic_json(OUT/'baseline.json',baseline);groups.to_csv(OUT/'baseline_groups.csv',index=False)
        bas=[baseline if rank==0 else None];dist.broadcast_object_list(bas,src=0);baseline=bas[0]
        config={c['run']:c for c in manifest['configurations']}
        # Any failed configuration is excluded rather than rerun with changed hyperparameters.
        failures=json.loads((OUT/'failures.json').read_text()) if (OUT/'failures.json').exists() else {}
        mode=os.getenv('SWEEP_MODE','screen')
        if mode=='screen':
            for run_id in manifest['screen_order']:
                if str(run_id) in failures:continue
                root=OUT/'runs'/f'{run_id:03d}'
                if (root/'epoch008.json').exists():continue
                if not enough_all(45):break
                if rank==0:root.mkdir(exist_ok=True)
                dist.barrier()
                cfg=config[run_id]
                if not (root/'fit_check.json').exists():fit_check(cfg,bank,diag,diag_draws,ship_win,rank,device,root)
                # Resume only a completed evaluation checkpoint, if this was a deadline-resumed screen.
                completed=max([0]+[int(p.stem[5:]) for p in root.glob('epoch*.json')])
                if completed<8:run_epochs(cfg,bank,schedule,ship_win,rank,device,root,split,completed+1,8,baseline,val,val_ship_win)
                if not enough_all(45):break
            if rank==0:
                complete=[i for i in manifest['screen_order'] if (OUT/'runs'/f'{i:03d}'/'epoch008.json').exists()]
                atomic_json(OUT/'screen_summary.json',dict(completed=complete,failures=failures,planned=manifest['screen_order'],deadline_reached=not enough(45)))
                state(0,'screen_done')
        elif mode=='extend':
            selected=ranking(manifest,baseline) if rank==0 else None
            obj=[selected];dist.broadcast_object_list(obj,src=0);selected=obj[0]
            for milestone in (15,25,50):
                for run_id in selected:
                    if str(run_id) in failures:continue
                    root=OUT/'runs'/f'{run_id:03d}'
                    done=max([0]+[int(p.stem[5:]) for p in root.glob('epoch*.json')])
                    if done>=milestone:continue
                    if not enough_all(45):break
                    run_epochs(config[run_id],bank,schedule,ship_win,rank,device,root,split,done+1,milestone,baseline,val,val_ship_win)
                if not enough_all(45):break
            if rank==0:
                atomic_json(OUT/'extension_summary.json',dict(selected=selected,deadline_reached=not enough(45)))
                state(0,'extension_done')
        else:raise ValueError(mode)
    finally:dist.destroy_process_group()


def preflight():
    weights=t38.pilot.shipped_weights()
    counts=torch.tensor([3,0,2,1],dtype=torch.long);delta=torch.tensor([[4.,1.,0],[5.,1.,0],[8.,0,0],[3.,1.,0],[11.,0,0],[2.,0,0]])
    s=torch.tensor([.23,.33,.66,.8]);target=torch.tensor([.2,.4,.9,.3])
    manifest=json.loads((OUT/'manifest.json').read_text())
    seen=set();results=[]
    for cfg in manifest['configurations'][:96]:
        key=(cfg['pooling'],cfg['width'],cfg['trainable_projections'])
        if key in seen:continue
        seen.add(key);torch.manual_seed(INIT_SEED)
        m=Correction(cfg,weights)
        assert torch.equal(m(delta,counts,s),s)
        with torch.no_grad():m.readout.weight.fill_(.01)
        pred=m(delta,counts,s);assert pred[1]==s[1]
        t38.pilot.centered_mse(pred,target).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
        assert all(getattr(m,k).weight.grad.norm()>0 for k in ('value','gate','out'))
        # Pair-order permutation within each pose keeps pool invariant.
        reverse=torch.tensor([2,1,0,4,3,5])
        torch.testing.assert_close(m(delta[reverse],counts,s),pred,rtol=1e-5,atol=1e-6)
        results.append(dict(pooling=cfg['pooling'],width=cfg['width'],trainable=cfg['trainable_projections'],params=sum(p.numel() for p in m.parameters())))
    atomic_json(OUT/'preflight.json',dict(verified=len(results),axis_variants=results,checkpoint_sha256=sha(t38.pilot.CHECKPOINT),no_optimizer_steps=True))
    assert len(results)==16
    print('All 16 distinct pooling/width/projection architectures passed CPU parity, gradient and order-invariance checks.',flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='preflight':preflight()
    else:run()
