"""Exact 100-step three-GPU benchmark of a residual pair-distance correction."""
import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as TF
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from stage import OUT,STEPS,NUM_GROUPS,SEEDS,SAMPLES,sha,atomic_json

CHECKPOINT=Path.home()/'checkpoint/protenix-v2.pt'
PREFIX='module.confidence_head.'
KEYS=('linear_no_bias_d.weight','linear_no_bias_d_wo_onehot.weight','lower_bins','upper_bins')
WARMUP=10


def shipped_weights():
    model=torch.load(CHECKPOINT,map_location='cpu',weights_only=True,mmap=True)['model']
    values=[model[PREFIX+k].detach().clone().float() for k in KEYS]
    assert tuple(values[0].shape)==(256,39) and tuple(values[1].shape)==(256,1)
    assert values[2].shape==values[3].shape==(39,)
    assert all(t.isfinite().all() for t in values)
    return values


class PoseCorrection(nn.Module):
    def __init__(self,weights):
        super().__init__()
        b,c,lower,upper=weights
        self.register_buffer('bin_weight',b.T.contiguous())
        self.register_buffer('continuous_weight',c[:,0].contiguous())
        self.register_buffer('lower',lower)
        self.register_buffer('upper',upper)
        self.score_embed=nn.Linear(1,256)
        self.norm=nn.LayerNorm(256)
        self.value=nn.Linear(256,16)
        self.gate=nn.Linear(256,16)
        self.out=nn.Linear(16,256)
        self.readout=nn.Linear(257,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def embed_distance(self,ds):
        # Native one_hot uses strict lower < d < upper; exact edges give all-zero binned projection.
        idx=torch.bucketize(ds,self.upper,right=False).clamp_max(len(self.upper)-1)
        valid=(ds>self.lower[idx])&(ds<self.upper[idx])
        return TF.embedding(idx,self.bin_weight)*valid[:,None]+ds[:,None]*self.continuous_weight

    def forward(self,delta,counts,score):
        assert score.ndim==1 and counts.shape==score.shape
        ds=torch.linalg.vector_norm(delta.float(),dim=-1)
        pose=torch.repeat_interleave(torch.arange(len(score),device=score.device),counts,output_size=len(delta))
        x=self.embed_distance(ds)+self.score_embed(score[:,None]).float()[pose]
        h=self.norm(x)
        residual=self.out(TF.silu(self.gate(h))*self.value(h)).float()
        z=x+residual
        sum_z=torch.segment_reduce(z,reduce='sum',lengths=counts,axis=0)
        pooled=sum_z/counts.clamp_min(1).float()[:,None]
        correction=self.readout(torch.cat((pooled,torch.log1p(counts.float())[:,None]),dim=-1)).flatten().float()
        correction=torch.where(counts>0,correction,torch.zeros_like(correction))
        return score+correction


def centered_mse(pred,target):
    return ((pred-pred.mean())-(target-target.mean())).square().mean()


def load_batch(slot,device):
    t=time.perf_counter()
    with np.load(OUT/'groups'/f'{slot:03d}.npz',allow_pickle=False) as z:
        delta=z['delta'];counts=z['counts'];score=z['iptm'];target=z['dockq']
        assert delta.shape==(int(counts.sum()),3) and counts.shape==score.shape==target.shape==(450,)
        assert np.array_equal(z['seed_ids'],SEEDS) and np.array_equal(z['sample_ids'],SAMPLES)
    arrays=[delta,counts,score,target]
    if device.type=='cuda':
        ts=[torch.from_numpy(x).pin_memory().to(device,non_blocking=True) for x in arrays]
    else:
        ts=[torch.from_numpy(x).to(device) for x in arrays]
    return ts,time.perf_counter()-t


def preflight():
    start=time.monotonic()
    from protenix.model.utils import one_hot
    weights=shipped_weights()
    model=PoseCorrection(weights)
    b,c,lo,hi=weights
    edge=torch.cat([lo,hi,lo-.00001,lo+.00001,torch.tensor([0.,1.,3.25,13.,55.,1e6+1])])
    expected=TF.linear(one_hot(edge,lo,hi),b)+TF.linear(edge[:,None],c)
    measured=model.embed_distance(edge)
    torch.testing.assert_close(measured,expected,rtol=1e-6,atol=1e-6)
    # Include an empty mask, prove zero-at-init and nonzero gradient path without an optimizer update.
    counts=torch.tensor([2,0,3,1],dtype=torch.long)
    delta=torch.tensor([[4.,0,0],[5.,0,0],[1.,0,0],[8.,0,0],[11.,0,0],[2.,0,0]])
    s=torch.tensor([.23,.33,.66,.8]);y=torch.tensor([.2,.4,.9,.3])
    out=model(delta,counts,s)
    assert torch.equal(out,s)
    loss=centered_mse(out,y);loss.backward()
    assert model.readout.weight.grad.norm().item()>0
    assert model.gate.weight.grad.norm().item()==0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():model.readout.weight.fill_(.01)
    out=model(delta,counts,s);assert out[1]==s[1]
    centered_mse(out,y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(getattr(model,n).weight.grad.norm().item()>0 for n in ('gate','value','out'))
    audit=dict(checkpoint=str(CHECKPOINT),checkpoint_sha256=sha(CHECKPOINT),checkpoint_keys=[PREFIX+k for k in KEYS],
               shapes=[list(x.shape) for x in weights],lower_bins=lo.tolist(),upper_bins=hi.tolist(),
               max_native_projection_difference=float((measured-expected).abs().max()),
               trainable_parameters=sum(p.numel() for p in model.parameters()),
               verified_init_identity=True,verified_empty_mask=True,verified_bottleneck_gradient_path=True,
               cpu_test_only_no_optimizer_steps=True,seconds=time.monotonic()-start)
    atomic_json(OUT/'model_preflight.json',audit)
    print(json.dumps(audit,indent=2),flush=True)


def group_value(x,operation=dist.ReduceOp.SUM):
    v=torch.tensor(float(x),device=torch.device('cuda',torch.cuda.current_device()),dtype=torch.float64)
    dist.all_reduce(v,op=operation)
    return v.item()


def loss_batch(model,data):
    delta,counts,s,y=data
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=model(delta,counts,s)
    return centered_mse(pred.float(),y.float()),pred


def run():
    began=time.monotonic()
    rank=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    assert world==3
    device=torch.device('cuda',rank);torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group('nccl',timeout=timedelta(seconds=180))
    try:
        manifest=json.loads((OUT/'manifest.json').read_text())
        stage=json.loads((OUT/'stage_summary.json').read_text())
        checks=json.loads((OUT/'model_preflight.json').read_text())
        assert stage['completed']==NUM_GROUPS and not stage['failures'] and stage['manifest_sha256']==sha(OUT/'manifest.json')
        assert checks['verified_init_identity'] and checks['verified_bottleneck_gradient_path']
        assert len(manifest['schedule'])==STEPS
        torch.manual_seed(20261219)
        model=PoseCorrection(shipped_weights()).to(device)
        frozen_before={k:v.detach().clone() for k,v in model.named_buffers()}
        original_trainable={k:v.detach().clone() for k,v in model.named_parameters()}
        nparams=sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert nparams==checks['trainable_parameters']
        ddp=DDP(model,device_ids=[rank],broadcast_buffers=False)
        optimizer=torch.optim.AdamW(ddp.parameters(),lr=.001,weight_decay=.01,betas=(.9,.999))
        fixed,_=load_batch(manifest['schedule'][0][rank],device)
        with torch.no_grad():initial_loss,pred=loss_batch(ddp,fixed)
        torch.cuda.synchronize()
        identity=bool(torch.equal(pred,fixed[2]))
        assert group_value(int(identity))==world and torch.isfinite(initial_loss)
        initial_group_loss=group_value(initial_loss.item())/world
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        step_records=[];steps=0
        loop_start=time.perf_counter();warmup_end=None
        for step,slots in enumerate(manifest['schedule'],start=1):
            assert step<=STEPS
            torch.cuda.synchronize();t0=time.perf_counter()
            batch,load_seconds=load_batch(slots[rank],device)
            optimizer.zero_grad(set_to_none=True)
            loss,pred=loss_batch(ddp,batch)
            assert torch.isfinite(loss) and torch.isfinite(pred).all()
            loss.backward()
            grad_finite=all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in ddp.parameters())
            assert grad_finite
            grad_detail={}
            if step<=2:
                grad_detail={k:float(v.grad.norm().item()) for k,v in model.named_parameters()}
                if step==1:
                    assert grad_detail['readout.weight']>0
                    assert all(grad_detail[n+'.weight']==0 for n in ('gate','value','out'))
                else:
                    assert all(grad_detail[n+'.weight']>0 for n in ('gate','value','out'))
            norm=float(torch.nn.utils.clip_grad_norm_(ddp.parameters(),1.0,error_if_nonfinite=True).item())
            optimizer.step();steps+=1
            torch.cuda.synchronize()
            local=time.perf_counter()-t0
            local_r=dict(rank=rank,slot=int(slots[rank]),pairs=int(len(batch[0])),
                         empty_poses=int((batch[1]==0).sum().item()),loss=float(loss.item()),
                         preclip_grad_norm=norm,load_seconds=load_seconds,wall_seconds=local,
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
                         peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576,
                         first_step_gradient_norms=grad_detail,finite_gradients=grad_finite)
            gathered=[None]*world
            dist.all_gather_object(gathered,local_r)
            wall=max(x['wall_seconds'] for x in gathered)
            if rank==0:
                rec=dict(step=step,global_examples=450*world,global_pairs=sum(x['pairs'] for x in gathered),
                         step_seconds=wall,loss=float(np.mean([x['loss'] for x in gathered])),
                         grad_norm=float(np.mean([x['preclip_grad_norm'] for x in gathered])),ranks=gathered)
                step_records.append(rec)
                with (OUT/'steps.jsonl').open('a') as f:f.write(json.dumps(rec)+'\n')
                if step<=2 or step%10==0:
                    print(f'Global step {step}/100, loss {rec["loss"]:.6f}, {wall:.3f}s, grad {rec["grad_norm"]:.6f}',flush=True)
                    atomic_json(OUT/'train_progress.json',dict(completed=step,total=STEPS,step_seconds=wall,loss=rec['loss'],
                                                               elapsed_seconds=time.monotonic()-began))
            del batch,loss,pred
            if step==WARMUP:warmup_end=time.perf_counter()
        loop_end=time.perf_counter();assert warmup_end is not None
        assert steps==STEPS
        with torch.no_grad():final_loss,final_pred=loss_batch(ddp,fixed)
        torch.cuda.synchronize()
        assert torch.isfinite(final_loss) and torch.isfinite(final_pred).all()
        unchanged=all(torch.equal(v,frozen_before[k]) for k,v in model.named_buffers())
        assert unchanged and group_value(int(unchanged))==world
        change={k:float((v-original_trainable[k]).norm().item()) for k,v in model.named_parameters()}
        assert all(x>0 for k,x in change.items() if k.endswith('weight'))
        rank_summary=dict(rank=rank,initial_identity=identity,initial_fixed_loss=float(initial_loss.item()),
                          final_fixed_loss=float(final_loss.item()),frozen_unchanged=unchanged,parameter_change_norms=change,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/1048576,
                          steps=steps,device=torch.cuda.get_device_name(rank),loop_wall_seconds=loop_end-loop_start,
                          steady_loop_seconds=loop_end-warmup_end,warmup_loop_seconds=warmup_end-loop_start)
        summaries=[None]*world;dist.all_gather_object(summaries,rank_summary)
        if rank==0:
            steady=step_records[WARMUP:];warm=step_records[:WARMUP]
            secs=float(np.sum([r['step_seconds'] for r in step_records]))
            steady_secs=float(np.sum([r['step_seconds'] for r in steady]))
            steady_loop=max(r['steady_loop_seconds'] for r in summaries)
            loop_wall=max(r['loop_wall_seconds'] for r in summaries)
            steady_mean=steady_loop/len(steady)
            estimated_steps=int(np.ceil(manifest['full_interfaces']/world))
            summary=dict(global_steps=steps,world_size=world,groups_per_step=world,poses_per_group=450,
                         total_pose_interface_examples=steps*world*450,unique_physical_poses=manifest['selected_unique_poses'],
                         selected_interfaces=NUM_GROUPS,selected_inputs=manifest['selected_inputs'],selected_families=manifest['selected_families'],
                         total_pairs=int(sum(r['global_pairs'] for r in step_records)),
                         initial_fixed_batch_loss=initial_group_loss,final_fixed_batch_loss=float(np.mean([r['final_fixed_loss'] for r in summaries])),
                         warmup_steps=WARMUP,warmup_mean_step_seconds=float(np.mean([r['step_seconds'] for r in warm])),
                         steady_mean_step_seconds=steady_mean,steady_compute_mean_step_seconds=steady_secs/len(steady),
                         actual_warmup_mean_step_seconds=max(r['warmup_loop_seconds'] for r in summaries)/WARMUP,
                         steady_median_step_seconds=float(np.median([r['step_seconds'] for r in steady])),
                         steady_examples_per_second=len(steady)*world*450/steady_loop,
                         total_examples_per_second=steps*world*450/loop_wall,unique_poses_per_second=manifest['selected_unique_poses']/loop_wall,
                         measured_step_seconds=secs,training_loop_seconds=loop_wall,steady_loop_seconds=steady_loop,job_wall_seconds=time.monotonic()-began,
                         full_epoch_steps=estimated_steps,estimated_full_epoch_seconds=steady_mean*estimated_steps,
                         full_epoch_examples=manifest['full_pose_interface_examples'],full_epoch_unique_poses=manifest['full_unique_poses'],
                         empty_poses=int(sum(sum(x['empty_poses'] for x in r['ranks']) for r in step_records)),
                         trainable_parameters=nparams,rank_summaries=summaries,first_two_steps=step_records[:2],
                         precision='FP32 checkpoint buffers and parameter masters, BF16 autocast linear operations, FP32 pooling and centered MSE',
                         batch_weighting='one full 450-pose reference interface on each rank; DDP averages the three per-interface MSEs')
            atomic_json(OUT/'train_summary.json',summary)
            print(json.dumps(summary,indent=2),flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('preflight','run'));a=p.parse_args()
    if a.mode=='preflight':preflight()
    else:run()
