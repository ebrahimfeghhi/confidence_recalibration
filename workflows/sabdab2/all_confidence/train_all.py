"""Fine-tune the original confidence head on its four supervised objectives."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "triangle_lora"))
from schedule import POSES_PER_EPOCH, UPDATES_PER_EPOCH, group_key, make_schedule, schedule_digest

CROP = 768
LR = 1e-4
WARMUP = 20
EPOCHS = 2
NAMES = ("pae", "pde", "plddt", "resolved")


def configure_runtime(path):
    sys.path.insert(0, str(path))
    import data
    import train as runtime
    from protenix.data.constants import PRO_STD_RESIDUES
    base_crop = data.feature_crop
    base_decode = data.decode_bundle

    def attach_lddt(z, native, pair, keep, pose_indices=None):
        batch, atoms = base_crop(z, native, pair, keep, pose_indices)
        keys = native["atom_keys"][atoms]
        if np.any(native["is_ligand"][atoms]):
            raise ValueError("The frozen protein-only cohort contains a ligand")
        # Native AddAtomArrayAnnot.add_plddt_m_rep_atom_mask, specialized to
        # this protein-only cohort. UNK is in Protenix's PRO_STD_RESIDUES.
        rep = np.isin(keys[:, 2], tuple(PRO_STD_RESIDUES)) & (keys[:, 3] == "CA")
        batch["features"]["plddt_m_rep_atom_mask"] = torch.from_numpy(rep)
        return batch, atoms

    def decode(generation, bundle):
        result = base_decode(generation, bundle)
        # The compressed source is no longer needed once the verified
        # anonymous decoded buffer exists. Preserve the prefetched crop/mmap.
        try:
            with (bundle / "trunk.npz.shuffle.zst").open("rb") as source:
                os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass
        return result

    data.feature_crop, data.decode_bundle = attach_lddt, decode
    return runtime


class AllLosses:
    def __init__(self, config):
        from protenix.model.loss import (PAELoss, PDELoss, PLDDTLoss,
                                         ExperimentallyResolvedLoss,
                                         calculate_atom_bespoke_lddt)
        self.pae = PAELoss(**config.loss.pae)
        self.pde = PDELoss(**config.loss.pde)
        self.plddt = PLDDTLoss(**config.loss.plddt)
        self.resolved = ExperimentallyResolvedLoss(**config.loss.resolved)
        self.atom_lddt = calculate_atom_bespoke_lddt
        # Stage 3 turns on alpha_pae=1.0; the three other terms retain
        # alpha_except_pae=1.0. Preserve the native global confidence multiplier.
        config.loss.weight.alpha_pae = 1.0
        weight = config.loss.weight
        self.weights = (float(weight.alpha_confidence * weight.alpha_pae),
                        *([float(weight.alpha_confidence * weight.alpha_except_pae)] * 3))
        if not all(w > 0 for w in self.weights):
            raise ValueError(f"Expected all four confidence losses to be active: {self.weights}")

    def __call__(self, logits, pose, batch, index):
        plddt, pae, pde, resolved = (value.float() for value in logits)
        coords = batch["true_coordinate"][index]
        mask = batch["coordinate_mask"][index].bool()
        features = batch["features"]
        rep = features["plddt_m_rep_atom_mask"][mask]
        if not rep.any() or not mask.any():
            raise ValueError("No experimentally observed protein representatives for pLDDT")
        with torch.no_grad():
            atom_lddt, atom_weight = self.atom_lddt(
                pred_coordinate=pose[..., mask, :].detach(),
                true_coordinate=coords[mask],
                is_nucleotide=torch.zeros_like(rep),
                is_polymer=torch.ones_like(rep, dtype=torch.long),
                rep_atom_mask=rep,
            )
        return torch.stack((
            self.pae(logits=pae, pred_coordinate=pose.detach(), true_coordinate=coords,
                     coordinate_mask=mask, frame_atom_index=batch["frames"],
                     rep_atom_mask=batch["pae_rep"], has_frame=features["has_frame"].bool()),
            self.pde(logits=pde, pred_coordinate=pose.detach(), true_coordinate=coords,
                     coordinate_mask=mask, rep_atom_mask=features["distogram_rep_atom_mask"]),
            self.plddt.forward_given_atom_lddt(plddt[..., mask, :], atom_lddt, atom_weight),
            self.resolved(logits=resolved, coordinate_mask=mask),
        ))


def make_head(runtime, shipped, device):
    from protenix.model.modules.confidence import ConfidenceHead
    from dead_ops import SHIPPED_OPS, skip_verified, verified_modules
    config = runtime.confidence_config(device)
    model = ConfidenceHead(**config.model.confidence_head)
    checkpoint = torch.load(shipped, weights_only=True, map_location="cpu", mmap=True)
    state = checkpoint.get("model", checkpoint)
    prefix = "confidence_head."
    weights = {name.removeprefix("module.")[len(prefix):]: value
               for name, value in state.items() if name.removeprefix("module.").startswith(prefix)}
    model.load_state_dict(weights, strict=True)
    del checkpoint, state, weights
    model.to(device).train()
    # The ten original zero-residual operations remain frozen; all live
    # pair and single operations and all readouts train.
    model.pairformer_stack.blocks_per_ckpt = None
    dead = verified_modules(model, config.triangle_multiplicative,
                            config.triangle_attention, required=SHIPPED_OPS)
    for module in dead.values():
        module.requires_grad_(False)
    calls = skip_verified(dead)
    return model, config, dead, calls


def forward(model, config, batch, pose):
    mixed = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if pose.is_cuda else nullcontext()
    with mixed:
        return model(input_feature_dict=batch["features"], s_inputs=batch["s_inputs"],
                     s_trunk=batch["single"], z_trunk=batch["pair"], pair_mask=None,
                     x_pred_coords=pose, triangle_multiplicative=config.triangle_multiplicative,
                     triangle_attention=config.triangle_attention, inplace_safe=False)


def make_eval_head(model, config, device):
    from protenix.model.modules.confidence import ConfidenceHead
    from dead_ops import SHIPPED_OPS, skip_verified, verified_modules
    import lean_readouts
    evaluated = ConfidenceHead(**config.model.confidence_head).to(device)
    evaluated.load_state_dict(model.state_dict(), strict=True)
    evaluated.requires_grad_(False).eval()
    wrapper = SimpleNamespace(confidence_head=evaluated)
    lean_readouts.install(wrapper, pae_only=True)
    lean_readouts.drop_single_pathway(wrapper)
    evaluated.pairformer_stack.blocks_per_ckpt = None
    dead = verified_modules(evaluated, config.triangle_multiplicative,
                            config.triangle_attention, required=SHIPPED_OPS)
    skip_verified(dead)
    return evaluated


def optimizer_for(model, device):
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                            lr=LR, betas=(0.9, 0.95), eps=1e-8,
                            weight_decay=1e-8, fused=(device.type=="cuda"))


def smoke(runtime, model, config, objective, groups, release, labels, roles, plans, device, out):
    group = (min(groups, key=lambda row: plans[row["input_id"]]["tokens"]) if device.type=="cpu"
             else min(groups, key=lambda row: abs(plans[row["input_id"]]["tokens"]-CROP)))
    group = runtime.training_groups_for_epoch([group],0,True)[0]
    cases = runtime.load_batch(release,labels,roles,group,0,CROP,pose_mapped_crop=True)
    case = next(c for c in cases if 0 in c.get("pose_indices",range(30)))
    index = list(case.get("pose_indices",range(30))).index(0)
    batch = runtime.to_device(case,device)
    pose = batch["positions"][index:index+1]
    opt = optimizer_for(model,device)
    prediction = forward(model,config,batch,pose)
    components = objective(prediction,pose,batch,index)
    assert components.shape == (4,) and torch.isfinite(components).all()
    (components*components.new_tensor(objective.weights)).sum().backward()
    params=dict(model.named_parameters())
    readouts=("linear_no_bias_pae.weight", "linear_no_bias_pde.weight", "plddt_weight", "resolved_weight")
    for name in readouts:
        grad=params[name].grad
        if grad is None or not torch.isfinite(grad).all() or not grad.abs().max().item():
            raise RuntimeError(f"No finite nonzero gradient in {name}")
    active=[p for p in params.values() if p.requires_grad]
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in active):
        missing=[name for name,p in params.items() if p.requires_grad and p.grad is None]
        raise RuntimeError(f"Missing or nonfinite trainable gradients: {missing}")
    torch.nn.utils.clip_grad_norm_(active,25,error_if_nonfinite=True)
    opt.param_groups[0]["lr"]=LR/WARMUP
    opt.step()
    model.eval()
    evaluated=make_eval_head(model,config,device)
    with torch.no_grad():
        expected=forward(model,config,batch,pose)[1]
        observed=runtime.forward_pae(evaluated,config,batch,pose)
        torch.testing.assert_close(expected,observed,rtol=2e-3,atol=2e-3)
    result=dict(device=str(device),tokens=len(batch["features"]["asym_id"]),
                raw_losses=dict(zip(NAMES,map(float,components.detach().cpu()))),
                native_weights=dict(zip(NAMES,objective.weights)),
                readout_gradients={name:float(params[name].grad.abs().max()) for name in readouts},
                trainable_parameters=sum(p.numel() for p in active))
    output=out/f"{device.type}-preflight.json"
    write_json(output,result)
    print(json.dumps(result,indent=2),flush=True)


def write_json(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def save(path,state):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(state,stream)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def training(args,runtime,model,config,objective,dead,calls,groups,validation,evaluation,
             counts,release,labels,roles,plans,device,rank,world,identity):
    from report import summarize_checkpoint
    from dead_ops import check_training
    params=[p for p in model.parameters() if p.requires_grad]
    sizes=[p.numel() for p in params]
    optimizer=optimizer_for(model,device)
    weights=torch.tensor(objective.weights,dtype=torch.float32,device=device)

    def barrier():
        if world>1:
            dist.barrier()

    def evaluate(epoch):
        evaluated=make_eval_head(model,config,device)
        for name,entries in (("val",validation),("train_random500",evaluation)):
            path=args.output/f"{name}_epoch{epoch:02d}.csv"
            existed=[path.is_file() if rank==0 else None]
            if world>1:
                dist.broadcast_object_list(existed,src=0)
            if not existed[0]:
                runtime.validate_checkpoint(path,evaluated,config,objective.pae,release,labels,
                                            roles,entries,plans,device,world,rank)
            if rank==0:
                report=summarize_checkpoint(path,counts[name])
                print(f"{name} epoch {epoch}: {report['fine_tuned']['selected_mean_dockq']:.6f} top-1 DockQ, "
                      f"PAE {report['mean_pae_loss']:.6f}",flush=True)
            barrier()
        del evaluated
        torch.cuda.empty_cache()

    step=0
    totals={"raw_loss_sums":[0.0]*4,"poses":0,"seconds":0.0}
    if args.resume:
        prior=torch.load(args.resume,weights_only=True,map_location="cpu")
        if prior["identity"]!=identity:
            raise ValueError("Resume manifest, source, weights, schedule, or run settings changed")
        step=prior["step"]
        model.load_state_dict(prior["head"],strict=True)
        optimizer.load_state_dict(prior["optimizer"])
        if step%UPDATES_PER_EPOCH:
            totals=prior["totals"]
        else:
            evaluate(step//UPDATES_PER_EPOCH)
    for epoch in range(step//UPDATES_PER_EPOCH,EPOCHS):
        offset=step%UPDATES_PER_EPOCH
        schedule=make_schedule(runtime.training_groups_for_epoch(groups,epoch,True),epoch)
        signature=schedule_digest(schedule)
        if offset and (prior["schedule_digest"]!=signature or
                       totals["poses"]!=sum(sum(len(g["samples"]) for g in b) for _,b in schedule[:offset])):
            raise ValueError("Invalid resume cursor")
        local=[(window,runtime.assign_ranks(batch,world,plans,lambda _:CROP)[rank],
                sum(len(g["samples"]) for g in batch)) for window,batch in schedule[offset:]]
        reads={}
        for win,batch,_count in local:
            for group in batch:
                reads.setdefault((win,*group_key(group)),group)

        def load(group):
            cases=runtime.load_batch(release,labels,roles,group,epoch,CROP,pose_mapped_crop=True)
            assert sorted(p for case in cases for p in case.get("pose_indices",range(30)))==list(range(30))
            return cases

        prefetch=runtime.prefetch(iter(reads.values()),load)
        window_cache={}
        window_id=None
        started=monotonic()-totals["seconds"]
        model.train()
        try:
            for index,(window,batch,count) in enumerate(local,offset+1):
                if window!=window_id:
                    window_cache.clear()
                    window_id=window
                optimizer.zero_grad(set_to_none=True)
                sums=torch.zeros(4,device=device)
                for group in batch:
                    key=group_key(group)
                    if key not in window_cache:
                        window_cache[key]=next(prefetch)
                    requested=set(group["samples"])
                    for case in window_cache[key]:
                        indices=[i for i,s in enumerate(case.get("pose_indices",range(30))) if s in requested]
                        if not indices:
                            continue
                        device_case=runtime.to_device(case,device)
                        for pos in indices:
                            pose=device_case["positions"][pos:pos+1]
                            loss=objective(forward(model,config,device_case,pose),pose,device_case,pos)
                            (loss.dot(weights)/count).backward()
                            sums+=loss.detach()
                        del device_case
                if any(p.grad is None for p in params):
                    raise RuntimeError("A live parameter was omitted from the objective")
                gradients=torch.cat([p.grad.flatten() for p in params]).cpu()
                measured=sums.cpu()
                if world>1:
                    dist.all_reduce(gradients)
                    dist.all_reduce(measured)
                grads=gradients.to(device)
                for parameter,grad in zip(params,grads.split(sizes),strict=True):
                    parameter.grad=grad.view_as(parameter)
                norm=torch.nn.utils.clip_grad_norm_(params,25,error_if_nonfinite=True)
                for setting in optimizer.param_groups:
                    setting["lr"]=LR*min(1,(step+1)/WARMUP)
                optimizer.step()
                step+=1
                totals["poses"]+=count
                totals["raw_loss_sums"]=[a+b for a,b in zip(totals["raw_loss_sums"],measured.tolist())]
                totals["seconds"]=monotonic()-started
                if not all(math.isfinite(x) for x in totals["raw_loss_sums"]):
                    raise RuntimeError("Nonfinite confidence objective")
                if rank==0 and (index in (1,5,UPDATES_PER_EPOCH) or index%25==0):
                    mean=[x/totals["poses"] for x in totals["raw_loss_sums"]]
                    print(f"epoch {epoch+1} update {index}/{UPDATES_PER_EPOCH} "
                          f"raw {dict(zip(NAMES,mean))} weighted {sum(x*w for x,w in zip(mean,objective.weights)):.8g} "
                          f"gradient {float(norm):.5g} elapsed {totals['seconds']:.0f}s "
                          f"projected {totals['seconds']*UPDATES_PER_EPOCH/index:.0f}s",flush=True)
                if index%267==0:
                    if rank==0:
                        suffix="" if index==UPDATES_PER_EPOCH else f"-q{index//267}"
                        save(args.output/f"epoch{epoch+1:02d}{suffix}.pt",
                             dict(identity=identity,step=step,schedule_digest=signature,
                                  totals=totals,head={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                  optimizer=optimizer.state_dict()))
                    barrier()
        finally:
            prefetch.close()
        check_training(dead,calls)
        if totals["poses"]!=POSES_PER_EPOCH:
            raise RuntimeError("Training pose coverage differs from the frozen epoch grid")
        if rank==0:
            write_json(args.output/f"training_epoch{epoch+1:02d}.json",{
                **totals,"mean_raw_losses":dict(zip(NAMES,[x/totals["poses"] for x in totals["raw_loss_sums"]])),
                "loss_weights":dict(zip(NAMES,objective.weights))})
        window_cache.clear()
        totals={"raw_loss_sums":[0.0]*4,"poses":0,"seconds":0.0}
        evaluate(epoch+1)
    if rank==0:
        write_json(args.output/"complete.json",{"epochs":EPOCHS,"steps":step})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","manifest","train-cohort","shipped","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--smoke",choices=("cpu","cuda"))
    parser.add_argument("--resume",type=Path)
    args=parser.parse_args()
    runtime=configure_runtime(args.runtime)
    from train_triangles import cohorts
    torch.set_num_threads(1)
    torch.manual_seed(42)
    manifest,digest,groups,validation,evaluation,counts=cohorts(args.manifest,args.train_cohort)
    release,labels=Path(manifest["release"]),Path(manifest["labels"])
    _,roles,plans=runtime.inventories(release)
    rank,world=int(os.environ.get("RANK","0")),int(os.environ.get("WORLD_SIZE","1"))
    device=torch.device("cpu" if args.smoke=="cpu" else f"cuda:{os.environ.get('LOCAL_RANK','0')}")
    if device.type=="cuda":
        torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group("gloo",timeout=timedelta(hours=2))
    args.output.mkdir(parents=True,exist_ok=True)
    model,config,dead,calls=make_head(runtime,args.shipped,device)
    objective=AllLosses(config)
    if args.smoke:
        smoke(runtime,model,config,objective,groups,release,labels,roles,plans,device,args.output)
        return
    identity=dict(manifest=digest,cohort=runtime.file_sha256(args.train_cohort),
                  shipped=runtime.file_sha256(args.shipped),lr=LR,weights=objective.weights,
                  runtime={p.name:runtime.file_sha256(p) for p in sorted(args.runtime.glob("*.py"))},
                  training=runtime.file_sha256(Path(__file__)),schedule=runtime.file_sha256(ROOT.parent/"triangle_lora/schedule.py"),
                  protenix=__import__("protenix").__file__)
    if rank==0:
        print(f"Full confidence head: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} live parameters, "
              f"{len(dead)} skipped operations, native loss weights {dict(zip(NAMES,objective.weights))}",flush=True)
        write_json(args.output/"run.json",identity)
    try:
        training(args,runtime,model,config,objective,dead,calls,groups,validation,evaluation,counts,
                 release,labels,roles,plans,device,rank,world,identity)
    finally:
        if world>1:
            dist.destroy_process_group()


if __name__=="__main__":
    main()
