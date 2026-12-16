"""Fit the bounded chain-pair correction on frozen physical features."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"pose_rank"))
from run import evaluate, groups, metrics
from reports import detailed_report
from diagnostics import summarize

CFG=json.loads((HERE/"config.json").read_text())["fit"]
# Kept in a generated dictionary so the Torch interpreter needs no Rosetta.
FIELDS=json.loads((HERE/"schema.json").read_text())


def read(path):
    return json.loads(path.read_text())


def save_json(path, payload):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def save_checkpoint(path, data):
    tmp=path.with_suffix(".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


class Pools:
    def __init__(self, root, labels, inventory):
        self.root,self.labels,self.inventory=root,labels,inventory

    def load(self,key):
        job=self.inventory[key]
        folder=self.root/job["split"]/key
        loaded=[]
        for g in job["groups"]:
            with np.load(folder/f"{g['seed']}.npz",allow_pickle=False) as f:
                raw=f["raw_iptm"]
                pairs=f["pair_values"]
                residues=f["residue_values"]
                covers=(f["pair_status"].reshape(-1)==0) & np.repeat(f["pose_status"]==0,raw.shape[1]*raw.shape[2])
                sizes=np.diff(f["residue_offsets"])
                if len(covers)*2 != len(sizes) or sizes.sum()!=len(residues):
                    raise ValueError(f"Invalid residue offsets for {key}")
                loaded.append((raw.reshape(30,-1),pairs,residues,sizes,covers,bool(np.any(f["pose_status"]))))
        each={len(row[0][0]) for row in loaded}
        if len(each)!=1:
            raise ValueError("Chain-pair axes vary across seeds")
        anchor,pair,residues,sizes,covers=(np.concatenate([row[i] for row in loaded]) for i in range(5))
        labels_path=self.labels/f"{key}.npz"
        with np.load(labels_path,allow_pickle=False) as f:
            y=f["target"]
        if anchor.shape[0]!=150 or not np.isfinite(anchor).all() or y.shape!=(5,30):
            raise ValueError("Wrong candidate grid")
        return anchor,pair,residues,sizes,covers,y


def heavy_tail(fields):
    return np.array([any(word in field for word in ("sasa","area","overlap","fa_","strain",
        "energy","contact","count","residues","buried","hbond","rep_mean","rep_p90","satisfied"))
        and not any(word in field for word in ("fraction","distance","angle")) for field in fields])


def signed_log(x, log):
    out=x.copy()
    out[:,log]=np.sign(out[:,log])*np.log1p(np.abs(out[:,log]))
    return out


def fit_scaler(pools, train):
    types=[FIELDS[k] for k in ("pair_values","residue_values")]
    accum=[(np.zeros(len(fields)),np.zeros(len(fields)),np.zeros(len(fields))) for fields in types]
    for index,key in enumerate(train,1):
        _,pair,residue,sizes,valid,_=pools.load(key)
        used=np.repeat(np.repeat(valid,2),sizes)
        for x,mask,fields,(n,s,ss) in zip((pair,residue),(valid,used),types,accum):
            z=signed_log(x[mask],heavy_tail(fields)).astype(np.float64)
            good=np.isfinite(z)
            n+=good.sum(0)
            clean=np.where(good,z,0)
            s+=clean.sum(0)
            ss+=(clean**2).sum(0)
        if index%250==0:
            print(f"Train-only standardization scanned {index:,}/{len(train):,}",flush=True)
    out={}
    for name,fields,(n,s,ss) in zip(("pair","residue"),types,accum):
        den=np.maximum(n,1)
        mean=s/den
        sd=np.sqrt(np.maximum(ss/den-mean*mean,0))
        out[name]=dict(mean=mean.tolist(),sd=np.where(sd>1e-7,sd,1).tolist(),
                       log=heavy_tail(fields).tolist(),count=n.tolist())
    return out


def normalize(x, scale, device):
    valid=np.isfinite(x)
    z=signed_log(x,np.asarray(scale["log"]))
    z=(z-np.asarray(scale["mean"],dtype=np.float32))/np.asarray(scale["sd"],dtype=np.float32)
    z=np.where(valid,z,0)
    return torch.from_numpy(np.concatenate((z,valid.astype(np.float32)),axis=1)).to(device)


def pack(samples, scaler, device):
    x,p,r,length,mask,index=[],[],[],[],[],[]
    for i,(anchor,pair,residue,sizes,valid,_y) in enumerate(samples):
        n=anchor.shape[1]
        x.append(anchor.reshape(-1))
        p.append(pair)
        r.append(residue)
        length.append(sizes)
        mask.append(valid)
        index.append(np.repeat(np.arange(i*150,(i+1)*150),n))
    residues=np.concatenate(r)
    sizes=np.concatenate(length)
    ids=np.repeat(np.arange(len(sizes),dtype=np.int64),sizes)
    raw_rep=residues[:,FIELDS["residue_values"].index("fa_rep")]
    tail=np.zeros(len(ids),dtype=bool)
    begin=0
    for count in sizes:
        end=begin+count
        if count:
            local=raw_rep[begin:end]
            eligible=np.isfinite(local)
            candidates=local[eligible]
            if len(candidates):
                take=min(len(candidates),(count+9)//10)
                cutoff=np.partition(candidates,len(candidates)-take)[len(candidates)-take]
                tail[begin:end]=eligible & (local>=cutoff)
        begin=end
    return dict(
        anchor=torch.as_tensor(np.concatenate(x),device=device,dtype=torch.float32),
        pair=normalize(np.concatenate(p),scaler["pair"],device),
        r=normalize(residues,scaler["residue"],device),
        side=torch.as_tensor(ids,device=device),
        n_side=len(sizes),
        tail=torch.as_tensor(tail,device=device,dtype=torch.float32),
        usable=torch.as_tensor(np.concatenate(mask),device=device),
        pose=torch.as_tensor(np.concatenate(index),device=device),
        batch=len(samples),
    )


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        resid=len(FIELDS["residue_values"])*2
        pair=len(FIELDS["pair_values"])*2
        self.residue=nn.Sequential(nn.Linear(resid,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.pair=nn.Sequential(nn.Linear(4*32+pair,32),nn.SiLU(),nn.Dropout(.1),nn.Linear(32,1))
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)

    def forward(self, anchor,pair,r,side,n_side,tail,usable,pose,batch):
        res=self.residue(r)

        def average(mask):
            values=res.new_zeros((n_side,32)).index_add_(0,side,res*mask[:,None])
            total=res.new_zeros(n_side).index_add_(0,side,mask)
            return values/total.clamp_min(1)[:,None]

        mean=average(torch.ones_like(tail))
        severe=average(tail)
        summary=torch.cat((mean,severe),dim=1).view(-1,128)
        raw=self.pair(torch.cat((summary,pair),dim=1)).squeeze(1)
        change=CFG["max_correction"]*torch.tanh(raw)*usable
        scores=anchor+change
        output=anchor.new_full((batch*150,),-torch.inf)
        output.scatter_reduce_(0,pose,scores,reduce="amax")
        return output.view(batch,5,30)


def loss(pred,y):
    probability=torch.softmax(pred.reshape(-1,150)/CFG["temperature"],dim=1)
    y=y.reshape(-1,150)
    return y.amax(dim=1)-(probability*y).sum(dim=1)


def selection(group, device, ready, work, batch):
    active=read(work/"active.json")
    inventory=read(Path(active["inventory"]))["inputs"]
    cache=Path(active["features"])
    labels=Path(active["labels"])
    train=[k for k,v in inventory.items() if v["split"]=="train"]
    val=[k for k,v in inventory.items() if v["split"]=="val"]
    cohorts=read(ready/"native-train/train-eval-random500.json")
    if cohorts["source_manifest_sha256"]!=read(HERE/"config.json")["manifest_sha256"]:
        raise ValueError("Wrong random-500 cohort")
    random500=sorted(cohorts["input_ids"])
    if len(random500)!=500 or len(set(random500))!=500 or not set(random500)<=set(train):
        raise ValueError("Invalid random-500 inputs")
    tasks=[]
    prep=ready.parent
    for key,row in inventory.items():
        tasks.append((prep,row["groups"],row["roles"],cache))
    groups_id=groups(tasks)
    if {groups_id[id] for id in train} & {groups_id[id] for id in val}:
        raise ValueError("Train/Val Oxford groups overlap")
    pools=Pools(cache,labels,inventory)
    # No access to Val enters these fitted statistics.
    path=group/"transforms.json"
    if path.is_file():
        scaler=read(path)
    else:
        scaler=fit_scaler(pools,train)
        save_json(path,scaler)
    model=Correction().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["learning_rate"],weight_decay=CFG["weight_decay"])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["epochs"],eta_min=CFG["min_learning_rate"])
    rng=np.random.default_rng(CFG["seed"])
    n=Counter(groups_id[key] for key in train)
    weights=np.array([1/np.sqrt(n[groups_id[key]]) for key in train])
    weights/=weights.mean()
    prior=group/"resume.pt"
    recorded=[]
    resume_epoch=0
    if prior.is_file():
        state=torch.load(prior,map_location="cpu",weights_only=True)
        if state["features"]!=str(cache) or state["batch"]!=batch or state["config"]!=CFG:
            raise ValueError("Resume identity changed")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device!="cpu":
            torch.cuda.set_rng_state(state["cuda_rng"])
        rng.bit_generator.state=state["numpy_rng"]
        resume_epoch=state["epoch"]
        recorded=state["recorded"]

    def predict(keys):
        base,pred,ys=[],[],[]
        model.eval()
        with torch.inference_mode():
            for begin in range(0,len(keys),batch):
                entries=[pools.load(k) for k in keys[begin:begin+batch]]
                base.extend(x[0].max(1).reshape(5,30).astype(np.float32) for x in entries)
                ys.extend(x[-1] for x in entries)
                pred.extend(model(**pack(entries,scaler,device)).cpu().numpy())
        return np.stack(base),np.stack(pred),np.stack(ys)

    def reporting(folder,keys,prefix,epoch):
        # Reuse #21 scoring and bootstrap, with a separate keyed target/threshold cache.
        folder.mkdir(exist_ok=True,parents=True)
        base,pred,ys=predict(keys)
        if prefix=="val":
            evaluate(base,pred,ys,groups_id,folder,keys)
        else:
            np.savez_compressed(folder/"train500_scores.npz",inputs=np.array(keys),baseline=base,
                                corrected=pred,target=ys,epoch=epoch)
        detailed_report(labels,keys,base,pred,ys,groups_id,folder,prefix)
        save_json(folder/f"{prefix}_diagnostics.json",summarize(labels,keys,base,pred,ys))
        return base,pred,read(folder/f"{prefix}_metrics.json")

    if resume_epoch==0:
        _,_,result=reporting(group/"epoch_00",val,"val",0)
        if abs(result["pooled_dockq"]["anchor"]-0.5226110815951726)>1e-9 or abs(result["within_dockq"]["anchor"]-0.4758827679391316)>1e-9:
            raise ValueError("Frozen anchor has shifted")
        for scope in ("pooled","within"):
            if abs(result[scope+"_dockq"]["delta"])>1e-12:
                raise ValueError("Zero residual changed initial selections")
    for epoch in range(resume_epoch+1,CFG["epochs"]+1):
        start=time.monotonic()
        scores=np.empty((len(train),5,30),np.float32)
        labels_online=np.empty_like(scores)
        total=0.0
        order=rng.permutation(len(train))
        model.train()
        for begin in range(0,len(train),batch):
            idx=order[begin:begin+batch]
            rows=[pools.load(train[i]) for i in idx]
            target=np.stack([r[-1] for r in rows]).astype(np.float32)
            if not np.isfinite(target).all():
                raise ValueError("Training label is unavailable")
            opt.zero_grad(set_to_none=True)
            pred=model(**pack(rows,scaler,device))
            objective=(loss(pred,torch.from_numpy(target).to(device))*
                       torch.as_tensor(weights[idx],dtype=torch.float32,device=device)).mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total+=float(objective.detach())*len(idx)
            scores[idx]=pred.detach().cpu().numpy()
            labels_online[idx]=target
        scheduler.step()
        elapsed=time.monotonic()-start
        online=np.nanmean(metrics(scores,labels_online),axis=0)
        online_pooled=np.nanmean(metrics(scores.reshape(len(train),1,150),labels_online.reshape(len(train),1,150)),axis=0)[2]
        directory=group/f"epoch_{epoch:02d}"
        start=time.monotonic()
        _,_,result=reporting(directory,val,"val",epoch)
        recorded.append(dict(epoch=epoch,fit_seconds=elapsed,val_seconds=time.monotonic()-start,
                      train_loss=total/len(train),online_pooled_top1=float(online[0]),
                      online_within_top1=float(online[1]),online_within_spearman=float(online[2]),
                      online_pooled_spearman=float(online_pooled),
                      val_pooled_top1=result["pooled_dockq"]["reranked"],
                      val_within_top1=result["within_dockq"]["reranked"]))
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                   torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device!="cpu" else None,
                   numpy_rng=rng.bit_generator.state,epoch=epoch,features=str(cache),config=CFG,
                   batch=batch,recorded=recorded)
        save_checkpoint(directory/"checkpoint.pt",state)
        save_checkpoint(prior,state)
        winner=max(recorded,key=lambda r:(r["val_pooled_top1"],-r["epoch"]))["epoch"]
        save_json(group/"decision.json",dict(best_epoch=winner,completed_epochs=epoch,device=device,
                                            batch=batch,final_epoch=CFG["epochs"]))
        with (group/"history.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(recorded[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(recorded)
        print("Finished epoch",json.dumps(recorded[-1]),flush=True)
    selected=max(recorded,key=lambda r:(r["val_pooled_top1"],-r["epoch"]))["epoch"]
    state=torch.load(group/f"epoch_{selected:02d}"/"checkpoint.pt",map_location="cpu",weights_only=True)
    model.load_state_dict(state["model"])
    save_checkpoint(group/"best.pt",state)
    _,_,result=reporting(group/"best_train500",random500,"train500",selected)
    summary=dict(best_epoch=selected,completed_epochs=CFG["epochs"],train500_epoch=selected,
                 batch=batch,device=device,train500_pooled=result["pooled_dockq"])
    save_json(group/"decision.json",summary)
    print(json.dumps(summary),flush=True)


def prepare_only(out, ready, work):
    active=read(work/"active.json")
    inventory=read(Path(active["inventory"]))["inputs"]
    cache=Path(active["features"])
    labels=Path(active["labels"])
    out.mkdir(parents=True,exist_ok=True)
    if (out/"transforms.json").exists():
        return
    train=[key for key,row in inventory.items() if row["split"]=="train"]
    state=fit_scaler(Pools(cache,labels,inventory),train)
    save_json(out/"transforms.json",state)


def probe(out, work, device, batch):
    active=read(work/"active.json")
    inventory=read(Path(active["inventory"]))["inputs"]
    cache, labels=Path(active["features"]),Path(active["labels"])
    pools=Pools(cache,labels,inventory)
    def cached_bytes(key):
        return sum(path.stat().st_size for path in (cache/"train"/key).glob("*.npz"))
    train=[key for key,row in inventory.items() if row["split"]=="train"]
    keys=sorted(train,key=cached_bytes,reverse=True)[:batch]
    samples=[pools.load(key) for key in keys]
    scale=read(out/"transforms.json")
    model=Correction().to(device)
    pred=model(**pack(samples,scale,device))
    base=np.stack([row[0].max(1).reshape(5,30).astype(np.float32) for row in samples])
    if not np.array_equal(pred.detach().cpu().numpy(),base):
        raise ValueError("Initial physical predictions differ from the frozen anchor")
    target=torch.as_tensor(np.stack([row[-1] for row in samples]),device=device,dtype=torch.float32)
    loss(pred,target).mean().backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    torch.optim.AdamW(model.parameters(),lr=CFG["learning_rate"]).step()
    print(json.dumps(dict(batch=batch,keys=keys,peak_gpu_bytes=(
          torch.cuda.max_memory_allocated() if device!="cpu" else None))),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ("ready","work","out"):
        ap.add_argument("--"+k,required=True,type=Path)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--batch",type=int,default=CFG["batch_size"])
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--probe",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(CFG["seed"])
    args.out.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        prepare_only(args.out,args.ready,args.work)
    elif args.probe:
        probe(args.out,args.work,args.device,args.batch)
    else:
        selection(args.out,args.device,args.ready,args.work,args.batch)
