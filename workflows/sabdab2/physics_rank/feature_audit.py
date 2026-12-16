"""Summarize pair coverage and feature quantiles on completed pilot shards."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def analyze(work, partial=False):
    audits=work/"audits/preflight"
    active=json.loads((work/"active.json").read_text())
    inputs=json.loads(Path(active["inventory"]).read_text())["inputs"]
    keys=json.loads((audits/"pilot-inputs.json").read_text())["pilot"]
    columns=json.loads((HERE/"schema.json").read_text())["pair_values"]
    fields=("sc","half_area","fa_rep","fa_elec","qualifying_cross_hbonds")
    quantities=defaultdict(list)
    storage=defaultdict(lambda:np.zeros(5,dtype=np.int64))
    total=0
    for key in keys:
        item=inputs[key]
        folder=Path(active["features"])/"train"/key
        tokens=item["tokens"]
        bucket=f"{len(item['roles'])} chains, {tokens//300*300}–{tokens//300*300+299} tokens"
        for row in item["groups"]:
            seed=row["seed"]
            shard=folder/f"{seed}.npz"
            if not (shard.is_file() and shard.with_suffix(".json").is_file()):
                if partial:
                    continue
                raise ValueError(f"Missing expected pilot shard {shard}")
            with np.load(shard,allow_pickle=False) as f:
                status=f["pair_status"].reshape(-1)
                shape=f["sc_status"].reshape(-1)
                pairs=f["pair_values"][status==0]
                fallback=int(np.sum(f["pose_status"]))
                record=[30,fallback,int(np.sum(status==0)),int(np.sum(status==1)),
                        int(np.sum((status==0)&(shape==3)))]
                storage[bucket]+=record
                for i,(a,g) in enumerate(f["pair_chain_indices"]):
                    antibody=item["roles"][str(f["chain_ids"][a])]
                    pos=np.arange(i,len(status),len(f["pair_chain_indices"]))
                    tag=f"{antibody} × antigen"
                    storage[tag][2:]+=np.array([
                        np.sum(status[pos]==0),np.sum(status[pos]==1),
                        np.sum((status[pos]==0)&(shape[pos]==3))])
                for field in fields:
                    x=pairs[:,columns.index(field)]
                    quantities[field].extend(x[np.isfinite(x)].tolist())
            total+=1
    result=dict(bundles=total,coverage_fields=["poses","fallback_poses","usable_pairs","empty_pairs",
                "sc_surface_failures_on_usable_pairs"],coverage={k:v.tolist() for k,v in sorted(storage.items())},
                quantile_order=[.05,.50,.95],features={
                    name:dict(n=len(x),quantiles=np.quantile(x,[.05,.50,.95]).tolist())
                    for name,x in quantities.items() if x})
    destination=audits/("pilot-feature-audit-partial.json" if partial else "pilot-feature-audit.json")
    destination.write_text(json.dumps(result,indent=2)+"\n")
    print(result["bundles"],"bundles audited at",destination,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    analyze(args.work,args.partial)
