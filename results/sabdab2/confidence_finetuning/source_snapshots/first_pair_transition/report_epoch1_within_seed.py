"""Check ranking change for the first-pair-transition arm at the end of epoch 1."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

ARM = Path(__file__).resolve().parent
NATIVE = ARM.parent
READY = NATIVE.parent
RUN = NATIVE / "heldout-seed-epoch1"
sys.path.insert(0,str(RUN/"random500-seed-comparison"))

from compare import GROUPS, load_design, read_split, per_input

METRIC = "within_seed_spearman"


def paired(baseline, model):
    scores = pd.concat([baseline.rename("baseline"),model.rename("model")],axis=1).dropna()
    diff = (scores["model"]-scores["baseline"]).to_numpy()
    if len(diff) == 0:
        raise ValueError("No inputs have defined Spearman under both selectors")
    rng = np.random.default_rng(20261214)
    draws = np.concatenate([diff[rng.integers(len(diff),size=(250,len(diff)))].mean(axis=1)
                            for _ in range(40)])
    return {"paired_inputs": len(diff), "baseline": float(scores["baseline"].mean()),
            "model": float(scores["model"].mean()), "delta": float(diff.mean()),
            "delta_ci95": np.quantile(draws,[.025,.975]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only",action="store_true")
    args=parser.parse_args()
    _, four, held=load_design(RUN,NATIVE,READY)
    cohort={row["input_id"] for row in four}
    entries=[*four,*held]
    manifest=json.loads((READY/"first-run/manifest.json").read_text())
    older_inputs=set(manifest["train_eval_subset"]["input_ids"])
    overlap=cohort & older_inputs
    older=[row for row in manifest["groups"] if row["split"]=="train" and row["input_id"] in older_inputs]
    _, five=read_split(NATIVE/"crop768-pose-readout/checkpoints/train_epoch01.csv",older)
    five=five.loc[five.input_id.isin(overlap)]
    assert five.input_id.nunique()==len(overlap)==123
    five_rho=per_input(five,"iptm")[METRIC]
    five_base=per_input(five,"cached_shipped_iptm")[METRIC]
    if args.baseline_only:
        ctx=RUN/"random500-seed-comparison"
        _, seen=read_split(ctx/"training_seeds_epoch01.csv",four)
        _, heldout=read_split(RUN/"checkpoints/heldout_seed_epoch01.csv",held,allow_other_inputs=True)
        pool=pd.concat([seen,heldout],ignore_index=True)
        print("Shipped baseline on random 500, all five seeds:",per_input(pool,"cached_shipped_iptm")[METRIC].mean())
        print("Five-tensor vs shipped on the shared 123 inputs:",json.dumps(paired(five_base,five_rho)))
        return

    _, transition=read_split(ARM/"checkpoints/train_random500_epoch01.csv",entries)
    transition_rho=per_input(transition,"iptm")[METRIC]
    shipped_rho=per_input(transition,"cached_shipped_iptm")[METRIC]
    assert len(shipped_rho)==500 and shipped_rho.index.equals(transition_rho.index)
    keys=[*GROUPS,"sample_id"]
    shared=transition.loc[transition.input_id.isin(overlap)]
    checked=shared.merge(five,on=keys,validate="one_to_one")
    if (len(checked)!=len(shared) or len(checked)!=len(five) or
            not all(np.allclose(checked[f"{key}_x"],checked[f"{key}_y"],rtol=0,atol=1e-10)
                    for key in ("dockq","cached_shipped_iptm"))):
        raise ValueError("The five-tensor and transition arms have different shared pose or baseline scores")
    output={
        "transition_vs_shipped_random500": paired(shipped_rho,transition_rho),
        "transition_vs_shipped_shared123": paired(shipped_rho.loc[sorted(overlap)],transition_rho.loc[sorted(overlap)]),
        "five_tensor_vs_shipped_shared123": paired(five_base,five_rho),
        "transition_vs_five_tensor_shared123": paired(five_rho,transition_rho.loc[sorted(overlap)]),
    }
    target=ARM/"epoch01_train_within_seed_comparison.json"
    with NamedTemporaryFile("w",dir=ARM,prefix=".ranking-comparison-",delete=False) as stream:
        temporary=Path(stream.name)
        try:
            json.dump(output,stream,indent=2,allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
