"""End a live training service at a complete requested checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import zipfile

UNIT = "sabdab2-full-confidence-lr1e4.service"
FOLD = "sabdab2-pose15-waves.service"


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2)+"\n")
    temp.replace(path)


def completed(work, half_epoch=False):
    directory=work/"checkpoints"
    if half_epoch:
        checkpoint=directory/"epoch01-q2.pt"
        if not checkpoint.is_file():
            return None
        # This name is atomically renamed by the trainer only after flushing
        # and fsyncing the complete model and optimizer checkpoint.
        with zipfile.ZipFile(checkpoint) as archive:
            if not any(name.endswith("/data.pkl") for name in archive.namelist()):
                raise ValueError("The half-epoch checkpoint lacks its serialized state")
            if archive.testzip() is not None:
                raise ValueError("The half-epoch checkpoint failed its ZIP integrity check")
        return dict(epoch=0.5,checkpoint=str(checkpoint),step=534,poses=160200)
    checkpoint=directory/"epoch01.pt"
    training=directory/"training_epoch01.json"
    if not checkpoint.is_file() or not training.is_file():
        return None
    raw=read(training)
    if raw["poses"]!=320250:
        raise ValueError("The first training epoch does not have the complete pose grid")
    reports={}
    for name,inputs in (("val",364),("train_random500",500)):
        path=directory/f"{name}_epoch01.json"
        scores=directory/f"{name}_epoch01.csv"
        if not (path.is_file() and scores.is_file()):
            return None
        try:
            report=read(path)
        except json.JSONDecodeError:
            return None
        # The initial pooled summary can exist before the validated,
        # atomically replaced within-seed summary is written.
        if "within_seed" not in report or "primary_pooled_top1_dockq_delta" not in report:
            return None
        if report["distinct_inputs"]!=inputs or report["pose_rows"]!=150*report["examples"]:
            raise ValueError(f"{name} does not cover its complete frozen evaluation cohort")
        for group in ("shipped","fine_tuned"):
            if group not in report["within_seed"]:
                return None
        reports[name]=str(path)
    return dict(epoch=1,checkpoint=str(checkpoint),training=str(training),reports=reports)


def active(unit):
    return subprocess.run(["systemctl","--user","is-active","--quiet",unit],timeout=8).returncode==0


def main(work,check,half_epoch):
    if check:
        print(completed(work,half_epoch))
        return
    label="half-epoch" if half_epoch else "epoch1"
    try:
        while True:
            result=completed(work,half_epoch)
            if result:
                break
            if not active(UNIT):
                raise RuntimeError(f"Training stopped before the requested {label} boundary")
            time.sleep(1)
        lease=work/"folding-lease.json"
        write(work/f"{label}-boundary-complete.json",dict(result,time=time.time()))
        print(f"Requested {label} boundary confirmed; releasing the training GPUs.",flush=True)
        if active(UNIT):
            subprocess.run(["systemctl","--user","stop",UNIT],check=True,timeout=540)
        if lease.exists():
            raise RuntimeError(f"The stop hook did not clear the folding lease: {lease}")
        if not active(FOLD):
            raise RuntimeError("Folding service is inactive after handback")
        events=[json.loads(line) for line in (work/"handoff.jsonl").read_text().splitlines()]
        restored={str(row["card"]) for row in events if row["action"]=="folding_resumed"
                  and row["time"]>=time.time()-600}
        if restored!={"3","4","7"}:
            raise RuntimeError(f"Expected a verified folding resume on all three cards, saw {restored}")
        write(work/f"{label}-only-complete.json",dict(result,time=time.time(),folding_resumed=sorted(restored)))
        print(f"Training stopped at {label}; verified folding workers resumed on 3, 4 and 7.",flush=True)
    except Exception as error:
        write(work/f"{label}-stop-failed.json",dict(time=time.time(),reason=str(error)))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work",required=True,type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--half-epoch",action="store_true")
    args=parser.parse_args()
    main(args.work,args.check,args.half_epoch)
