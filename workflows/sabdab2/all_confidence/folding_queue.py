"""Safely borrow all allocated folding cards, then release them after two epochs."""
import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import time

CARDS = {"3", "4", "7"}
HERE=Path(__file__).resolve().parent


def load_helper(path):
    spec=importlib.util.spec_from_file_location("folding_handoff",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def atomic(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(path)


def log(work,action,**details):
    with (work/"handoff.jsonl").open("a") as out:
        out.write(json.dumps(dict(action=action,time=time.time(),**details))+"\n")
    print(action,details,flush=True)


def release(work,helper):
    path=work/"folding-lease.json"
    if not path.exists():
        return
    info=json.loads(path.read_text())
    pending=[]
    for card in info:
        if not helper.verify_worker(card):
            log(work,"fold_worker_exited",card=card["card"],pid=card["pid"])
            continue
        for _ in range(120):
            if helper.holder_only(card) and not helper.native_running(card):
                break
            time.sleep(1)
        else:
            log(work,"folding_recovery_pending",card=card["card"])
            pending.append(card)
            continue
        os.kill(card["pid"],signal.SIGCONT)
        for _ in range(20):
            live=helper.process(card["pid"])
            if not live or live[1] not in {"T","t"}:
                break
            time.sleep(.2)
        if live and live[2]==card["ticks"] and live[1] in {"T","t"}:
            pending.append(card)
            log(work,"folding_recovery_pending",card=card["card"])
        else:
            log(work,"folding_resumed",card=card["card"],pid=card["pid"],uuid=card["gpu"])
    if pending:
        atomic(path,pending)
        raise RuntimeError("Some folding cards have not reached their verified recovery boundary")
    path.unlink(missing_ok=True)
    log(work,"folding_restored")


def claim(ready,work,helper):
    state=work/"folding-lease.json"
    if state.exists():
        raise RuntimeError("A folding lease already exists")
    pool={info["card"]:info for info in helper.workers(ready)}
    if set(pool)!=CARDS:
        raise RuntimeError(f"Expected the three running, holder-verified folding cards: {pool.keys()}")
    initial={card:helper.last_unit(info) for card,info in pool.items()}
    held=[]
    deadline=time.monotonic()+600
    while time.monotonic()<deadline and pool:
        for card,info in list(pool.items()):
            if not helper.verify_worker(info):
                raise RuntimeError(f"Fold worker {card} changed while awaiting a boundary")
            unit=helper.last_unit(info)
            if unit==initial[card] or not unit or helper.native_running(info) or not helper.holder_only(info):
                continue
            info["last_completed_unit"]=unit
            held.append(info)
            atomic(state,held)
            os.kill(info["pid"],signal.SIGSTOP)
            del pool[card]
            log(work,"folding_paused",card=card,pid=info["pid"],uuid=info["gpu"],last_unit=unit)
        if pool:
            time.sleep(.15)
    if pool:
        raise RuntimeError(f"Timed out waiting for verified fold boundaries on {list(pool)}")
    for _ in range(120):
        if all(helper.holder_only(i) and not helper.native_running(i) for i in held):
            time.sleep(2)
            if all(helper.holder_only(i) and not helper.native_running(i) for i in held):
                return sorted(held,key=lambda row:int(row["card"]))
        time.sleep(1)
    raise RuntimeError("One of the paused workers still has a GPU kernel or foreign GPU occupant")


def check_capacity(helper):
    start=time.monotonic()
    owner,host,previous=helper.capacity()
    time.sleep(2)
    owner,host,current=helper.capacity()
    use=(current-previous)/1e6/(time.monotonic()-start)
    if owner>=168_000_000_000 or host<=150_000_000_000 or use>=46:
        raise RuntimeError(f"Insufficient headroom before training: RAM {owner/1e9:.1f} GB, "
                           f"free host {host/1e9:.1f} GB, cores {use:.1f}")


def invoke(args,helper):
    work=args.work
    out=work/"checkpoints"
    smoke=json.loads((out/"cpu-preflight.json").read_text())
    if set(smoke["raw_losses"])!={"pae","pde","plddt","resolved"}:
        raise RuntimeError("CPU preflight did not evaluate all four losses")
    check_capacity(helper)
    base=[str(args.python),"-u",str(HERE/"train_all.py"),"--runtime",str(args.runtime),
          "--manifest",str(args.ready/"first-run/manifest.json"),
          "--train-cohort",str(args.ready/"native-train/train-eval-random500.json"),
          "--shipped",str(args.shipped),"--output",str(out)]
    try:
        cards=claim(args.ready,work,helper)
        devices=",".join(x["gpu"] for x in cards)
        env={**os.environ,"CUDA_VISIBLE_DEVICES":devices,"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
             "OPENBLAS_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1"}
        # Use the actual maximum crop on one of the assigned cards before
        # committing the three-card training job.
        with (work/"gpu-preflight.log").open("w") as log_file:
            sp.run([*base,"--smoke","cuda"],env={**env,"CUDA_VISIBLE_DEVICES":cards[0]["gpu"]},
                   stdout=log_file,stderr=sp.STDOUT,check=True)
        atomic(work/"launched.json",dict(physical_cards=[x["card"] for x in cards],
                                          devices=devices,epochs=2,time=time.time()))
        log(work,"training_launched",cards=[x["card"] for x in cards])
        with (work/"train.log").open("a") as log_file:
            command=[base[0],"-m","torch.distributed.run","--standalone","--nproc_per_node=3",*base[2:]]
            sp.run(command,env=env,stdout=log_file,stderr=sp.STDOUT,check=True)
        if not (out/"complete.json").exists() or json.loads((out/"complete.json").read_text())["epochs"]!=2:
            raise RuntimeError("Trainer exited without the two-epoch completion receipt")
        log(work,"training_complete")
    finally:
        release(work,helper)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ("ready","work","helper"):
        ap.add_argument("--"+field,type=Path,required=True)
    ap.add_argument("--runtime",type=Path)
    ap.add_argument("--shipped",type=Path)
    ap.add_argument("--python",type=Path)
    ap.add_argument("--recover",action="store_true")
    args=ap.parse_args()
    helper=load_helper(args.helper)
    if args.recover:
        release(args.work,helper)
    else:
        with (args.work/"queue.lock").open("a") as lock:
            flock(lock,LOCK_EX|LOCK_NB)
            invoke(args,helper)


if __name__=="__main__":
    main()
