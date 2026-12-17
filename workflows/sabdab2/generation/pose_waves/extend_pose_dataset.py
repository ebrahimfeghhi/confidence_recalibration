"""Catch Val up to 15 seeds, then publish 20/25/30-seed Train+Val waves."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import subprocess as sp
import sys
import tarfile
from tempfile import NamedTemporaryFile
import time
import zlib

import pose_dataset as original

RUN, PREP = original.RUN, original.PREP
COUNTS = {"train":2135,"val":364}
LAST_SEED = 500029
FIRST_SEED = 500005
EXPECTED_NEW = sum(COUNTS.values()) * 25
INVENTORY = RUN/"inventory_train_val.json"
BASE = RUN/"existing_scores_train_val.csv"
MASTER = RUN/"sabdab2_train_val_master.csv"
FIELDS = ["split",*original.FIELDS]
STAGES = (("val",1),("val",2),("both",3),("both",4),("both",5))
OLD_UNIT = "sabdab2-pose15-waves.service"
COMPRESSION = 12
# Six size-stratified archives measured a 0.793 aggregate ratio relative to
# level 1; reserve using the more conservative ratio of 0.85.
OLD_ARCHIVE_RATIO = 0.85
UNIT = "sabdab2-pose30-waves.service"


def load(path):
    return json.loads(path.read_text())


def atomic_json(path, payload):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload,indent=2,sort_keys=True,default=sorted)+"\n")
    temp.replace(path)


def log(message):
    original.log(message)


def prepare():
    manifest_path=PREP/"training_ready/first-run/manifest.json"
    old=load(original.INVENTORY)
    manifest=load(manifest_path)
    digest=original.prior.sha256(manifest_path)
    if old["manifest_sha256"]!=digest:
        raise ValueError("Train inventory and frozen manifest differ")
    scopes=defaultdict(dict)
    splits={}
    for group in manifest["groups"]:
        split=group["split"]
        key=group["input_id"]
        if split not in COUNTS or splits.setdefault(key,split)!=split:
            raise ValueError("Input split is unknown or inconsistent")
        scopes[split][original.prior.job_key(group)]=group
    for split,count in COUNTS.items():
        grouped=Counter(row["input_id"] for row in scopes[split].values())
        if len(grouped)!=count or set(grouped.values())!={5}:
            raise ValueError(f"Unexpected original {split} candidate grid")
    if set(old["inputs"])!={key for key,split in splits.items() if split=="train"}:
        raise ValueError("Old Train inventory contains unexpected inputs")

    plans,refs,chains=original.score_checks.inventory()
    val_groups=scopes["val"]
    all_refs=set().union(*(set(plans[key]["instances"]) for key in val_groups))
    native={name:original.read_native_contacts(original.score_checks.NATIVE/f"{name}.json",refs[name])
            for name in all_refs}
    if any(value is None for value in native.values()):
        raise ValueError("A Val reference lacks a verified native contact inventory")
    data=dict(old)
    data["inputs"]={**old["inputs"]}
    data["chains"]={**old["chains"]}
    data["native"]={**old["native"]}
    data["split_by_input"]=splits
    base_counts=Counter()
    with NamedTemporaryFile("w",newline="",dir=RUN,prefix=".train-val-base-",delete=False) as out:
        candidate=Path(out.name)
        try:
            writer=csv.DictWriter(out,fieldnames=FIELDS,lineterminator="\n")
            writer.writeheader()
            seen=Counter()
            with original.BASE.open(newline="") as source:
                for row in csv.DictReader(source):
                    key=f"{row['input_id']}-s{row['seed']}"
                    if key not in scopes["train"] or row["instance"] not in scopes["train"][key]["instances"]:
                        raise ValueError("Existing Train score row is outside the frozen grid")
                    writer.writerow(dict(split="train",**row))
                    seen[key]+=1
                    base_counts["train"]+=1
            expected_counts={key:30*sum(len(old["chains"][name]) for name in row["instances"])
                             for key,row in scopes["train"].items()}
            if seen!=expected_counts or base_counts["train"]!=old["existing_rows"]:
                raise ValueError("Existing Train base row coverage changed")

            for key,group in sorted(val_groups.items()):
                plan=plans[key]
                wanted=set(group["instances"])
                if not wanted<=set(plan["instances"]):
                    raise ValueError(f"Frozen references differ for {key}")
                directory=original.prior.OUTPUT/key
                archive=directory/"poses.tar.zst"
                if not archive.is_file():
                    raise FileNotFoundError(archive)
                source=directory/"interface_scores.csv"
                if original.prior.sha256(source)!=group["score_sha256"]:
                    raise ValueError(f"Frozen Val score checksum differs for {key}")
                rows=original.score_checks.validated_rows(source,plan,chains,native)
                rows=original.add_paths([r for r in rows if r["instance"] in wanted],archive)
                writer.writerows(dict(split="val",**row) for row in rows)
                base_counts["val"]+=len(rows)
                if group["seed"]==500000:
                    data["inputs"][group["input_id"]]=dict(plan,instances=sorted(wanted),
                        allowed_chains={name:plan["allowed_chains"][name] for name in wanted})
                for name in wanted:
                    data["chains"][name]=chains[name]
                    data["native"][name]=native[name]
            out.flush()
            os.fsync(out.fileno())
            candidate.replace(BASE)
        finally:
            candidate.unlink(missing_ok=True)
    if len(data["inputs"])!=sum(COUNTS.values()):
        raise ValueError("Combined input count changed")
    for row in val_groups.values():
        if set(row["instances"])!=set(data["inputs"][row["input_id"]]["instances"]):
            raise ValueError("Frozen Val references vary across seeds")
    data.update(existing_rows=sum(base_counts.values()),base_rows_by_split=dict(base_counts),
                expected_rows=6*sum(base_counts.values()),target_seeds=30,
                expected_new_bundles=EXPECTED_NEW,base_csv=str(BASE))
    atomic_json(INVENTORY,data)
    log(f"Verified Train+Val original five seeds. Base score rows {dict(base_counts)}; "
        f"final target {data['expected_rows']:,} rows, {sum(COUNTS.values())*30*30:,} distinct poses.")


def wave_seeds(wave):
    if wave not in range(1,6):
        raise ValueError("Expected wave 1..5")
    first=500000+5*wave
    return range(first,first+5)


def keys(data,scope,wave):
    return {f"{key}-s{seed}" for key,split in data["split_by_input"].items()
            if scope=="both" or split==scope for seed in wave_seeds(wave)}


def old_train_grid(data):
    return keys(data,"train",1)|keys(data,"train",2)


def scoped_inventory(scope):
    data=load(INVENTORY)
    if scope!="both":
        data["inputs"]={k:v for k,v in data["inputs"].items() if data["split_by_input"][k]==scope}
    return data


def release_file_cache(path):
    try:
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def archive_poses(directory,output,members=None):
    # Pose-only tar, same member naming as the original campaign.
    with NamedTemporaryFile("wb",dir=original.ARCHIVES,delete=False) as target:
        candidate=Path(target.name)
        try:
            with sp.Popen(["zstd","-q",f"-{COMPRESSION}","-c"],stdin=sp.PIPE,stdout=target) as compressor:
                with tarfile.open(fileobj=compressor.stdin,mode="w|") as tar:
                    for sample in range(original.POSES):
                        name=f"pose_sample{sample}.cif"
                        member=name if members is None else members[sample]
                        tar.add(directory/name,arcname=member,recursive=False)
                compressor.stdin.close()
                if compressor.wait():
                    raise RuntimeError("Pose archive compression failed")
            target.flush()
            os.fsync(target.fileno())
            candidate.replace(output)
        finally:
            candidate.unlink(missing_ok=True)
    release_file_cache(output)


def account_memory():
    path=Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/memory.current")
    return int(path.read_text())


def configure_workers(scope):
    original.wave_seeds=wave_seeds
    original.read_inventory=lambda:scoped_inventory(scope)
    original.archive_poses=archive_poses
    base_available=original.available_memory
    # Stop dispatching new folds when the shared account, including cached
    # disk pages, approaches its 200 GB RAM ceiling.
    original.available_memory=lambda:0 if account_memory()>=185_000_000_000 else base_available()


def publish():
    original.check_space()
    data=load(INVENTORY)
    splits=data["split_by_input"]
    counts=Counter(data["base_rows_by_split"])
    bundle_counts=Counter()
    observed=set()
    with NamedTemporaryFile("w",newline="",dir=RUN,prefix=".train-val-master-",delete=False) as out:
        pending=Path(out.name)
        try:
            with BASE.open(newline="") as source:
                shutil.copyfileobj(source,out)
            release_file_cache(BASE)
            writer=csv.DictWriter(out,fieldnames=FIELDS,lineterminator="\n")
            with original.database() as db:
                for key,payload in db.execute("SELECT key,rows FROM bundles ORDER BY key"):
                    input_id,seed=key.rsplit("-s",1)
                    if input_id not in splits or not FIRST_SEED<=int(seed)<=LAST_SEED:
                        raise ValueError(f"Unexpected committed key {key}")
                    if not (original.ARCHIVES/f"{key}.tar.zst").is_file():
                        raise FileNotFoundError(f"Committed archive missing for {key}")
                    split=splits[input_id]
                    rows=json.loads(zlib.decompress(payload))
                    if any(r["input_id"]!=input_id or int(r["seed"])!=int(seed) for r in rows):
                        raise ValueError(f"Committed row identity differs for {key}")
                    writer.writerows(dict(split=split,**row) for row in rows)
                    counts[split]+=len(rows)
                    bundle_counts[split]+=1
                    observed.add(key)
            if sum(bundle_counts.values())==EXPECTED_NEW and sum(counts.values())!=data["expected_rows"]:
                raise ValueError("Complete combined score count differs from frozen target")
            out.flush()
            os.fsync(out.fileno())
            pending.replace(MASTER)
        finally:
            pending.unlink(missing_ok=True)
    release_file_cache(MASTER)
    log(f"Master CSV {sum(counts.values()):,}/{data['expected_rows']:,} score rows; "
        f"new bundles Train {bundle_counts['train']:,}/{COUNTS['train']*25:,}, "
        f"Val {bundle_counts['val']:,}/{COUNTS['val']*25:,}; quota {original.prior.free_quota()/1e9:.1f} GB.")
    return observed,counts,bundle_counts


def marker_path(scope,wave):
    return RUN/f"{scope}-wave{wave}-complete.json"


def stage_budget(data,planned,db):
    bytes_by_input=defaultdict(list)
    ratios=defaultdict(list)
    for key,size in db.execute("SELECT key,bytes FROM bundles"):
        input_id,seed=key.rsplit("-s",1)
        if data["split_by_input"][input_id]=="train" and int(seed)<500015:
            size*=OLD_ARCHIVE_RATIO
        bytes_by_input[input_id].append(size)
        tokens=int(data["inputs"][input_id]["tokens"])
        ratios[tokens//100].append(size/tokens)
    known=original.committed_keys(db)
    remaining=planned-known
    estimate=0.
    for key in remaining:
        input_id,_=key.rsplit("-s",1)
        tokens=int(data["inputs"][input_id]["tokens"])
        if bytes_by_input[input_id]:
            values=bytes_by_input[input_id]
            estimate+=sum(values)/len(values)
        else:
            bucket=min(ratios,key=lambda b:abs(b-tokens//100))
            values=ratios[bucket]
            estimate+=tokens*sum(values)/len(values)
    headroom=original.prior.free_quota()
    log(f"{len(remaining):,} missing bundles; archive estimate {estimate/1e9:.1f} GB "
        f"from verified sizes, with {headroom/1e9:.1f} GB quota remaining.")
    # The actual fold and scorer also check the 100 GB reserve before every
    # seed. Leave space for CSV replacement and live spool files.
    if headroom<original.prior.DISK_RESERVE+estimate+4*original.prior.GIB:
        raise RuntimeError("Projected next wave would exhaust the existing quota reserve")


def verify_holder(card,holder):
    original.check_gpu(card,holder)
    result=sp.check_output(["nvidia-smi","-i",str(card),"--query-compute-apps=pid","--format=csv,noheader"],
                           text=True,timeout=15)
    if {int(p.strip()) for p in result.splitlines() if p.strip()}!={holder}:
        raise RuntimeError(f"Card {card} must have exactly the verified holder before handoff")


def active(unit):
    state=sp.check_output(["systemctl","--user","show",unit,"-p","ActiveState","--value"],
                          text=True,timeout=15).strip()
    return state in {"active","activating","reloading","deactivating"}


def await_train15(data):
    marker=RUN/"wave2-complete.json"
    while active(OLD_UNIT):
        time.sleep(15)
    if not marker.is_file():
        raise RuntimeError("Original Train Wave 2 did not produce its complete marker")
    complete=load(marker)
    if complete["wave"]!=2 or complete["seeds_per_input"]!=15 or complete["inputs"]!=COUNTS["train"]:
        raise ValueError("Original Wave 2 marker has the wrong Train cohort")
    with original.database() as db:
        if not old_train_grid(data)<=original.committed_keys(db):
            raise ValueError("Old 15-seed Train campaign is missing committed bundles")


def promote_master():
    # Keep one live master; keep the historical Train15 completion receipt.
    if original.MASTER.exists():
        if MASTER.exists():
            raise RuntimeError("Both old and new master paths exist; review before changing either")
        original.MASTER.replace(MASTER)
    legacy=RUN/"complete.json"
    if legacy.is_file() and load(legacy).get("wave")==2:
        prior=RUN/"train15-complete.json"
        if prior.exists() and load(prior)!=load(legacy):
            raise ValueError("Historical Train15 receipt differs")
        legacy.replace(prior)
    # All historical markers now reference the sole live master path.
    for path in (RUN/"wave1-complete.json",RUN/"wave2-complete.json",RUN/"train15-complete.json"):
        if path.is_file():
            marker=load(path)
            marker["csv"]=str(MASTER)
            atomic_json(path,marker)


def launch(cards,holders):
    data=load(INVENTORY)
    await_train15(data)
    for card,holder in zip(cards,holders,strict=True):
        verify_holder(card,holder)
    promote_master()
    log("Original Train Wave 2 verified. Beginning Val catch-up, followed by joint Train+Val waves.")
    db=original.database()
    published,score_counts,_=publish()
    previous=old_train_grid(data)
    workers={}
    logs=[]
    cpus=sorted(os.sched_getaffinity(0))
    if len(cpus)<44:
        raise ValueError("Expected the prior 44-CPU folding allocation")
    this=[sys.executable,"-u",str(Path(__file__).resolve())]
    env={**os.environ,"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
         "POLARS_MAX_THREADS":"1"}
    next_publish=0
    reclaim=None
    reclaim_helper=RUN/"reclaim_archives.py"
    previous_cpu=None
    next_resource_check=0
    quota=4400
    safe_samples=0

    def start(name,cores,command):
        file=(RUN/f"{name}.log").open("ab")
        logs.append(file)
        workers[name]=sp.Popen(["taskset","-c",",".join(map(str,cores)),*command],
                               stdout=file,stderr=sp.STDOUT,env=env)

    def maintain_memory():
        nonlocal reclaim,previous_cpu,next_resource_check,quota,safe_samples
        used=account_memory()
        if used>=180_000_000_000 and (reclaim is None or reclaim.poll() is not None):
            if reclaim_helper.is_file():
                file=(RUN/"wave30-memory-reclaim.log").open("ab")
                logs.append(file)
                reclaim=sp.Popen(["taskset","-c",str(cpus[-1]),sys.executable,
                                  str(reclaim_helper),str(PREP)],stdout=file,stderr=sp.STDOUT)
        now=time.monotonic()
        if now<next_resource_check:
            return
        cpu_path=Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/cpu.stat")
        cpu=int(cpu_path.read_text().splitlines()[0].split()[1])
        cores=(cpu-previous_cpu[1])/1e6/(now-previous_cpu[0]) if previous_cpu else 0.
        previous_cpu=now,cpu
        next_resource_check=now+10
        host=original.available_memory()
        log(f"Resources: account RAM {used/1e9:.1f} GB including file cache, "
            f"CPU {cores:.1f} cores, host available {host/1e9:.1f} GB.")
        if used>=198_000_000_000 or host<100_000_000_000:
            raise RuntimeError("Stopping folding to enforce the account or host memory ceiling")
        safe_samples=safe_samples+1 if cores<48 and used<180_000_000_000 else 0
        target=100 if cores>=60 else 4400 if safe_samples>=3 else quota
        if target!=quota:
            sp.run(["systemctl","--user","set-property","--runtime",UNIT,f"CPUQuota={target}%"],
                   check=True,timeout=15)
            quota=target

    def wait_phase(names,planned):
        nonlocal next_publish
        while True:
            maintain_memory()
            bad=[name for name,proc in workers.items() if proc.poll() not in (None,0)]
            if bad:
                raise RuntimeError(f"Wave worker failure: {bad}")
            if time.monotonic()>=next_publish:
                publish()
                next_publish=time.monotonic()+300
            if all(workers[name].poll() is not None for name in names):
                pending=[x for x in original.SPOOL.iterdir() if x.name in planned and
                         not (original.FAILURES/f"score-{x.name}.json").exists()]
                if not pending:return
            time.sleep(10)

    def fold_stage(scope,wave,planned,phase):
        names=[]
        for i,(card,holder) in enumerate(zip(cards,holders,strict=True)):
            verify_holder(card,holder)
            name=f"{scope}-wave{wave}-{phase}-gpu{card}"
            start(name,cpus[24+2*i:26+2*i],
                  [*this,"fold",str(card),str(holder),"--wave",str(wave),"--scope",scope])
            names.append(name)
        wait_phase(names,planned)

    def stop(_sig,_frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM,stop)
    try:
        for i in range(12):
            start(f"joint-score{i:02d}",cpus[2*i:2*i+2],[*this,"score",str(i)])
        for scope,wave in STAGES:
            planned=keys(data,scope,wave)
            expected=previous|planned
            complete=original.committed_keys(db)
            marker=marker_path(scope,wave)
            if marker.is_file():
                if not expected<=complete:
                    raise ValueError(f"Existing marker does not match committed keys: {marker}")
                previous=expected
                continue
            if not previous<=complete or complete-expected:
                raise ValueError("Unexpected cross-wave bundle in existing database")
            maintain_memory()
            stage_budget(data,planned,db)
            if planned-complete:
                log(f"Starting {scope} wave {wave}, seeds {wave_seeds(wave).start}–{wave_seeds(wave).stop-1}")
                fold_stage(scope,wave,planned,"new")
                missing=planned-original.committed_keys(db)
                if missing:
                    retry_logs=original.FAILURES/"previous-attempts"
                    retry_logs.mkdir(exist_ok=True)
                    for key in missing:
                        for kind in ("fold","score"):
                            failure=original.FAILURES/f"{kind}-{key}.json"
                            if failure.exists():
                                failure.replace(retry_logs/f"{scope}-wave{wave}-{time.time_ns()}-{failure.name}")
                    log(f"Retrying {len(missing):,} missing {scope} wave {wave} bundles.")
                    fold_stage(scope,wave,planned,"fill")
            if original.committed_keys(db)!=expected:
                raise RuntimeError(f"{scope} wave {wave} final key grid is incomplete")
            observed,counts,bundle_counts=publish()
            if observed!=expected:
                raise ValueError("Master snapshot and expected grid differ")
            seed_counts={split:5+bundle_counts[split]//COUNTS[split] for split in COUNTS}
            if any(counts[s]*5!=data["base_rows_by_split"][s]*seed_counts[s] for s in COUNTS):
                raise ValueError("Split score rows differ from the expected wave size")
            marker_data=dict(scope=scope,wave=wave,inputs=COUNTS,seeds_per_input=seed_counts,
                             poses_per_seed=30,rows=dict(counts),csv=str(MASTER))
            atomic_json(marker,marker_data)
            log(f"Completed {scope} wave {wave}; verified seed counts {seed_counts}.")
            if scope=="both" and wave==5:
                atomic_json(RUN/"complete.json",marker_data)
            previous=expected
    finally:
        for proc in workers.values():
            if proc.poll() is None:proc.terminate()
        for proc in workers.values():
            try:proc.wait(timeout=10)
            except sp.TimeoutExpired:
                proc.kill()
                proc.wait()
        for file in logs:file.close()
        if reclaim and reclaim.poll() is None:reclaim.terminate()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    cli=parser.add_subparsers(dest="command",required=True)
    cli.add_parser("prepare")
    cli.add_parser("publish")
    fold=cli.add_parser("fold")
    fold.add_argument("card",type=int)
    fold.add_argument("holder",type=int)
    fold.add_argument("--wave",type=int,choices=range(1,6),required=True)
    fold.add_argument("--scope",choices=("val","both"),required=True)
    score=cli.add_parser("score")
    score.add_argument("worker",type=int)
    run=cli.add_parser("launch")
    run.add_argument("--cards",type=int,nargs=3,required=True)
    run.add_argument("--holders",type=int,nargs=3,required=True)
    args=parser.parse_args()
    if args.command=="prepare":
        prepare()
    elif args.command=="publish":
        publish()
    elif args.command=="fold":
        configure_workers(args.scope)
        original.fold(args.card,args.holder,args.wave,include_held=True)
    elif args.command=="score":
        configure_workers("both")
        original.score(args.worker)
    else:
        # Crucially, wait outside the original campaign lock until Train15
        # finishes, then acquire it before any new folding workers start.
        if active(OLD_UNIT):
            log("Waiting for the original Train Wave 2 completion and exit before Val catch-up.")
        while active(OLD_UNIT):
            time.sleep(15)
        with original.prior.lock(original.LOCKS/"campaign.lock",blocking=False) as acquired:
            if not acquired:
                raise RuntimeError("Another folding campaign still owns the lock")
            launch(args.cards,args.holders)
