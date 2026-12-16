"""Build and audit resumable numeric physics shards on the frozen 5 × 30 pose grid."""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import csv
import fcntl
import hashlib
import importlib.metadata as metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess as sp
import sys
import tarfile
import time
import traceback

import numpy as np

from physics import BOND, CONFIG, PAIR, RESIDUE, SITE, measure

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "pose_rank"))
from preflight import labels as frozen_labels


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def atomic_json(path, payload):
    tmp = path.with_name(path.name+f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, allow_nan=False, sort_keys=True, indent=2)+"\n")
    os.replace(tmp,path)


def atomic_npz(path, arrays):
    tmp = path.with_name(path.name+f".tmp-{os.getpid()}")
    try:
        with tmp.open("wb") as f:
            np.savez_compressed(f,**arrays)
            f.flush()
            os.fsync(f.fileno())
        with np.load(tmp,allow_pickle=False) as f:
            if f.files != list(arrays):
                raise ValueError("Invalid post-write array inventory")
            for key in f.files:
                if f[key].shape != arrays[key].shape or f[key].dtype != arrays[key].dtype:
                    raise ValueError(f"Post-write array differs at {key}")
        return tmp, digest(tmp)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def freeze(ready, work):
    manifest = ready / "first-run/manifest.json"
    if digest(manifest) != CONFIG["manifest_sha256"]:
        raise ValueError("Wrong frozen manifest SHA-256")
    m = json.loads(manifest.read_text())
    release = Path(m["release"]).resolve(strict=True)
    prep = release / "fold_preflight"
    if prep / "training_ready" != ready:
        raise ValueError("Manifest release does not resolve to the configured training directory")
    groups = defaultdict(list)
    for row in m["groups"]:
        if row["split"] not in {"train","val"}:
            raise ValueError("Unsupported split")
        groups[row["input_id"]].append(row)
    membership = {}
    with (prep / "msa_only_jobs/instances.csv").open() as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                membership[row["instance"]] = row["input_id"]
    rolemap = defaultdict(dict)
    with (prep / "msa_only_jobs/chain_roles.csv").open() as f:
        for row in csv.DictReader(f):
            if row["input_id"] in groups:
                d = rolemap[row["input_id"]]
                if d.setdefault(row["model_chain"],row["role"]) != row["role"]:
                    raise ValueError("Ambiguous role")
    version = {k:metadata.version(k) for k in CONFIG["packages"]}
    if version != CONFIG["packages"]:
        raise ValueError(f"Extraction environment differs: {version}")
    fingerprint = hashlib.sha256()
    for name in ("config.json","physics.py","sasa.py","sasa.cpp","cache.py"):
        fingerprint.update((HERE / name).read_bytes())
    for name in ("preflight.py","contacts.py","pose_rank.py"):
        fingerprint.update((HERE.parent / "pose_rank" / name).read_bytes())
    fingerprint.update(json.dumps(version,sort_keys=True).encode())
    tag = fingerprint.hexdigest()
    data = {}
    for key, gs in sorted(groups.items()):
        if not re.fullmatch(r"msa_[a-f0-9]{24}",key):
            raise ValueError("Unexpected input ID")
        gs.sort(key=lambda row:row["seed"])
        split = gs[0]["split"]
        refs = sorted(gs[0]["instances"])
        if [r["seed"] for r in gs] != CONFIG["seeds"] or any(
                sorted(r["instances"]) != refs or r["split"] != split for r in gs):
            raise ValueError(f"Frozen seed or reference grid differs for {key}")
        if any(membership[name] != key for name in refs):
            raise ValueError(f"Wrong instance membership for {key}")
        job, = json.loads((prep / "msa_only_jobs/protenix" / f"{key}-final-updated.json").read_text())
        seqs = {entry["proteinChain"]["id"][0]:entry["proteinChain"]["sequence"] for entry in job["sequences"]}
        if set(seqs) != rolemap[key].keys() or any(x not in {"heavy","light","antigen"} for x in rolemap[key].values()):
            raise ValueError(f"Wrong chain coverage for {key}")
        values = tuple(rolemap[key].values())
        if "antigen" not in values or all(x=="antigen" for x in values):
            raise ValueError("Expected antibody and antigen chains")
        data[key] = dict(job=job["name"],seqs=seqs,roles=rolemap[key],split=split,groups=gs,tokens=sum(map(len,seqs.values())))
    if (len(data),sum(row["split"]=="train" for row in data.values())) != (2499,2135):
        raise ValueError("Unexpected frozen cohort coverage")
    inventory = work / "manifests" / CONFIG["manifest_sha256"]
    inventory.mkdir(parents=True,exist_ok=True)
    atomic_json(inventory/"inventory.json",dict(prep=str(prep),extractor_hash=tag,software=version,inputs=data))
    atomic_json(work/"active.json",dict(inventory=str(inventory/"inventory.json"),
                                      features=str(work/"features"/tag),
                                      labels=str(work/"labels"/CONFIG["manifest_sha256"])))
    return prep, tag, data


def extract_labels(prep, inputs, root):
    root.mkdir(parents=True,exist_ok=True)
    n = defaultdict(int)
    for key, entry in inputs.items():
        bits = []
        for g in entry["groups"]:
            folder = prep/"train_generation/cache"/f"{key}-s{g['seed']}"
            bits.append(frozen_labels(folder,g))
        if any(labels.keys() != bits[0].keys() for labels in bits):
            raise ValueError(f"Label interface grid varies by seed for {key}")
        refs = sorted({k[0] for k in bits[0]})
        y = np.full((5,30),np.nan)
        threshold = np.full((2,5,30),np.nan)
        if refs:
            for i, labels in enumerate(bits):
                def reduced(rows):
                    return np.mean([np.mean([rows[pair] for pair in rows if pair[0]==ref],axis=0)
                                    for ref in refs],axis=0)
                y[i] = reduced(labels)
                for ti, threshold_value in enumerate((.23,.49)):
                    threshold[ti,i] = reduced({pair:value>threshold_value for pair,value in labels.items()})
            n[entry["split"]] += 1
        arrays = dict(target=y,threshold=threshold,split=np.array(entry["split"]),
                      scorable_references=np.array(refs,dtype="U80"))
        path = root/f"{key}.npz"
        if path.is_file():
            with np.load(path,allow_pickle=False) as old:
                if not (np.array_equal(old["target"],y,equal_nan=True)
                        and np.array_equal(old["threshold"],threshold,equal_nan=True)
                        and np.array_equal(old["scorable_references"],arrays["scorable_references"])):
                    raise ValueError(f"Saved labels differ for {key}")
        else:
            tmp,_=atomic_npz(path,arrays)
            tmp.replace(path)
    if n != {"train":2135,"val":363}:
        raise ValueError(f"Scorable counts differ: {n}")
    print("Frozen labels verified",dict(n),flush=True)


def dataset_keys(prep, work, tag, inputs, ids):
    for key in ids:
        d=inputs[key]
        for g in d["groups"]:
            yield str(prep),str(work),tag,key,d["split"],d["seqs"],d["roles"],g["seed"]


def raw(scores, axis, antibody, antigen):
    stored=scores["chain_pair_iptm_chain_ids"]
    if len(stored)!=len(set(stored)) or set(stored)!=set(axis):
        raise ValueError("Confidence matrix chain axis mismatch")
    matrix=np.asarray(scores["chain_pair_iptm"],dtype=np.float64)
    if matrix.shape!=(len(axis),len(axis)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid iPTM matrix")
    a=[stored.index(axis[i]) for i in antibody]
    g=[stored.index(axis[i]) for i in antigen]
    picked=matrix[np.ix_(a,g)]
    if picked.min()<0 or picked.max()>1:
        raise ValueError("Out-of-range iPTM")
    return picked


def status_dict(path, receipt, expected):
    if path.is_file() and receipt.is_file():
        try:
            saved = json.loads(receipt.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        if saved.get("source")==expected and saved.get("sha256")==digest(path):
            return saved
    return None


def bundle(task):
    prep,work,tag,key,split,seqs,roles,seed=task
    prep,work=Path(prep),Path(work)
    folder=prep/"train_generation/cache"/f"{key}-s{seed}"
    src=folder/"poses.tar.zst"
    saved=json.loads((folder/"verified.json").read_text())
    meta=json.loads((folder/"trunk.json").read_text())
    if (saved["input_id"],saved["seed"],meta["seed"],saved["poses"])!=(key,seed,seed,30):
        raise ValueError(f"Bad receipt for {key}/{seed}")
    axis=tuple(sorted(seqs))
    ab=[i for i,c in enumerate(axis) if roles[c]!="antigen"]
    ag=[i for i,c in enumerate(axis) if roles[c]=="antigen"]
    pairs=np.array([(a,g) for a in ab for g in ag],dtype=np.int16)
    source=dict(input_id=key,seed=seed,pose_hash=saved["pose_archive_sha256"],
                meta_hash=digest(folder/"trunk.json"),axis=axis,roles=roles,
                sequences=seqs,extractor_hash=tag)
    source=json.loads(json.dumps(source))
    out=work/"features"/tag/split/key
    out.mkdir(parents=True,exist_ok=True)
    path=out/f"{seed}.npz"
    receipt=out/f"{seed}.json"
    if current:=status_dict(path,receipt,source):
        return dict(current,reused=True)
    if path.exists() or receipt.exists():
        quarantine=work/"audits"/"quarantine"/f"{key}-s{seed}-{time.time_ns()}"
        quarantine.mkdir(parents=True)
        for name in (path,receipt):
            if name.exists():
                name.replace(quarantine/name.name)
    if digest(src)!=saved["pose_archive_sha256"]:
        raise ValueError(f"Bad pose archive hash for {key}/{seed}")
    start=time.monotonic()
    members={}
    for row in meta["poses"]:
        for kind in ("pose_cif","summary_confidences"):
            name=row[kind]
            if name in members or not name or Path(name).name!=name:
                raise ValueError("Bad archive member")
            members[name]=int(row["sample_id"]),kind
    if len(members)!=60 or set(members.values())!={(i,k) for i in range(30) for k in (
        "pose_cif","summary_confidences")}:
        raise ValueError("Incomplete archived pose grid")
    coords=[None]*30
    it=np.full((30,len(ab),len(ag)),np.nan)
    with sp.Popen(["zstd","-qdc","--",str(src)],stdout=sp.PIPE) as reader:
        try:
            with tarfile.open(fileobj=reader.stdout,mode="r|") as tar:
                for item in tar:
                    if item.name not in members or not item.isfile():
                        raise ValueError(f"Unexpected or duplicate archive member {item.name}")
                    idx,kind=members.pop(item.name)
                    blob=tar.extractfile(item).read()
                    if kind=="pose_cif":
                        coords[idx]=blob
                    else:
                        it[idx]=raw(json.loads(blob),axis,ab,ag)
            reader.stdout.read()
        except BaseException:
            reader.kill()
            raise
        if reader.wait()!=0 or members or not np.isfinite(it).all():
            raise ValueError("Incomplete or unreadable pose archive")
    pair_vals,res_vals,site_vals,hbond_vals=[],[],[],[]
    pair_status,sc_status,res_ids,sites,hbond_ids=[],[],[],[],[]
    site_names,hbond_names=[],[]
    rosetta,rosetta_index,omitted,reconstructed,dropped=[],[],[],[],[]
    res_off,site_off,hbond_off,ros_off=[0],[0],[0],[0]
    pose_status=[]
    times=np.zeros(4)
    fallback=negative=0
    for i,blob in enumerate(coords):
        atoms,rows,chem,stage_times=measure(blob,seqs,axis,ab,ag,f"{key}/{seed}/{i}")
        if len(rows)!=len(pairs):
            raise ValueError("Incomplete pair grid")
        times += stage_times
        if chem:
            rosetta.extend((int(atoms.res_chain[ri]),int(atoms.res_pos[ri]),int(pi),ord(ch))
                           for ri,pi,ch in chem["mapping"])
            rosetta_index.append(float(chem["drift"]))
            omitted.extend((i,int(atoms.res_chain[ri]),int(atoms.res_pos[ri])) for ri in chem["omitted"])
            for destination,name in ((reconstructed,"reconstructed"),(dropped,"dropped")):
                destination.extend((i,int(atoms.res_chain[ri]),int(atoms.res_pos[ri]),atom)
                                   for ri,atom in chem[name])
        else:
            rosetta_index.append(np.nan)
        ros_off.append(len(rosetta))
        present=[]

        def atom_id(i):
            return int(atoms.chain[i]), int(atoms.res_pos[atoms.residue[i]])

        for pair, status, sc, sides, res, st_i, st_v, bonds, bond_v, neg in rows:
            pair_vals.append([pair[n] for n in PAIR])
            pair_status.append(status)
            sc_status.append(sc)
            present.append(status)
            negative+=neg
            for side in sides:
                res_ids.extend((int(atoms.res_chain[ri]),int(atoms.res_pos[ri])) for ri in side)
                res_vals.extend([res[n][ri] for n in RESIDUE] for ri in side)
                res_off.append(len(res_ids))
            sites.extend(atom_id(atom) for atom in st_i)
            site_names.extend(atoms.name[atom] for atom in st_i)
            site_vals.extend(st_v)
            site_off.append(len(sites))
            hbond_ids.extend((*atom_id(d),*atom_id(a)) for d,a in bonds)
            hbond_names.extend((atoms.name[d],atoms.name[a]) for d,a in bonds)
            hbond_vals.extend(bond_v)
            hbond_off.append(len(hbond_ids))
        bad=2 in present
        fallback+=bad
        pose_status.append(int(bad))
    if negative:
        raise ValueError(f"{negative} materially negative contextual SASA differences in {key}/{seed}")
    arrays=dict(chain_ids=np.array(axis),pair_chain_indices=pairs,raw_iptm=it,
                pose_status=np.asarray(pose_status,dtype=np.uint8),
                pair_status=np.asarray(pair_status,dtype=np.uint8).reshape(30,len(pairs)),
                sc_status=np.asarray(sc_status,dtype=np.uint8).reshape(30,len(pairs)),
                residue_offsets=np.asarray(res_off,dtype=np.int32),residue_ids=np.asarray(res_ids,dtype=np.int32).reshape(-1,2),
                site_offsets=np.asarray(site_off,dtype=np.int32),site_ids=np.asarray(sites,dtype=np.int32).reshape(-1,2),
                site_names=np.array(site_names,dtype="U4"),hbond_offsets=np.asarray(hbond_off,dtype=np.int32),
                hbond_ids=np.asarray(hbond_ids,dtype=np.int32).reshape(-1,4),hbond_names=np.asarray(hbond_names,dtype="U4").reshape(-1,2),
                rosetta_offsets=np.array(ros_off,dtype=np.int32),rosetta_map=np.asarray(rosetta,dtype=np.int32).reshape(-1,4),
                heavy_coordinate_drift=np.asarray(rosetta_index,dtype=np.float32),
                omitted_residues=np.asarray(omitted,dtype=np.int32).reshape(-1,3),
                reconstructed_atoms=np.asarray(reconstructed,dtype="U8").reshape(-1,4),
                dropped_atoms=np.asarray(dropped,dtype="U8").reshape(-1,4))
    for name, values, fields in (("pair",pair_vals,PAIR),("residue",res_vals,RESIDUE),
                                ("site",site_vals,SITE),("hbond",hbond_vals,BOND)):
        arr=np.asarray(values,dtype=np.float32).reshape(-1,len(fields))
        arrays[name+"_values"]=arr
        arrays[name+"_valid"]=np.isfinite(arr)
    tmp,checksum=atomic_npz(path,arrays)
    tmp.replace(path)
    rec=dict(source=source,sha256=checksum,poses=30,fallback=fallback,
             seconds=time.monotonic()-start,stages_seconds=times.tolist(),
             bytes=path.stat().st_size,worker_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
             contact_pairs=int(np.sum(arrays["pair_status"]!=1)),
             sc_failures=int(np.sum(arrays["sc_status"]==3)),reused=False)
    atomic_json(receipt,rec)
    return rec


def capacities():
    uid = os.getuid()
    cg=Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice")
    memory=int((cg/"memory.current").read_text())
    cpu=int((cg/"cpu.stat").read_text().splitlines()[0].split()[1])
    with Path("/proc/meminfo").open() as f:
        available=next(int(line.split()[1])*1024 for line in f if line.startswith("MemAvailable:"))
    return memory,available,cpu


def quota_remaining(work):
    fs=sp.check_output(["findmnt","-T",str(work),"-n","-o","SOURCE"],text=True).strip()
    result=sp.check_output(["quota","-w","-p"],text=True)
    free=shutil.disk_usage(work).free
    for line in result.splitlines():
        row=line.split()
        if row and row[0]==fs and int(row[3]):
            return min(free,1024*(int(row[3])-int(row[1].rstrip("*"))))
    raise ValueError("Cannot establish Alderaan quota headroom")


def pilot_ids(inputs):
    rows={k:v for k,v in inputs.items() if v["split"]=="train"}
    sorted_size=sorted(rows,key=lambda k:(rows[k]["tokens"],k))
    long=sorted_size[-1]
    def find(criteria):
        return next(k for k in sorted_size if criteria(rows[k]))
    repeat=find(lambda d:len({s for c,s in d["seqs"].items() if d["roles"][c]=="antigen"})
                < list(d["roles"].values()).count("antigen"))
    unknown=find(lambda d:any(set(s)-set("ACDEFGHIKLMNPQRSTVWY") for s in d["seqs"].values()))
    regular=find(lambda d:len(d["seqs"])==3 and {"heavy","light","antigen"}<=set(d["roles"].values()))
    first=[regular,repeat,unknown,long]
    bins=defaultdict(list)
    for key in sorted_size:
        d=rows[key]
        bins[len(d["seqs"])].append(key)
    more=[]
    for v in bins.values():
        more.extend(v[i] for i in np.linspace(0,len(v)-1,min(12,len(v)),dtype=int))
    values=list(dict.fromkeys([*first,*more,*sorted_size]))
    return first,values[:32]


def schedule(tasklist, workers, work, phase, allow_fail):
    pending=list(reversed(list(tasklist)))
    attempts=defaultdict(int)
    completed=[]
    failure=work/"audits"/"preflight"/"failed-shards.jsonl"
    size=len(pending)
    start=time.monotonic()
    peak_mem, peak_cpu=0,0.
    previous=next_check=None
    slots=0
    while pending:
        futures={}
        executor=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"))
        try:
            while pending or futures:
                now=time.monotonic()
                if next_check is None or now>=next_check:
                    memory,ram,cpu=capacities()
                    used=(cpu-previous[1])/1e6/(now-previous[0]) if previous else 0
                    previous=now,cpu
                    peak_mem,peak_cpu=max(peak_mem,memory),max(peak_cpu,used)
                    free=quota_remaining(work)
                    usable=memory<190_000_000_000 and ram>120_000_000_000 and free>CONFIG["resource_ceiling"]["disk_headroom_bytes"]
                    slots=min(workers,max(0,64-int(used)) + len(futures)) if usable else 0
                    if used>=63:
                        slots=min(slots,max(0,len(futures)-2))
                    next_check=now+45
                    print(f"{phase}: {len(completed)}/{size}, workers {len(futures)}/{slots}, "
                          f"owner RAM incl cache {memory/1e9:.1f} GB, host free {ram/1e9:.1f} GB, "
                          f"owner CPU {used:.1f}, quota headroom {free/1e9:.1f} GB",flush=True)
                while pending and len(futures)<slots:
                    task=pending.pop()
                    futures[executor.submit(bundle,task)]=task
                if not futures:
                    time.sleep(5)
                    continue
                done,_=wait(futures,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    task=futures[future]
                    try:
                        rec=future.result()
                    except BrokenProcessPool:
                        raise
                    except Exception as error:
                        attempts[task[3],task[-1]] += 1
                        with failure.open("a") as file:
                            file.write(json.dumps(dict(phase=phase,key=task[3],seed=task[-1],
                                attempt=attempts[task[3],task[-1]],error=str(error)))+"\n")
                        if not allow_fail:
                            raise
                        if attempts[task[3],task[-1]] < 2:
                            # Drain pending work and replace the pool before retrying this shard.
                            for f,t in list(futures.items()):
                                if f is not future and f.cancel():
                                    pending.append(t)
                                    futures.pop(f)
                            pending.insert(0,task)
                            futures.pop(future)
                            for f,t in list(futures.items()):
                                f.cancel()
                                pending.append(t)
                            futures.clear()
                            executor.shutdown(wait=True,cancel_futures=True)
                            raise BrokenProcessPool("Reinitializing after an isolated shard error")
                    else:
                        completed.append(rec)
                        if len(completed)%10==0 or size<=20:
                            print(f"{phase}: completed {len(completed)}/{size} bundles, "
                                  f"{rec['seconds']:.1f}s last bundle, re-used={rec['reused']}, "
                                  f"{rec['fallback']} fallback poses for {task[3]}/{task[-1]}",flush=True)
                    futures.pop(future)
        except BrokenProcessPool as error:
            if not allow_fail or str(error)!="Reinitializing after an isolated shard error":
                raise
        finally:
            executor.shutdown(wait=True,cancel_futures=True)
    duration=time.monotonic()-start
    result=dict(phase=phase,total=size,verified=len(completed),seconds=duration,peak_owner_memory=peak_mem,
                peak_owner_cpu=peak_cpu,new_bundles=sum(not d["reused"] for d in completed),
                bytes=sum(d["bytes"] for d in completed),fallback=sum(d["fallback"] for d in completed),
                sc_failures=sum(d["sc_failures"] for d in completed),
                contact_pairs=sum(d["contact_pairs"] for d in completed),
                stages_seconds=np.sum([d["stages_seconds"] for d in completed],axis=0).tolist(),
                peak_worker_rss_bytes=max((d["worker_peak_rss_bytes"] for d in completed),default=0))
    atomic_json(work/"audits"/"preflight"/f"{phase}.json",result)
    print(json.dumps(result),flush=True)
    return result


def audit(prep, work, tag, inputs):
    missing=[]
    scopes=defaultdict(int)
    statuses=defaultdict(int)
    summaries=[]
    for task in dataset_keys(prep,work,tag,inputs,inputs):
        _,_,_,key,split,seqs,roles,seed=task
        folder=work/"features"/tag/split/key
        path, receipt=folder/f"{seed}.npz",folder/f"{seed}.json"
        if not path.is_file() or not receipt.is_file():
            missing.append([key,seed])
            continue
        r=json.loads(receipt.read_text())
        source=r["source"]
        if r["sha256"]!=digest(path) or r["poses"]!=30 or source["extractor_hash"]!=tag or source["input_id"]!=key or source["seed"]!=seed:
            raise ValueError(f"Wrong cached provenance {key}/{seed}")
        with np.load(path,allow_pickle=False) as f:
            target=(30,list(roles.values()).count("heavy")+list(roles.values()).count("light"),
                         list(roles.values()).count("antigen"))
            if f["raw_iptm"].shape!=target or not np.isfinite(f["raw_iptm"]).all():
                raise ValueError("Cache iPTM grid differs")
            scores=f["raw_iptm"].reshape(30,-1).max(1).astype(np.float32)
            frozen=work.parent/"geometry-rank-v1/cache/3a68d95eb3fac097"/f"{key}.npz"
            with np.load(frozen,allow_pickle=False) as former:
                if not np.array_equal(scores,former["iptm"][CONFIG["seeds"].index(seed)]):
                    raise ValueError(f"#21 anchor differs for {key}/{seed}")
            counts=np.bincount(f["pair_status"].reshape(-1),minlength=3)
            for i,count in enumerate(counts):
                statuses[str(i)]+=int(count)
            if not r["fallback"]:
                summaries.append((r["sc_failures"],r["contact_pairs"]))
            scopes[split]+=30
    if missing:
        atomic_json(work/"audits"/"preflight"/"missing.json",missing)
        raise ValueError(f"{len(missing)} missing or failed bundles")
    if scopes!={"train":320250,"val":54600}:
        raise ValueError(f"Wrong final pose coverage: {scopes}")
    fails,contacts=map(sum,zip(*summaries))
    if contacts and fails/contacts>.05:
        raise ValueError("Sc is systematically unavailable on otherwise usable geometry")
    atomic_json(work/"audits"/"preflight"/"cache-complete.json",
                dict(poses=dict(scopes),pair_status=dict(statuses),extractor_hash=tag,
                     sc_fails=fails,sc_contact_pairs=contacts))


def main(args):
    ready,work=args.ready.resolve(),args.work.resolve()
    (work/"audits"/"preflight").mkdir(parents=True,exist_ok=True)
    if args.mode=="single":
        print(json.dumps(bundle(json.loads(args.task))),flush=True)
        return
    with (work/"writer.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prep,tag,inputs=freeze(ready,work)
        first,pilot=pilot_ids(inputs)
        atomic_json(work/"audits"/"preflight"/"pilot-inputs.json",dict(first=first,pilot=pilot))
        if args.mode=="audit":
            audit(prep,work,tag,inputs)
            return
        extract_labels(prep,inputs,work/"labels"/CONFIG["manifest_sha256"])
        first_summary=schedule(dataset_keys(prep,work,tag,inputs,first),min(4,args.workers),
                               work,"smoke",allow_fail=False)
        if first_summary["verified"] != 20:
            raise ValueError("Real smoke did not cover all four inputs")
        if first_summary["sc_failures"] > first_summary["contact_pairs"]*.15:
            raise ValueError("Shape-complementarity failure is systematic in real smoke")
        report=schedule(dataset_keys(prep,work,tag,inputs,pilot),min(4,args.workers),
                        work,"pilot32",allow_fail=False)
        if report["verified"]!=160:
            raise ValueError("The fixed 32-input pilot is incomplete")
        if args.mode=="pilot":
            return
        if report["peak_worker_rss_bytes"]>0:
            allowed_ram=11_000_000_000//max(report["peak_worker_rss_bytes"],1)
        else:
            allowed_ram=4
        count=max(1,min(args.workers,allowed_ram))
        print(f"Starting full extraction with {count} workers",flush=True)
        schedule(dataset_keys(prep,work,tag,inputs,inputs),count,work,"full",allow_fail=True)
        audit(prep,work,tag,inputs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("pilot","all","audit","single"))
    parser.add_argument("--ready",type=Path,required=True)
    parser.add_argument("--work",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--task")
    args=parser.parse_args()
    main(args)
