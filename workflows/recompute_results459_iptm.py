"""Repair the shipped-head ipTM column by exact pose and DockQ model pair."""

import argparse
import collections
import csv
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TRAINING = HERE / "runtime"
MANIFESTS = HERE / "manifests"
VERIFIED_SCORES = HERE.parent / "results/results459_chain_pair_iptm.csv"
ASYM_MAP = MANIFESTS / "asym_index_map.csv"
sys.path[:0] = [str(TRAINING / "run_logging"), str(TRAINING / "phases")]
os.environ.setdefault("LAYERNORM_TYPE", "openfold")

BASE = Path("analysis/results459.csv")
OUT = Path("analysis/results459_chain_pair_iptm.csv")
WORK = Path("analysis/results459_iptm_recompute")
FOLD = Path("training/fold")
EXTRAS = ("poses_extra:100", "poses_extra2:105", "poses_pinned:200", "poses_pinned2:205")
ROLES = FOLD / "chain_roles_all.csv"


def csv_rows(path):
    with path.open(newline="") as f:
        yield from csv.DictReader(f)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    os.replace(temp, path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def row_key(r):
    return r["structure"], str(r["seed"]), int(r["pose"]), r["interface"]


def model_pair(value):
    return tuple(sorted(value.split("+"))) if value else ()


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def consistent(values):
    if values and max(values) - min(values) <= 1.000001e-6:
        return values[0]
    return None


def original_matrix(unit, ost_paths):
    pdb, seed, pose = unit
    files = set()
    raw_paths = ost_paths.get(unit, ())
    for source in raw_paths:
        source = Path(source)
        doc = json.loads(source.read_text())
        model = doc.get("model")
        if not model:
            continue
        model = Path(model)
        if not model.name.endswith(f"_sample_{pose}.cif"):
            continue
        direct = model.with_name(model.stem.replace("_sample_", "_summary_confidence_sample_") + ".json")
        if direct.is_file():
            files.add(direct.resolve())
        else:
            files.update(p.resolve() for p in source.parent.parent.rglob(
                f"*summary_confidence_sample_{pose}.json"))
    if not files and not raw_paths:
        dirs = [d for d in (FOLD / "poses" / pdb).glob(f"{seed}-*") if (d / "run.json").is_file()]
        if len(dirs) == 1:
            files.update(p.resolve() for p in dirs[0].rglob(f"*summary_confidence_sample_{pose}.json"))
    if len(files) == 1:
        source = next(iter(files))
        return json.loads(source.read_text()).get("chain_pair_iptm"), str(source)
    return None, ""


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / "plan.json").exists():
        raise SystemExit("A plan already exists. Resume with gpu or merge.")
    old_digest = digest(BASE)
    rows = list(csv_rows(BASE))
    keys = {row_key(r) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate pose/interface keys in input CSV")
    roles = collections.defaultdict(dict)
    for r in csv_rows(ROLES):
        roles[r["pdb"]][r["ref_chain"]] = r["model_chain"]
    asym = {(r["structure"], r["model_chain"]): int(r["asym_index"])
            for r in csv_rows(ASYM_MAP)}
    raw = collections.defaultdict(set)
    for r in csv_rows(Path("analysis/ost_chain_map.csv")):
        key = row_key(r)
        if key in keys and key[2] < 5:
            raw[key[:3]].add(r["source"])
    archive = collections.defaultdict(list)
    archive_paths = collections.defaultdict(list)
    for f in sorted(Path("analysis/iptm_provenance").glob("*card*.csv")):
        for r in csv_rows(f):
            key = row_key(r)
            if key in keys and r.get("model_pair") and number(r["iptm"]) is not None:
                pair = tuple(sorted(chr(65 + int(i)) for i in r["model_pair"].split()))
                map_key = key[:3] + (pair,)
                archive[map_key].append(float(r["iptm"]))
                archive_paths[map_key].append(str(f))
    fixed = {}
    other = collections.defaultdict(list)
    for r in rows:
        k = row_key(r)
        pdb, _, pose, interface = k
        score = number(r["iptm"])
        names = interface.split("_", 1)[-1]
        if pose < 100 or score is None or len(names) != 2:
            continue
        if not all(i in roles[pdb] for i in names):
            continue
        pair = tuple(sorted(roles[pdb][i] for i in names))
        fixed[k] = pair
        other[k[:3] + (pair,)].append(score)

    groups = collections.defaultdict(lambda: collections.defaultdict(set))
    stats = collections.Counter()
    orig_cached = {}
    fields = list(rows[0]) + ["iptm_previous", "iptm_mean_previous", "iptm_source_previous",
                              "iptm_chains"]
    prepared = WORK / "prepared.csv"
    temp = prepared.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            k = row_key(r)
            pdb, seed, pose, _ = k
            pair = model_pair(r["dockq_chains"])
            old_score = r["iptm"]
            score, source, status, keep_mean = None, "", "", False
            if number(r["dockq"]) is None:
                status = "missing_dockq"
            elif len(pair) != 2 or pair[0] == pair[1]:
                status = "missing_dockq_chain_pair"
            else:
                if pose < 5:
                    unit = k[:3]
                    if unit not in orig_cached:
                        orig_cached[unit] = original_matrix(unit, raw)
                    mat, path = orig_cached[unit]
                    ii = [asym.get((pdb, c)) for c in pair]
                    if mat and all(i is not None and i < len(mat) for i in ii):
                        sc = number(mat[ii[0]][ii[1]])
                        if sc is not None:
                            if number(old_score) is not None and abs(float(old_score) - sc) < .000051:
                                score, source, status, keep_mean = (
                                    old_score, path, "verified_original_matrix", True)
                            else:
                                score, source, status = sc, path, "recovered_original_matrix"
                elif k in fixed and fixed[k] == pair:
                    score, source, status, keep_mean = (
                        old_score, r["iptm_source"], "verified_fixed_pair", True)

                ap = k[:3] + (pair,)
                if not status:
                    v = consistent(archive.get(ap))
                    if v is not None:
                        score, source, status = v, archive_paths[ap][0], "reused_archived_forward"
                if not status:
                    v = consistent(other.get(ap))
                    if v is not None:
                        score, source, status = v, "saved_same_pose_and_model_pair", "reused_exact_pair"
                if not status:
                    status = "pending_forward"
                    groups[(pdb, seed)][pose].add(pair)

            r["iptm_previous"] = old_score
            r["iptm_mean_previous"] = r["iptm_mean"]
            r["iptm_source_previous"] = r["iptm_source"]
            r["iptm"] = "" if score is None else score
            r["iptm_source"] = source
            r["iptm_status"] = status
            r["iptm_chains"] = "+".join(pair) if score is not None else ""
            if not keep_mean:
                r["iptm_mean"] = ""
            w.writerow(r)
            stats[status] += 1
    if digest(BASE) != old_digest:
        raise ValueError("Input CSV changed during preparation")
    os.replace(temp, prepared)
    tokens = {r["pdb"]: int(r["tokens"]) for r in csv_rows(
        MANIFESTS / "cache_train_structures_extended.csv")}
    jobs = [{"structure": p, "seed": s, "poses": {str(k): sorted(v) for k, v in sorted(d.items())},
             "tokens": tokens.get(p, 700)} for (p, s), d in groups.items()]
    jobs.sort(key=lambda r: (-len(r["poses"])*r["tokens"]**2, r["structure"], r["seed"]))
    write_json(WORK / "plan.json", dict(digest=old_digest, rows=len(rows), stats=dict(stats), jobs=jobs))
    print(f"{len(rows):,} rows; {len(jobs):,} units, {sum(len(r['poses']) for r in jobs):,} poses")
    print(dict(stats))


def model_chain_axis(feat, template_cif):
    """Match CIF label_asym_id to the sorted asym IDs used by Protenix matrices."""
    import gemmi

    template = gemmi.read_structure(str(template_cif))
    labels = [res.subchain for ch in template[0] for res in ch for _ in res]
    aidx = feat["asym_id"][feat["atom_to_token_idx"]].cpu().tolist()
    if len(labels) != len(aidx):
        raise ValueError("CIF and feature atom counts differ")
    mapping = collections.defaultdict(set)
    for a, c in zip(aidx, labels):
        mapping[a].add(c)
    if any(len(v) != 1 or not all(v) for v in mapping.values()):
        raise ValueError("CIF chain labels and feature asym IDs do not agree")
    names = [next(iter(mapping[i])) for i in sorted(mapping)]
    if len(set(names)) != len(names):
        raise ValueError("CIF chain labels are not unique")
    return names


def unit_matrix(model, configs, job):
    import numpy as np
    import torch
    import phase_j_build_cache as BC
    import phase_j_rescore_cache as RC

    pdb, seed = job["structure"], int(job["seed"])
    path = FOLD / "trunks" / pdb / f"free_{seed}.npz"
    feat, s_in, s, z, orig, nc = RC.load_unit(str(path), "cuda:0", memmap=True)
    unit, ids = BC.resolve_seed_dir(str(FOLD), pdb, seed, orig.cpu().numpy(), .01, .5)
    names = model_chain_axis(feat, BC.sample_cifs(unit, pdb)[0])
    with (np.load(FOLD / "labels30_all857" / pdb / f"free_{seed}.npz") as lab,
          np.load(path) as trunk):
        samples = [int(p) for p in lab["sample_index"]]
        if len(set(samples)) != len(samples) or samples[:len(ids)] != ids.tolist():
            raise ValueError("The label and trunk disagree on original pose IDs")
        extra = BC.label_ordered_extra_poses(
            pdb, seed, lab, len(ids), EXTRAS, roots=(str(FOLD),), trunk_z=trunk)
    row_for_pose = {p: i for i, p in enumerate(samples)}
    poses = sorted(int(p) for p in job["poses"])
    for p in poses:
        if p not in row_for_pose:
            raise ValueError(f"Pose {p} cannot be matched to its recorded generation bank")
        if any(c not in names for pair in job["poses"][str(p)] for c in pair):
            raise ValueError(f"Pose {p}: the DockQ model pair is absent from the matrix axis")
    chunk = min(10, max(1, 6_000_000 // len(feat["asym_id"])**2))
    out = {}
    i = 0
    while i < len(poses):
        take = poses[i:i+chunk]
        xyz = None
        try:
            rows = [row_for_pose[p] for p in take]
            xyz = torch.stack([orig[row] if row < len(ids) else
                               torch.as_tensor(extra[row - len(ids)], dtype=orig.dtype,
                                               device=orig.device)
                               for row in rows])
            values = RC.pair_iptm_only(model, configs, feat, s_in, s, z, xyz, nc)
        except torch.cuda.OutOfMemoryError:
            if chunk <= 1:
                raise
            values = None
        if values is None:
            del xyz
            torch.cuda.empty_cache()
            chunk = max(1, chunk // 2)
            continue
        if len(values) != len(take):
            raise ValueError("Confidence head returned the wrong number of poses")
        for p, item in zip(take, values):
            mat = item["chain_pair_iptm"].float().cpu().numpy()
            if (mat.shape != (len(names), len(names)) or not np.isfinite(mat).all()
                    or not np.allclose(mat, mat.T, atol=1e-6)):
                raise ValueError(f"Pose {p} returned a malformed chain-pair matrix")
            out[str(p)] = mat.tolist()
        i += len(take)
        del xyz, values
    return dict(structure=pdb, seed=str(seed), chains=names, matrices=out)


def recover_interface(pdb):
    """Recover native interfaces with an independently verified chain assignment."""
    from concurrent.futures import ThreadPoolExecutor
    from itertools import permutations
    from tempfile import TemporaryDirectory

    import numpy as np
    import phase_j_build_cache as BC
    import phase_j_fill_scores as FS
    from dockq_poses_extra import substitute

    assignments = {"8xcd": {"A": "C", "C": "B"},
                   "7tr4": {"A": "C", "C": "B", "D": "A", "E": "D"}}[pdb]
    ref_a, ref_b = ("A", "C") if pdb == "8xcd" else ("A", "D")
    ma, mb = assignments[ref_a], assignments[ref_b]
    pair = tuple(sorted((ma, mb)))
    iface = f"{pdb}_{ref_a}{ref_b}"
    baseline = {row_key(r): r for r in csv_rows(BASE) if r["interface"] == iface}
    keys = list(baseline)
    if len(keys) != 450:
        raise ValueError(f"Expected 450 unscored {iface} rows, found {len(keys)}")
    by_seed = collections.defaultdict(list)
    for key in keys:
        by_seed[key[1]].append(key)
    ref = Path(f"training/refs/{pdb}.cif")
    rseq = FS.seqs(str(ref), True)
    out, extra_jobs = [], []
    with TemporaryDirectory(prefix="results459_8xcd_") as temp:
        for seed, rows in sorted(by_seed.items()):
            with np.load(FOLD / "trunks" / pdb / f"free_{seed}.npz") as z:
                xyz = z["ci_coordinate"]
            unit, ids = BC.resolve_seed_dir(str(FOLD), pdb, int(seed), xyz, .01, .5)
            cifs = {int(Path(f).stem.rsplit("_sample_", 1)[1]): f for f in BC.sample_cifs(unit, pdb)}
            if set(cifs) != set(ids):
                raise ValueError(f"{pdb}/{seed}: could not verify original pose identities")
            template = cifs[min(cifs)]
            mseq = FS.seqs(template, False)
            refs = tuple(assignments)
            allowed = {r: {m for m in mseq if FS.cov_ident(rseq[r], mseq[m]) >= .90} for r in refs}
            if pdb == "8xcd":
                unique = all(allowed[r] == {assignments[r]} for r in refs)
            else:
                solutions = [dict(zip(refs, perm)) for perm in permutations(mseq, len(refs))
                             if all(m in allowed[r] for r, m in zip(refs, perm))]
                unique = solutions == [assignments]
            if not unique:
                raise ValueError(f"{pdb}/{seed}: reference-to-model sequence mapping is ambiguous: {allowed}")

            bank, tags = BC.extra_pose_bank(EXTRAS, pdb, int(seed), roots=(str(FOLD),))
            with np.load(FOLD / "labels30_all857" / pdb / f"free_{seed}.npz") as lab:
                sources = dict(zip(lab["sample_index"].tolist(), lab["pose_source"].tolist()))
            jobs = []
            for key in rows:
                pose = key[2]
                mdl = cifs.get(pose)
                if mdl is None:
                    if pose not in bank or tags[pose] != sources.get(pose):
                        raise ValueError(f"{pdb}/{seed}/{pose}: unverified pose source")
                    mdl = substitute(template, bank[pose], str(Path(temp)/f"{pdb}_{seed}_sample_{pose}.cif"))
                jobs.append((pdb, ref_a + ref_b, ref_a, ref_b, ma, mb, str(ref), mdl, pose, int(seed), temp))
            pending = {}
            with ThreadPoolExecutor(max_workers=8) as workers:
                for key, result in zip(rows, workers.map(FS.score_one, jobs)):
                    if result is None or model_pair(result["model_chains"]) != pair:
                        raise ValueError(f"OST did not return the intended model pair for {key}")
                    dockq = number(result["dockq"])
                    if dockq is None:
                        raise ValueError(f"OST returned an invalid DockQ score for {key}")
                    # Original samples carry the full confidence matrix beside the input CIF.
                    iptm = number(result["pair_iptm"]) if key[2] in cifs else None
                    src = "original_Protenix_confidence_matrix" if iptm is not None else ""
                    if iptm is None and pdb == "7tr4":
                        # The regenerated iPTM was indexed with the recorded roles mapping,
                        # which also resolves this reference interface to A+C.
                        iptm = number(baseline[key]["iptm"])
                        if iptm is not None:
                            src = "verified_regenerated_static_pair_A+C"
                    if iptm is None:
                        pending[str(key[2])] = [pair]
                    out.append(dict(key=key, pair=pair, dockq=dockq, iptm=iptm, iptm_source=src))
            if pending:
                extra_jobs.append(dict(structure=pdb, seed=seed, poses=pending))
            print(f"Recovered {pdb}/{seed}: {len(rows)} DockQ, {len(pending)} GPU poses", flush=True)
    filename = "supplement.json" if pdb == "8xcd" else "supplement_7tr4.json"
    write_json(WORK / filename, {"rows": out, "jobs": extra_jobs})


def read_supplements():
    return [json.loads((WORK / f).read_text()) for f in ("supplement.json", "supplement_7tr4.json")]


def prune_recovered_jobs(jobs, recovered):
    covered = {tuple(r["key"]) for r in recovered if r["iptm"] is not None}
    needed = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in csv_rows(WORK / "prepared.csv"):
        if r["iptm_status"] == "pending_forward" and row_key(r) not in covered:
            pdb, seed, pose, _ = row_key(r)
            needed[(pdb, seed)][str(pose)].add(model_pair(r["dockq_chains"]))
    out = []
    for job in jobs:
        d = needed[(job["structure"], job["seed"])]
        poses = {p: sorted(d[p]) for p in job["poses"] if d.get(p)}
        if poses:
            out.append({**job, "poses": poses})
    return out


def native_interface_absent():
    """Confirm absent reference interfaces from the original OST records for each seed."""
    units = collections.defaultdict(set)
    for r in csv_rows(BASE):
        if number(r["dockq"]) is None:
            pdb, seed, _, iface = row_key(r)
            units[(pdb, seed)].add(iface)
    absent = set()
    for (pdb, seed), ifaces in units.items():
        files = (FOLD / "poses" / pdb).glob(f"{seed}-*/ost_json/[0-4].json")
        observed = []
        for path in files:
            native = json.loads(path.read_text()).get("dockq_reference_interfaces")
            if isinstance(native, list):
                observed.append({frozenset(pair) for pair in native})
        for iface in ifaces:
            pair = frozenset(iface.split("_", 1)[-1])
            if observed and all(pair not in record for record in observed):
                absent.add((pdb, seed, iface))
    return absent


def gpu(shard, shards, with_supplement=False):
    import torch
    import phase_j_rescore_cache as RC

    if torch.cuda.memory.mem_get_info()[0] < 80 * 1024**3:
        raise SystemExit("GPU has less than 80 GiB free; refusing to contend with an existing job")
    base = json.loads((WORK / "plan.json").read_text())["jobs"][shard::shards]
    supplements = read_supplements() if with_supplement else []
    if supplements:
        base = prune_recovered_jobs(base, [r for d in supplements for r in d["rows"]])
    tasks = [(job, "matrices") for job in base]
    tasks += [(job, "matrices_supplement") for d in supplements for job in d["jobs"]]
    for directory in {d for _, d in tasks}:
        (WORK / directory).mkdir(exist_ok=True)
    print(f"GPU shard {shard}: {len(tasks):,} units, "
          f"{sum(len(job['poses']) for job, _ in tasks):,} poses", flush=True)
    model, configs = RC.build_model("/home/ebrahim/checkpoint", "protenix-v2", "cuda:0")
    failures = []
    for n, (job, directory) in enumerate(tasks, 1):
        key = f"{job['structure']}_{job['seed']}"
        path = WORK / directory / f"{key}.json"
        if not path.is_file():
            try:
                write_json(path, unit_matrix(model, configs, job))
            except (RuntimeError, ValueError, OSError) as e:
                print(f"Failed {key}: {type(e).__name__}: {e}", flush=True)
                failures.append(key)
                torch.cuda.empty_cache()
        if n % 20 == 0 or n == len(tasks):
            print(f"Shard {shard}: {n}/{len(tasks)} attempted, {len(failures)} failed", flush=True)
    if failures:
        raise SystemExit(f"Shard {shard}: incomplete units {failures}")


def original_ost_labels():
    """Keep the DockQ value and model pair from the same raw OST record."""
    labels = collections.defaultdict(dict)
    for row in csv_rows(Path("analysis/ost_chain_map.csv")):
        if int(row["pose"]) < 5 and row["ost_chains"] and number(row["dockq"]) is not None:
            key = row_key(row) + (model_pair(row["ost_chains"]),)
            labels[key][float(row["dockq"])] = row["source"]
    return labels


def merge():
    if OUT.exists():
        raise SystemExit(f"Output already exists: {OUT}")
    plan = json.loads((WORK / "plan.json").read_text())
    input_digest = digest(BASE)
    exact = {}
    supplements = read_supplements()
    recovery_rows = [r for d in supplements for r in d["rows"]]
    recovered = {tuple(r["key"]): r for r in recovery_rows}
    if len(recovered) != len(recovery_rows):
        raise ValueError("Duplicate recovered DockQ pose/interface keys")
    batches = [(job, "matrices") for job in prune_recovered_jobs(plan["jobs"], recovery_rows)]
    batches += [(job, "matrices_supplement") for d in supplements for job in d["jobs"]]
    for job, directory in batches:
        st, sd = job["structure"], job["seed"]
        path = WORK / directory / f"{st}_{sd}.json"
        saved = json.loads(path.read_text())
        if (saved["structure"], saved["seed"]) != (st, sd):
            raise ValueError(f"Wrong unit stored in {path}")
        ix = {name: i for i, name in enumerate(saved["chains"])}
        if not job["poses"].keys() <= saved["matrices"].keys():
            raise ValueError(f"Unexpected pose set for {st}/{sd}")
        for pose, pairs in job["poses"].items():
            matrix = saved["matrices"][pose]
            for a, b in pairs:
                val = number(matrix[ix[a]][ix[b]])
                if val is None:
                    raise ValueError(f"Nonfinite score for {st}/{sd}/{pose}/{a}+{b}")
                exact[(st, sd, int(pose), (a, b))] = val
    absent = native_interface_absent()
    ost = original_ost_labels()
    restored_ost = 0
    counts = collections.Counter()
    pending = 0
    recovery_count = 0
    prepared = WORK / "prepared.csv"
    temp = OUT.with_suffix(".tmp")
    with prepared.open(newline="") as prepared_file, BASE.open(newline="") as base_file, \
            temp.open("w", newline="") as output_file:
        reader = csv.DictReader(prepared_file)
        upstream = csv.DictReader(base_file)
        compare = {name: name for name in upstream.fieldnames
                   if name not in {"iptm_status", "iptm_matrix_cell", "iptm", "iptm_mean", "iptm_source"}}
        compare.update({name: f"{name}_previous" for name in ("iptm", "iptm_mean", "iptm_source")})
        fields = list(reader.fieldnames) + ["dockq_previous", "dockq_chains_previous",
                                            "dockq_source_previous"]
        if "iptm_matrix_cell" in upstream.fieldnames:
            fields.append("iptm_matrix_cell_previous")
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()
        for r, current in zip_longest(reader, upstream):
            if r is None or current is None or any(current.get(k) != r.get(v) for k, v in compare.items()):
                raise ValueError("Source pose keys, DockQ values, or original ipTM changed after preparation")
            if "iptm_matrix_cell" in current:
                r["iptm_matrix_cell_previous"] = current["iptm_matrix_cell"]
            for field in ("dockq", "dockq_chains", "dockq_source"):
                r[f"{field}_previous"] = r[field]
            pair = model_pair(r["dockq_chains"])
            key = row_key(r)
            matches = ost.get(key + (pair,), {})
            if number(r["dockq"]) is not None and len(matches) == 1:
                dockq, source = next(iter(matches.items()))
                if float(r["dockq"]) != dockq:
                    r["dockq"] = dockq
                    r["dockq_source"] = source
                    restored_ost += 1
            recovery = recovered.get(key)
            if r["iptm_status"] == "pending_forward":
                pending += 1
                if recovery is None:
                    r["iptm"] = exact[key[:3] + (pair,)]
                    r["iptm_source"] = "shipped_protenix_v2_cached_pose_forward"
                    r["iptm_status"] = "recomputed_exact_pair"
                    r["iptm_chains"] = "+".join(pair)
            if r["iptm_status"] == "missing_dockq" and (key[0], key[1], key[3]) in absent:
                r["iptm_status"] = "no_native_interface"
            if recovery is not None:
                if r["iptm_status"] != "missing_dockq" and r["interface"] != "7tr4_AD":
                    raise ValueError(f"Recovery overlaps a pre-existing DockQ value for {row_key(r)}")
                pair = tuple(recovery["pair"])
                saved = recovery["iptm"]
                r["dockq"] = recovery["dockq"]
                r["dockq_chains"] = "+".join(pair)
                r["dockq_chains_known"] = "1"
                r["dockq_source"] = f"OST_two_chain_reference_{r['interface']}"
                r["iptm"] = exact[row_key(r)[:3]+(pair,)] if saved is None else saved
                recovery_source = recovery.get("iptm_source")
                if saved is not None and not recovery_source:
                    if key[2] >= 5:
                        raise ValueError(f"No provenance for recovered ipTM {key}")
                    recovery_source = "original_Protenix_confidence_matrix"
                r["iptm_source"] = ("shipped_protenix_v2_cached_pose_forward"
                                    if saved is None else recovery_source)
                if saved is None:
                    r["iptm_status"] = "recomputed_exact_pair"
                elif row_key(r)[2] < 5:
                    r["iptm_status"] = "recovered_original_matrix"
                else:
                    r["iptm_status"] = "verified_fixed_pair"
                if row_key(r)[2] >= 5 and saved is not None:
                    r["iptm_mean"] = r["iptm_mean_previous"]
                r["iptm_chains"] = "+".join(pair)
                recovery_count += 1
            if current["iptm_status"] == "pair_conflict" and recovery is None:
                for field in ("iptm", "iptm_mean", "iptm_source", "iptm_chains"):
                    r[field] = ""
                r["iptm_status"] = "pair_conflict"
            if r["iptm"] and model_pair(r["iptm_chains"]) != pair:
                raise ValueError(f"ipTM model pair differs from DockQ for {row_key(r)}")
            counts[r["iptm_status"]] += 1
            writer.writerow(r)
    if (sum(counts.values()) != plan["rows"] or pending != plan["stats"].get("pending_forward", 0)
            or recovery_count != len(recovered)):
        raise ValueError("Output row counts do not match the prepared plan")
    if digest(BASE) != input_digest:
        raise ValueError("Source CSV changed during the final merge")
    os.replace(temp, OUT)
    print(f"{sum(counts.values()):,} rows: {OUT}")
    print(dict(counts))
    print(f"Restored {restored_ost:,} DockQ scores from the raw OST record for the selected pair.")


def main():
    global ASYM_MAP, BASE, OUT, WORK
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "recover", "recover7tr4", "gpu", "merge"))
    ap.add_argument("--baseline", type=Path, default=BASE,
                    help="raw results459.csv used to rebuild the verified table")
    ap.add_argument("--asym-map", type=Path, default=ASYM_MAP)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--work-dir", type=Path, default=WORK)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--with-supplement", action="store_true")
    a = ap.parse_args()
    ASYM_MAP, BASE, OUT, WORK = a.asym_map, a.baseline, a.out, a.work_dir
    if a.stage != "gpu" and not BASE.is_file():
        ap.error(f"missing raw baseline {BASE}; supply the original results459.csv with --baseline")
    if not 0 <= a.shard < a.shards:
        ap.error("shard must be between 0 and shards-1")
    if a.stage == "prepare":
        prepare()
    elif a.stage == "recover":
        recover_interface("8xcd")
    elif a.stage == "recover7tr4":
        recover_interface("7tr4")
    elif a.stage == "gpu":
        gpu(a.shard, a.shards, a.with_supplement)
    else:
        merge()


if __name__ == "__main__":
    main()
