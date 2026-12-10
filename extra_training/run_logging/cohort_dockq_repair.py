"""DockQ for the cohort rows whose repaired interface was never scored.

5,855 of the 20,991 changed rows land on a chain pair the evaluation never produced, over 3,883
distinct poses. Their DockQ cannot be relabelled from anything, so it is computed here with OST's
chain mapping FORCED to the arrangement the resolver chose -- the same arrangement the label is
built under, which is the whole point of the resolver.

NO ROWS ARE DROPPED. A pose whose repaired pair genuinely has no interface in the reference (7k7i
has one: D does not contact N, 14.66 A apart) still gets a row, with dockq empty and `why`
saying which pair OST reported nothing for. That is a fact about the structure, not a reason to
delete 2.4% of the cohort non-randomly.

POSES 100-109 HAVE NO CIF OF THEIR OWN. They were regenerated as coordinate npz files, so their
model cif is built the way dockq_poses_extra already builds one: copy a cif of the same unit as
a template and substitute the coordinates in file order, which phase_j_build_cache.cif_coords
documents as the order the cache stores.
"""
import argparse
import collections
import csv
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "eval"))
os.environ.setdefault("LAYERNORM_TYPE", "openfold")

ROLES = {"training/fold": "chain_roles_all.csv", "validation/fold": "chain_roles_all83.csv"}
FIELDS = ["structure", "interface", "seed", "pose", "resolved", "dockq", "forced_map",
          "model_pair", "why"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--changed", required=True)
    ap.add_argument("--flips", required=True)
    ap.add_argument("--extra", default="poses_extra:100,poses_extra2:105")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--shard", type=int, default=-1)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--scratch", default="/tmp/claude-1004/-home-ebrahim-confidence-"
                                         "recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/"
                                         "scratchpad/dockq_cohort")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    # EVERY CHANGED ROW, not only the ones with no borrowed value. The "pure relabel" shortcut --
    # taking the DockQ recorded for the interface the flip renames to -- was wrong: DockQ depends
    # on BOTH the reference pair and the model pair, so a different reference pair's score is a
    # different measurement, not the same one under a new name. All 20,991 changed rows are
    # rescored here against their OWN reference pair.
    need = list(csv.DictReader(open(a.changed)))
    want = collections.defaultdict(list)
    for r in need:
        want[(r["structure"], int(r["seed"]), int(r["pose"]))].append(r)
    keys = sorted(want)

    if a.shard < 0:
        bys = collections.defaultdict(list)
        for k in keys:
            bys[k[0]].append(k)
        order = sorted(bys, key=lambda s: -len(bys[s]))
        procs = []
        for i in range(a.workers):
            if not [s for j, s in enumerate(order) if j % a.workers == i]:
                continue
            procs.append(subprocess.Popen(
                [sys.executable, "-I", os.path.abspath(__file__),
                 "--changed", a.changed, "--flips", a.flips, "--out-dir", a.out_dir,
                 "--shard", str(i), "--workers", str(a.workers), "--extra", a.extra,
                 "--scratch", a.scratch],
                cwd=ROOT, stdout=open(os.path.join(a.out_dir, f"shard{i}.log"), "w"),
                stderr=subprocess.STDOUT))
        rc = [p.wait() for p in procs]
        print(f"{len(procs)} worker(s) finished, rc={rc}")
        if any(rc):
            raise SystemExit(f"STOP: shard(s) {[i for i, c in enumerate(rc) if c]} failed")
        rows = []
        for f in sorted(glob.glob(os.path.join(a.out_dir, "dockq_s*.csv"))):
            rows += list(csv.DictReader(open(f)))
        out = os.path.join(a.out_dir, "cohort_dockq_repair.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        got = sum(1 for r in rows if (r["dockq"] or "").strip())
        print(f"\nrows written: {len(rows):,}   with a DockQ: {got:,}   "
              f"no reference interface: {len(rows) - got:,}")
        if len(rows) - got:
            why = collections.Counter(r["why"] for r in rows if not (r["dockq"] or "").strip())
            for k, v in why.most_common(6):
                print(f"    {v:6,d}  {k}")
        print(f"-> {out}")
        return 0

    # ---- shard
    import numpy as np
    import copy_resolver as CR
    import phase_j_build_cache as BC
    import rescue_ost_mapping as RM
    import dockq_poses_extra as DPE
    from cross_trunk_iptm import pose_bank
    import ost_dockq

    arr_by = {}
    for r in csv.DictReader(open(a.flips)):
        arr_by[(r["structure"], int(r["seed"]), int(r["pose"]))] = (
            json.loads(r["arrangement"]), r["root"])

    inv = collections.defaultdict(dict)
    for root, rf in ROLES.items():
        p = os.path.join(ROOT, root, rf)
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                inv[r["pdb"].lower()][r["ref_chain"]] = ord(r["model_chain"]) - ord("A")

    bys = collections.defaultdict(list)
    for k in keys:
        bys[k[0]].append(k)
    order = sorted(bys, key=lambda s: -len(bys[s]))
    mine = [s for j, s in enumerate(order) if j % a.workers == a.shard]
    os.makedirs(a.scratch, exist_ok=True)

    rows, banks, refs, tmpl = [], {}, {}, {}
    for pdb in mine:
        for k in bys[pdb]:
            _s, seed, pose = k
            if k not in arr_by:
                raise SystemExit(f"STOP: no arrangement recorded for {k}")
            arr, root = arr_by[k]
            arr = {int(x): int(y) for x, y in arr.items()}
            froot = os.path.join(ROOT, root)
            if (pdb, seed) not in banks:
                espec = [f"{os.path.join(froot, rel)}:{base}" for rel, base in
                         (sp.rsplit(":", 1) for sp in a.extra.split(",") if sp.strip())]
                banks[(pdb, seed)] = pose_bank(froot, pdb, seed, espec)
                hits = sorted(glob.glob(os.path.join(froot, "poses", pdb, f"{int(seed)}-*")))
                if len(hits) != 1:
                    raise SystemExit(f"STOP: {pdb}/{seed} resolves to {len(hits)} pose dir(s)")
                ud = hits[0]
                cifs = {int(f.split("sample_")[-1].split(".")[0]): f
                        for f in BC.sample_cifs(ud, pdb)}
                if not cifs:
                    raise SystemExit(f"STOP: {pdb}/{seed} has no sample cif for a template")
                tmpl[(pdb, seed)] = (cifs, cifs[sorted(cifs)[0]])
                # THE REFERENCE LIVES UNDER THE UNIT'S OWN ROOT. This was hardcoded to
                # training/refs, so every validation structure failed with "No such file or
                # directory" from inside the scorer -- a missing reference reported as a scorer
                # crash, which is exactly how this looked for 9eg6.
                _refdir = os.path.join(ROOT, root.split("/")[0], "refs")
                refs[pdb] = RM.unit_reference(ud, 128, os.path.join(_refdir, f"{pdb}.cif"))
            bank = banks[(pdb, seed)]
            cifs, template = tmpl[(pdb, seed)]
            model_cif = cifs.get(pose)
            if model_cif is None:
                model_cif = os.path.join(a.scratch, f"{pdb}_{seed}_sample_{pose}.cif")
                if not os.path.exists(model_cif):
                    DPE.substitute(template, np.asarray(bank[pose], dtype=float), model_cif)
            cmap = CR.forced_chain_map(arr, inv.get(pdb, {}))
            if cmap is None:
                raise SystemExit(f"STOP: cannot build a forced chain map for {pdb}/{seed}/{pose}")
            dest = os.path.join(a.scratch, f"{pdb}_{seed}_{pose}_{'_'.join(cmap)}.json")
            # A SCORER REFUSAL IS RECORDED AND COUNTED, NOT FATAL. One structure's mapping that
            # OST will not accept ("Chem group mismatch in custom mapping", where OST's own
            # chemical-equivalence groups disagree with the resolver's composition groups) used to
            # kill the whole shard and discard every good row it had already produced. The pose
            # now carries an empty dockq and a `why` naming the refusal, which is the same
            # treatment a pose with no reference interface gets; the run reports the totals.
            ok = os.path.exists(dest)
            if not ok:
                ok = bool(ost_dockq.invoke(model_cif, refs[pdb], dest, chain_map=cmap))
            fail = ""
            if os.path.exists(dest):
                try:
                    _j = json.load(open(dest))
                    if isinstance(_j, dict) and _j.get("status") == "FAILURE":
                        fail = str(_j.get("exception") or "scorer FAILURE record").strip()
                except (ValueError, OSError):
                    fail = "scorer wrote an unreadable record"
            elif not ok:
                fail = "the scorer produced no record"
            if fail:
                for r in want[k]:
                    rows.append(dict(structure=pdb, interface=r["interface"], seed=seed,
                                     pose=pose, resolved=r["resolved"], dockq="",
                                     forced_map=" ".join(cmap), model_pair="",
                                     why=f"scorer refused the forced map: {fail[:200]}"))
                continue
            parsed = ost_dockq.parse(dest) or {}
            byref = {}
            for kk, v in parsed.items():
                c1, _, c2 = str(kk).partition(",")
                d = v.get("dockq") if isinstance(v, dict) else None
                if d is not None:
                    byref["".join(sorted((c1, c2)))] = float(d)
            for r in want[k]:
                # THE REFERENCE PAIR IS THE ROW'S OWN, AND IT NEVER CHANGES. An interface IS its
                # reference chain pair; the repair changes which MODEL chains that pair is scored
                # against, which is what the forced map above does. Reading `resolved` here --
                # the renamed pair -- asked OST for pairs that mostly do not exist and produced
                # the spurious finding that 71% of repaired rows had no reference interface.
                # Measured after the fix: the original pair was present in 1,112 of 1,112 runs.
                tgt = "".join(sorted(str(r["interface"]).split("_")[-1]))
                if tgt == "".join(sorted(str(r["resolved"]).split("_")[-1])):
                    raise SystemExit(
                        f"STOP: {pdb}/{seed}/{pose} {r['interface']}: the resolved name equals "
                        f"the pool pair, so this row is not a changed row and should not be here")
                d = byref.get(tgt)
                rows.append(dict(structure=pdb, interface=r["interface"], seed=seed, pose=pose,
                                 resolved=r["resolved"],
                                 dockq="" if d is None else f"{d:.6f}",
                                 forced_map=" ".join(cmap),
                                 model_pair=" ".join(sorted(
                                     c.split(":")[1] for c in cmap
                                     if c.split(":")[0] in str(r["interface"]).split("_")[-1])),
                                 why="" if d is not None else
                                 f"OST reported no interface for the pool pair {tgt}"))
        print(f"  {pdb}: {len(bys[pdb])} pose(s) done", flush=True)

    out = os.path.join(a.out_dir, f"dockq_s{a.shard}.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"shard {a.shard}: {len(rows)} row(s) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
