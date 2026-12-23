#!/usr/bin/env python
"""WHICH TRAIN STRUCTURES NEED WHAT, to bring every one of them to 15 pinned-noise poses.

THE PROBLEM THIS SOLVES. Pinned arm 1 (--nsample 5 --sample-base 200 --seed-base 555000, into
training/fold/poses_pinned) was stopped at 6,950 of 7,309 train units. Because rediffuse_batch
walks structures cheapest-first, what is missing is not a random 5% -- it is the whole large-token
tail. So "the pinned pool" is currently biased against big structures, and the fix is not one more
uniform arm but three different ones, because a structure that already has five poses needs ten
more while a structure that has none needs all fifteen, and fifteen samples in one batch does not
fit on the card above ~1,800 tokens.

THE PARTITIONS, and the argv each one implies:

  A  all of its units already have an npz in poses_pinned
     --nsample 10 --sample-base 205 --seed-base 555001
  B  none of its units do, and it is UNDER 1800 tokens
     --nsample 15 --sample-base 200 --seed-base 555000
  C  none of its units do, and it is 1800 TOKENS OR MORE -- two passes, because one batch of 15
     at that size exceeds the card:
     --nsample 10 --sample-base 200 --seed-base 555000   then
     --nsample 5  --sample-base 210 --seed-base 555002

A SEPARATE --seed-base PER PASS IS NOT COSMETIC. sample_diffusion draws its initial noise as one
torch.randn of shape [N_sample, N_atom, 3] filled row-major, so a 10-sample draw at seed-base
555000 reproduces arm 1's five poses as its first five. Partition A therefore moves to 555001 and
partition C's second pass to 555002; partition B can keep 555000 precisely because none of its
units were ever drawn at it.

TOKEN COUNT IS z_trunk.shape[0], read out of the npy header inside each structure's trunk npz
rather than decompressed, and rather than taken from all857_indices.csv. The two agree on all 856
structures today -- this script checks and reports that -- but the trunk is the thing the sampler
is actually conditioned on and the thing whose size sets the memory peak, so it is the authority.

A PARTLY-DONE STRUCTURE -- some of its units present, some not -- would belong in A for the seeds
it has and would additionally need its missing seeds at 200-204. There are none today (arm 1 was
stopped on a structure boundary), and this script counts them and prints them rather than assuming
so; `--emit partial` is the list, and it is empty.

SCOPE: 15 SEEDS PER STRUCTURE, AND ONLY STRUCTURES THAT HAVE 15. The trunk store is ragged -- train
holds 459 structures at 15 seeds, 3 at 10 and 394 at 1; val83 holds all 83 at THIRTY -- while every
seed-scaling figure takes the 15 numerically lowest seed ids and drops a structure that cannot
supply 15 (paper_figures/trunk_vs_diffusion_selectability.py line 168, np.sort(...)[:N] with N=15;
paper_figures/within_seed_variance_shares.py line 31, np.sort(eligible[:15])). Generating outside
that window buys nothing any figure can read, so --min-seeds / --max-seeds default to 15 here and
the partition sizes below are the in-scope sizes. The out-of-scope structures are NOT a mistake to
clean up: 394 single-seed structures at one seed is deliberate (see the results.csv memory note),
and arm-1 poses already on disk for them stay on disk.

THE SAME WINDOW IS THE CSV FILTER. `--emit scope` prints the in-scope (structure, seed) pairs so
the dedicated csv and the master merge can be filtered to exactly the set that was generated,
rather than trusting that only in-scope rows were ever written -- arm 1 wrote 200-204 rows for
out-of-scope structures before it was stopped, and they must not reach either table.

USAGE
    python -I run_logging/pinned_partitions.py                 # the report
    python -I run_logging/pinned_partitions.py --emit B        # comma-separated pdb ids for --only
    python -I run_logging/pinned_partitions.py --emit scope    # pdb,seed per line, the csv filter
"""
import argparse
import collections
import csv
import glob
import os
import sys
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # extra_training/

# THE CUT, AND WHY IT IS HERE. Measured on an idle card 4 (97,887 MiB total): --nsample 15 on
# 8vba (1,786 tokens) peaked 43,533 MiB and completed a unit; --nsample 10 on 9q5m (2,354 tokens,
# the largest structure in the set) peaked 68,535 MiB. Cost tracks token count far harder than
# sample count, so the sample-proportional part of 9q5m's 68.5 GiB taken to 15 lands past the
# card. 1800 sits in the gap between the largest measured success (1,786) and the smallest
# structure that has no measurement (1,821).
TOKEN_CUT = 1800


def z_tokens(path):
    """z_trunk.shape[0] from the npy header inside the npz, without decompressing the array."""
    with zipfile.ZipFile(path) as z:
        name = next((n for n in z.namelist() if n in ("z_trunk.npy", "z_trunk")), None)
        if name is None:
            return None
        with z.open(name) as fh:
            ver = np.lib.format.read_magic(fh)
            reader = {(1, 0): np.lib.format.read_array_header_1_0,
                      (2, 0): np.lib.format.read_array_header_2_0}[ver]
            shape, _fortran, _dtype = reader(fh)
    return int(shape[0])


def seed_id(name):
    """The integer seed out of free_<seed>[.npz]. Parsed, not sliced -- see --max-seeds."""
    tail = os.path.basename(name)[:-4].split("_")[-1] if name.endswith(".npz") \
        else os.path.basename(name).split("_")[-1]
    return int(tail) if tail.lstrip("-").isdigit() else -1


def survey(fold, poses, min_seeds=15, max_seeds=15):
    """One record per IN-SCOPE structure: its capped units, which already have a pinned pose
    npz, and its token count. The cap is applied here so every count downstream -- partition
    sizes, runtime estimates, the csv filter -- describes one set rather than three."""
    units = {}
    for p in sorted(glob.glob(os.path.join(fold, "trunks", "*", "*.npz"))):
        units.setdefault(os.path.basename(os.path.dirname(p)), []).append(p)
    dropped = {k: len(v) for k, v in units.items() if min_seeds and len(v) < min_seeds}
    out = []
    for pdb, paths in sorted(units.items()):
        if pdb in dropped:
            continue
        kept = sorted(paths, key=seed_id)[:max_seeds] if max_seeds else sorted(paths, key=seed_id)
        names = [os.path.basename(p) for p in kept]
        have = [n for n in names if os.path.exists(os.path.join(poses, pdb, n))]
        out.append(dict(pdb=pdb, units=names, have=sorted(have),
                        missing=sorted(set(names) - set(have)),
                        seeds=[seed_id(n) for n in names],
                        n_on_disk=len(paths), tokens=z_tokens(kept[0])))
    return out, dropped


def partitions(rows, cut=TOKEN_CUT):
    full = [r for r in rows if r["have"] and not r["missing"]]
    part = [r for r in rows if r["have"] and r["missing"]]
    none = [r for r in rows if not r["have"]]
    # A partly-done structure needs 205-214 for every unit it has, exactly like A. It ALSO needs
    # 200-204 for the units it is missing, which is a different pass; `partial` names them so that
    # pass can be aimed, and A deliberately includes them so the 205-214 half is not forgotten.
    return {
        "A": sorted(full + part, key=lambda r: (r["tokens"] or 0, r["pdb"])),
        "B": sorted((r for r in none if (r["tokens"] or 0) < cut),
                    key=lambda r: (r["tokens"] or 0, r["pdb"])),
        "C": sorted((r for r in none if (r["tokens"] or 0) >= cut),
                    key=lambda r: (r["tokens"] or 0, r["pdb"])),
        "partial": sorted(part, key=lambda r: (r["tokens"] or 0, r["pdb"])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--poses", default=f"{ROOT}/training/fold/poses_pinned",
                    help="the arm-1 pose store, i.e. what counts as 'already has 200-204'")
    ap.add_argument("--ignore-poses", action="store_true",
                    help="PARTITION BY SIZE ALONE, as if nothing were on disk. What partition A "
                         "exists for is train's half-finished arm 1; val83 has no arm 1 at all and "
                         "takes its 15 poses in one pass, so for val the question is only 'does 15 "
                         "in one batch fit', i.e. B or C. Without this, the moment that one pass "
                         "starts writing into --poses its own structures would re-partition from B "
                         "into A and a resume would see a different, smaller B. A resume is "
                         "rediffuse_batch's job -- it skips units whose npz exists -- not this "
                         "script's.")
    ap.add_argument("--indices", default=f"{ROOT}/training/prep/all857_indices.csv")
    ap.add_argument("--cut", type=int, default=TOKEN_CUT)
    ap.add_argument("--min-seeds", type=int, default=15)
    ap.add_argument("--max-seeds", type=int, default=15)
    ap.add_argument("--emit", default="",
                    choices=["", "A", "B", "C", "partial", "scope", "out_of_scope"],
                    help="A|B|C|partial: that partition's pdb ids, comma-separated, for --only. "
                         "scope: one 'pdb,seed' per line, the in-scope unit set, which is what "
                         "the csv filter uses. out_of_scope: the dropped pdb ids.")
    a = ap.parse_args()

    rows, dropped = survey(a.fold, os.devnull if a.ignore_poses else a.poses,
                           a.min_seeds, a.max_seeds)
    if not rows:
        print(f"STOP: no trunks under {a.fold}/trunks", file=sys.stderr)
        return 1
    P = partitions(rows, a.cut)

    if a.emit == "scope":
        for r in rows:
            for s in r["seeds"]:
                print(f"{r['pdb']},{s}")
        return 0
    if a.emit == "out_of_scope":
        print(",".join(sorted(dropped)))
        return 0
    if a.emit:
        print(",".join(r["pdb"] for r in P[a.emit]))
        return 0

    idx = {}
    with open(a.indices) as fh:
        for r in csv.DictReader(fh):
            try:
                idx[r["pdb_id"]] = int(r["num_tokens"])
            except (KeyError, ValueError):
                pass
    bad = [(r["pdb"], r["tokens"], idx.get(r["pdb"])) for r in rows
           if r["pdb"] in idx and idx[r["pdb"]] != r["tokens"]]

    n_units = sum(len(r["units"]) for r in rows)
    n_have = sum(len(r["have"]) for r in rows)
    capped = sum(r["n_on_disk"] - len(r["units"]) for r in rows)
    print(f"IN SCOPE: {len(rows)} structure(s), {n_units} unit(s); {n_have} unit(s) already have "
          f"a pinned pose npz in {os.path.relpath(a.poses, ROOT)}")
    print(f"OUT OF SCOPE: {len(dropped)} structure(s) with fewer than {a.min_seeds} seeds "
          f"({sum(dropped.values())} unit(s)); seed counts "
          f"{dict(sorted(collections.Counter(dropped.values()).items()))}")
    print(f"CAPPED AWAY by --max-seeds {a.max_seeds}: {capped} unit(s) of in-scope structures")
    print(f"z_trunk.shape[0] vs all857_indices num_tokens: "
          f"{len(bad)} disagreement(s){'' if not bad else ' ' + str(bad[:8])}")
    print(f"token cut for partition C: {a.cut}\n")

    spec = {"A": "--nsample 10 --sample-base 205 --seed-base 555001",
            "B": "--nsample 15 --sample-base 200 --seed-base 555000",
            "C": "--nsample 10 --sample-base 200 --seed-base 555000  +  "
                 "--nsample 5 --sample-base 210 --seed-base 555002"}
    print(f"{'part':<5}{'structs':>8}{'units':>7}{'poses':>8}{'tokens':>14}   argv")
    for k in ("A", "B", "C"):
        g = P[k]
        u = sum(len(r["units"]) for r in g)
        npose = u * (10 if k == "A" else 15)
        tk = [r["tokens"] or 0 for r in g]
        rng = f"{min(tk)}-{max(tk)}" if tk else "-"
        print(f"{k:<5}{len(g):>8}{u:>7}{npose:>8}{rng:>14}   {spec[k]}")
    print(f"\npartly-done structures (some units pinned, some not): {len(P['partial'])}")
    for r in P["partial"]:
        print(f"    {r['pdb']}  {r['tokens']} tok  {len(r['have'])}/{len(r['units'])} present  "
              f"missing {r['missing']}")

    print("\npartition C, per structure (this is the set the 15-in-one-batch peak would break):")
    for r in P["C"]:
        print(f"    {r['pdb']}  {r['tokens']:>5} tok  {len(r['units']):>2} unit(s)")
    print("\npartition B, largest first (its top end is the measured 15-sample success):")
    for r in reversed(P["B"][-8:]):
        print(f"    {r['pdb']}  {r['tokens']:>5} tok  {len(r['units']):>2} unit(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
