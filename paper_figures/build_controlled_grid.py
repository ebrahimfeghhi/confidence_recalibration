"""The controlled grid: every interface exactly 15 seeds x 15 poses, with each pose's file on disk.

WHY A FIXED GRID. Every analysis in this thread compares variation across seeds against variation
across poses, and both arms have to read the same shaped data or the comparison is a pool-size
comparison instead. The master does not have that shape: on the free-noise axis 947 train interfaces
carry 15 seeds, 741 carry 1, and all 141 val interfaces carry 100. Correlating anything over that
mixture weights the 100-seed interfaces 6.7x and silently drops nothing, so the imbalance never
shows up as an error.

THE FREE-NOISE 15. Poses 0-4 are the original samples, 100-104 the first rediffusion batch and
105-109 the second -- fifteen poses per seed, all sharing that seed's trunk, all with fresh
diffusion noise. poses_extra3 has since added 110-114, so a 20-pose version of this grid is
available for 833 train interfaces (and no val ones yet); --poses picks between them. The pinned
axis, 200-214, is a separate matched 15 whose pose i carries identical noise across a structure's
seeds, and it reaches 280 interfaces so far while partition A is still filling.

TWO FILTERS, IN THIS ORDER. A seed is kept only if all 15 of its poses have BOTH a DockQ and an
ipTM -- a seed missing one pose would make its spread statistics incomparable to a complete seed's,
which matters because every analysis here is a within-seed statistic. An interface is then kept only
if 15 such seeds survive. Interfaces with more are cut to their FIFTEEN LOWEST SEED IDS: lowest
rather than best or random, because any rule that reads a score would select on the quantity being
measured, and the seed ids are assigned in generation order, not by quality.

POSE LOCATIONS. Samples 0-4 are real cifs written by the original inference run, at
<fold>/poses/<pdb>/<seed>-<hash>/predictions/<pdb>_sample_<i>.cif -- the hash is per run, so the
directory is globbed and cached per (fold, pdb, seed). Samples 100+ live as rows of a coords array
inside <fold>/<store>/<pdb>/free_<seed>.npz, so pose_row is the index into that array and is what a
reader needs on top of the path. Every path is checked to exist and the count is printed; a grid
whose files cannot be opened is worse than no grid.
"""
import argparse
import glob
import os
import pandas as pd

REPO = os.path.dirname(os.path.abspath(os.path.dirname(__file__)))
EXTRA = os.path.join(REPO, "extra_training")
FOLDS = {"train": "training/fold", "val83": "validation/fold"}
# first pose id -> (store, n) for the rediffusion batches; 0-4 are the originals and are special
STORES = [(100, "poses_extra", 5), (105, "poses_extra2", 5), (110, "poses_extra3", 5),
          (200, "poses_pinned", 5), (205, "poses_pinned2", 5)]
AXES = {"free15": list(range(5)) + list(range(100, 110)),
        "free20": list(range(5)) + list(range(100, 115)),
        "pinned": list(range(200, 215))}
_ORIG = {}


def original_cif(fold, pdb, seed, i):
    """The cif for sample i of this run, globbing the hashed run directory once per (pdb, seed)."""
    key = (fold, pdb, seed)
    if key not in _ORIG:
        hit = glob.glob(os.path.join(EXTRA, fold, "poses", pdb, f"{seed}-*"))
        _ORIG[key] = hit[0] if len(hit) == 1 else None
    d = _ORIG[key]
    return os.path.join(d, "predictions", f"{pdb}_sample_{i}.cif") if d else ""


def locate(fold, pdb, seed, pose):
    """-> (kind, store, path, row). row is the index into the npz coords array, -1 for a cif."""
    if pose < 5:
        return "original", "poses", original_cif(fold, pdb, seed, pose), -1
    for base, store, n in STORES:
        if base <= pose < base + n:
            return ("rediffuse", store,
                    os.path.join(EXTRA, fold, store, pdb, f"free_{seed}.npz"), pose - base)
    return "", "", "", -1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", default=os.path.join(EXTRA, "training/fold/abag_all_results.csv"))
    ap.add_argument("--poses", choices=sorted(AXES), default="free15")
    ap.add_argument("--seeds", type=int, default=15, help="seeds kept per interface")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip the per-file existence check")
    a = ap.parse_args()
    ids = AXES[a.poses]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                f"controlled_grid_{a.seeds}x{len(ids)}_{a.poses}.csv.gz")

    cols = ["dataset", "split", "structure", "interface", "seed", "pose", "pose_set",
            "dockq", "iptm", "iptm_mean", "deeprank_dockq"]
    m = pd.read_csv(a.master, usecols=cols, low_memory=False)
    m = m[(m.dataset == "sabdab") & m.pose.isin(ids)].copy()
    print(f"sabdab rows on the {a.poses} axis: {len(m):,}")

    # A seed survives only with ALL of its poses scored on BOTH scorers.
    m = m.dropna(subset=["dockq", "iptm"])
    cnt = m.groupby(["split", "interface", "seed"]).pose.nunique()
    full = cnt[cnt == len(ids)].reset_index()[["split", "interface", "seed"]]
    print(f"seeds with all {len(ids)} poses scored: {len(full):,}")

    # Then the interface, then the cut to the lowest a.seeds seed ids.
    keep = full.sort_values(["split", "interface", "seed"])
    keep = keep.groupby(["split", "interface"]).head(a.seeds)
    n_per = keep.groupby(["split", "interface"]).size()
    keep = keep[keep.set_index(["split", "interface"]).index.isin(
        n_per[n_per == a.seeds].index)]
    print(f"interfaces with >= {a.seeds} complete seeds: {keep.groupby(['split','interface']).ngroups:,}"
          f"  ({keep.split.value_counts().to_dict()} rows)")

    d = m.merge(keep, on=["split", "interface", "seed"], how="inner")
    d = d.sort_values(["split", "interface", "seed", "pose"]).reset_index(drop=True)

    loc = [locate(FOLDS[s], p, sd, int(po))
           for s, p, sd, po in zip(d.split, d.structure, d.seed, d.pose)]
    d["pose_kind"], d["pose_store"], d["pose_path"], d["pose_row"] = zip(*loc)
    d["pose_path"] = [os.path.relpath(p, REPO) if p else "" for p in d.pose_path]

    if not a.no_verify:
        uniq = sorted({p for p in d.pose_path if p})
        missing = [p for p in uniq if not os.path.exists(os.path.join(REPO, p))]
        print(f"pose files referenced: {len(uniq):,} distinct, {len(missing):,} missing")
        for p in missing[:5]:
            print(f"    MISSING {p}")

    d.to_csv(out, index=False)
    ng = d.groupby(["split", "interface"]).ngroups
    print(f"\n{len(d):,} rows | {ng:,} interfaces | {d.structure.nunique():,} structures "
          f"| {a.seeds} seeds x {len(ids)} poses = {a.seeds * len(ids)} per interface "
          f"({'BALANCED' if len(d) == ng * a.seeds * len(ids) else 'NOT BALANCED'})")
    print(f"-> {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
