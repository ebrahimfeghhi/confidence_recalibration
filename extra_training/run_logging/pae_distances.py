#!/usr/bin/env python
"""Representative-atom distances for the cached pose pairs: one small npz per (interface, seed).

WHY A SIDECAR AND NOT A LOADER HOOK. The coordinates for poses 0-4, 100-104 and 105-109 live in
three places with three index conventions, and pose_bank already resolves all three -- so the
distances are computed HERE, through the same bank pae_cache.py used, and the training loader
just reads them. Re-deriving the conventions inside the loader would be a second place to get
them wrong, and the PAE and the distance would no longer be guaranteed to describe the same pose.

ONE DIRECTION ONLY. d(i, j) == d(j, i) for Euclidean distance, so the ag_ab block is the
transpose of ab_ag and storing it would be storing the same numbers twice. The loader transposes.

IT IS THE MODEL'S OWN DISTANCE. The confidence head's pose pathway is torch.cdist over the
DISTOGRAM REPRESENTATIVE atom of each token -- CB for a standard residue, CA for glycine
(parser.py:add_distogram_rep_atom_mask) -- and that mask is cached in the trunk npz as
ci_feat_distogram_rep_atom_mask. Using any other atom would give the head a geometry it never
sees.

CHEAP. fp16, one direction, so a file is 15 x n_i x n_j x 2 bytes -- about 0.8% of what the same
block costs in 64 bins, roughly 1.6 GB against the PAE cache's 186 GB. Pure numpy, no GPU.
"""
import argparse
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
sys.path.insert(0, os.path.join(ROOT, "phases"))

from cross_trunk_iptm import pose_bank            # noqa: E402
from pae_cache import cif_bank                    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="the PAE cache, read for its index arrays")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fold", default=f"{ROOT}/training/fold")
    ap.add_argument("--extra", action="append",
                    default=[f"{ROOT}/training/fold/poses_extra:100",
                             f"{ROOT}/training/fold/poses_extra2:105"])
    ap.add_argument("--originals-from-cif", action="store_true", default=True,
                    help="read poses 0-4 from the prediction cifs, matching pae_cache")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    files = sorted(f for f in glob.glob(os.path.join(a.cache_dir, "*.npz"))
                   if not f.endswith(".tmp.npz"))
    if a.limit:
        files = files[:a.limit]
    print(f"{len(files)} cache file(s) -> {a.out_dir}", flush=True)

    # Group by (pdb, seed): the coordinate bank and the rep-atom mask are per unit, and a unit
    # serves every interface of that structure.
    import collections
    by_unit = collections.defaultdict(list)
    for f in files:
        z = np.load(f, allow_pickle=True)
        by_unit[(str(z["pdb"]), int(z["seed"]))].append(
            (f, np.asarray(z["poses"]), np.asarray(z["rows_idx"]), np.asarray(z["cols_idx"])))

    done = skipped = 0
    for (pdb, seed), jobs in sorted(by_unit.items()):
        if all(os.path.exists(os.path.join(a.out_dir, os.path.basename(f))) for f, *_ in jobs):
            skipped += len(jobs)
            continue
        tp = os.path.join(a.fold, "trunks", pdb, f"free_{seed}.npz")
        if not os.path.exists(tp):
            print(f"  SKIP {pdb}/{seed}: no trunk", flush=True)
            skipped += len(jobs)
            continue
        z = np.load(tp, allow_pickle=True)
        mask = np.asarray(z["ci_feat_distogram_rep_atom_mask"]).astype(bool)
        bank = pose_bank(a.fold, pdb, seed, a.extra)
        if a.originals_from_cif:
            for k, v in cif_bank(a.fold, pdb, seed).items():
                if k in bank:
                    bank[k] = v
        for f, poses, rows, cols in jobs:
            dst = os.path.join(a.out_dir, os.path.basename(f))
            if os.path.exists(dst):
                continue
            blocks = []
            for p in poses:
                c = np.asarray(bank[int(p)], dtype=np.float64)
                if c.shape[0] != mask.shape[0]:
                    raise SystemExit(f"STOP: {pdb}/{seed} pose {p}: {c.shape[0]} atoms but the "
                                     f"rep mask is over {mask.shape[0]}")
                rep = c[mask]                                   # [N_token, 3]
                d = np.linalg.norm(rep[rows][:, None, :] - rep[cols][None, :, :], axis=-1)
                blocks.append(d.astype(np.float16))
            tmp = dst[:-4] + ".tmp.npz"
            np.savez(tmp, poses=poses, rows_idx=rows, cols_idx=cols,
                     dist=np.stack(blocks), pdb=pdb, seed=seed)
            os.replace(tmp, dst)
            done += 1
            if done % 100 == 0:
                print(f"  [{done}] {os.path.basename(dst)}  "
                      f"{os.path.getsize(dst)/1e6:.1f} MB", flush=True)
    print(f"DONE {done} written, {skipped} already present -> {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
