"""Does the prediction bias vary BY SEED within an interface? That would explain why the
head helps within-seed ranking but hurts across-seed ranking."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import common as C

rows = []
for split in ("train", "holdout"):
    for ep in C.epochs(split):
        d = C.load(split, ep)
        g = d.groupby(["structure", "interface"], sort=False)
        # nested variance of the prediction ERROR (p - y): between interfaces,
        # between seeds within an interface, and within a seed. Exact sums of squares.
        d = d.assign(err=d.predicted - d.dockq_percentile)
        gm = d.err.mean()
        im = d.groupby(["structure", "interface"]).err.transform("mean")
        sm = d.groupby(["structure", "interface", "seed"]).err.transform("mean")
        ss_total = float(((d.err - gm) ** 2).sum())
        ss_iface = float(((im - gm) ** 2).sum())
        ss_seed = float(((sm - im) ** 2).sum())
        ss_pose = float(((d.err - sm) ** 2).sum())
        assert abs(ss_iface + ss_seed + ss_pose - ss_total) < 1e-6 * max(1.0, ss_total)
        # how much MSE each level of centring removes
        mse_raw = float((d.err ** 2).mean())
        mse_if = float(((d.err - im) ** 2).mean())
        mse_sd = float(((d.err - sm) ** 2).mean())
        rows.append(dict(split=split, epoch=ep, n=len(d),
                         ss_interface_pct=100 * ss_iface / ss_total,
                         ss_seed_pct=100 * ss_seed / ss_total,
                         ss_pose_pct=100 * ss_pose / ss_total,
                         mse_raw=mse_raw, mse_iface_centred=mse_if, mse_seed_centred=mse_sd,
                         seed_offset_std=float(d.groupby(["structure", "interface", "seed"]).err.mean()
                                               .groupby(level=[0, 1]).std().mean())))
        r = rows[-1]
        print(f"  {split:8s} ep{ep:<3d} error variance: iface {r['ss_interface_pct']:5.1f}%  "
              f"seed {r['ss_seed_pct']:5.1f}%  pose {r['ss_pose_pct']:5.1f}%   "
              f"MSE raw {mse_raw:.4f} -> iface-centred {mse_if:.4f} -> seed-centred {mse_sd:.4f}", flush=True)
R = pd.DataFrame(rows)
R.to_csv("tables/a1b_seed_offsets.csv", index=False)
print("\n  wrote tables/a1b_seed_offsets.csv")
