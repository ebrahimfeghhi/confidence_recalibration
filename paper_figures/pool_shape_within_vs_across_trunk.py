"""Is a within-trunk pool intrinsically harder to pick from, at the same oracle gain?

Matching the two arms on ORACLE GAIN matches the headroom but NOT the difficulty of the
ranking problem. A pool whose best pose is one needle among fourteen look-alikes has the same
oracle gain as a pool with five near-optimal poses, and the second is far easier to win: a
sloppy scorer still lands on something good. If within-trunk pools are needle-shaped and
across-trunk pools are not, then part of what looks like selector blindness is the task.

Reported per arm, averaged over repeats and interfaces with equal weight per interface:
  margin      best minus second best -- how much a one-rank mistake costs
  n_near      how many of the 15 are within 0.05 DockQ of the best -- how many ways to win
  spread      best minus the pool mean -- the oracle gain over a random pick
"""
import sys
import numpy as np
import pandas as pd

PIN = np.arange(200, 205)
MASTER_POSES = np.array([*range(5), *range(100, 110)])
N = 15

dq = pd.read_csv("../extra_training/training/fold/poses_pinned/dockq_pinned.csv",
                 usecols=["iface", "seed", "sample", "dockq"])
dq = dq[dq["sample"].isin(PIN)].rename(columns={"iface": "interface"})
m = pd.read_csv("../extra_training/training/fold/abag_all_results.csv",
                usecols=["dataset", "interface", "seed", "pose", "pose_set", "dockq"])
m = m[m.dataset.eq("sabdab") & (((m.pose_set.eq("orig")) & m.pose.between(0, 4)) |
                               ((m.pose_set.eq("regen")) & m.pose.between(100, 109)))]
m = m.dropna(subset=["dockq"])

a = dq.groupby(["interface", "seed"])["sample"].nunique().eq(5).groupby("interface").sum()
b = m.groupby(["interface", "seed"]).pose.nunique().eq(N).groupby("interface").sum()
cohort = sorted(set(a[a >= N].index) & set(b[b >= N].index))
print(f"cohort {len(cohort)} interfaces")

def stats(pool):                       # pool: (repeats, 15)
    s = np.sort(pool, axis=1)[:, ::-1]
    return np.stack([s[:, 0] - s[:, 1],
                     (pool >= s[:, :1] - .05).sum(axis=1).astype(float),
                     s[:, 0] - pool.mean(axis=1)], axis=1).mean(axis=0)

rows = []
for iface in cohort:
    p = dq[dq.interface.eq(iface)]
    seeds = np.sort(p.seed.unique())[:N]
    g = p[p.seed.isin(seeds)].pivot_table(index="sample", columns="seed", values="dockq")
    trunk = g.reindex(index=PIN, columns=seeds).to_numpy()        # (5 pose idx, 15 seeds)
    f = m[m.interface.eq(iface)]
    fs = np.sort(f.seed.unique())[:N]
    h = f[f.seed.isin(fs)].pivot_table(index="seed", columns="pose", values="dockq")
    diff = h.reindex(index=fs, columns=MASTER_POSES).to_numpy()   # (15 seeds, 15 poses)
    if np.isnan(trunk).any() or np.isnan(diff).any():
        continue
    rows.append(("Trunk", *stats(trunk)))
    rows.append(("Diffusion", *stats(diff)))

d = pd.DataFrame(rows, columns=["arm", "margin", "n_near", "spread"])
print(d.groupby("arm").mean().round(4).to_string())
print(f"\ninterfaces used: {len(d)//2}")
