"""Does ipTM actively pick a WORSE-than-random pose within a seed, and does DeepRank-Ab?

WHY THIS EXISTS. On the 157-interface pinned cohort, ipTM handed back 54% of what it won on
the diffusion axis and lost on 41% of interfaces, while DeepRank-Ab's error structure was the
same on both axes -- the signature of an ipTM-specific pathology. But that cohort is the
small-structure end of the generation order, so it is both small and easy, and on the full
751-interface grid the two selectors degrade IDENTICALLY within a trunk (ipTM 3.50x, DeepRank
3.53x). Before a report claims ipTM anti-selects and DeepRank does not, the claim has to hold
at scale.

The within-seed arm needs no pinned poses -- 15 poses of one seed share a trunk by
construction -- so it can be measured on every interface with a complete grid. The baseline is
the POOL MEAN, which is what a random pick returns in expectation, so a negative number is a
selector doing worse than choosing at random.

A SIGN TEST, NOT A MEAN. Give-back ratios and win/loss counts are the quantities the pinned
analysis reported, so they are reproduced here on the larger cohort rather than replaced.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
POSES = np.array([*range(5), *range(100, 110)])
N = 15

d = pd.read_csv("../extra_training/training/fold/abag_all_results.csv",
                usecols=["dataset", "interface", "seed", "pose", "pose_set", "dockq",
                         "iptm", "deeprank_dockq"])
d = d[d.dataset.eq("sabdab") & ((d.pose_set.eq("orig") & d.pose.between(0, 4)) |
                                (d.pose_set.eq("regen") & d.pose.between(100, 109)))]
d = d.dropna(subset=["dockq", "iptm", "deeprank_dockq"])
d = d[d.groupby(["interface", "seed"]).pose.transform("nunique").eq(N)]
d = d[d.groupby("interface").seed.transform("nunique").ge(N)]

# THE ACROSS ARM AT SCALE IS TRUNK *AND* NOISE. A pure-trunk arm needs pinned poses, which
# exist for 157 interfaces; here the point is whether ipTM's argmax pathology is specific to
# the within-seed axis, and that comparison survives the across arm being the looser one.
rng = np.random.default_rng(20261205)
rows = []
for iface, g in d.groupby("interface"):
    seeds = np.sort(g.seed.unique())[:N]
    g = g[g.seed.isin(seeds)].sort_values(["seed", "pose"])
    q = g.dockq.to_numpy().reshape(N, N)
    draws = rng.integers(N, size=(N, N))                # one pose per seed, N repeats
    for col, label in [("iptm", "ipTM"), ("deeprank_dockq", "DeepRank-Ab")]:
        sc = g[col].to_numpy().reshape(N, N)
        pick = q[np.arange(N), sc.argmax(axis=1)]
        rows.append((iface, label, "within seed", (pick - q.mean(axis=1)).mean(),
                     (q.max(axis=1) - q.mean(axis=1)).mean()))
        qa = np.take_along_axis(q, draws, axis=1)[:, 0].reshape(1, N)
        sa = np.take_along_axis(sc, draws, axis=1)[:, 0].reshape(1, N)
        pa = qa[0, sa[0].argmax()]
        rows.append((iface, label, "across seeds", pa - qa.mean(),
                     qa.max() - qa.mean()))

r = pd.DataFrame(rows, columns=["interface", "selector", "axis", "net", "oracle"])
r.to_csv(HERE / "within_seed_anti_selection.csv", index=False)
print(f"{r.interface.nunique()} interfaces, "
      f"{len({i.split('_')[0] for i in r.interface.unique()})} structures\n")
for (label, axis), g in r.groupby(["selector", "axis"]):
    wins, losses = g.net[g.net > 0].sum(), -g.net[g.net < 0].sum()
    print(f"{label:12s} {axis:13s} net {g.net.mean():+.4f}  of oracle {g.oracle.mean():+.4f} "
          f"= {g.net.mean()/g.oracle.mean():5.1%} captured | "
          f"wins {wins:6.2f} losses {losses:5.2f} give-back {losses/wins:5.1%} | "
          f"loses on {(g.net < 0).mean():5.1%} of interfaces")
