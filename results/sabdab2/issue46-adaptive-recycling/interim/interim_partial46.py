import glob, os, collections, pandas as pd
R = ("/home/ebrahim/confidence_recalibration/extra_training/SAbDab2_v0.3.0/"
     "fold_preflight/training_ready/issue46-adaptive")
files = sorted(glob.glob(f"{R}/scores/*/interface_scores.csv"))
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df = df[df.status == "scored"]
print(f"  adaptive: {len(files)} seed receipts, {len(df):,} scored interface rows")
print(f"  seeds per input: {df.groupby('input_id').seed.nunique().value_counts().to_dict()}")

# keep only inputs with all 5 seeds, so both arms select from a full 25-pose pool
full = df.groupby("input_id").seed.nunique()
full = set(full[full == 5].index)
d = df[df.input_id.isin(full)].copy()
print(f"  inputs with all 5 seeds: {len(full)}")

# pose = (input, seed, sample_id). Score a pose by mean DockQ over its interfaces.
pose = (d.groupby(["input_id", "split", "seed", "sample_id"])
          .agg(dockq=("dockq", "mean"), giptm=("global_iptm", "max")).reset_index())
npose = pose.groupby("input_id").size()
print(f"  poses per input: {npose.value_counts().to_dict()}")
pose = pose[pose.input_id.isin(npose[npose == 25].index)]

# top-1 by global iPTM across the 25 poses, one winner per input
win = pose.loc[pose.groupby("input_id").giptm.idxmax()]
adaptive = win.set_index("input_id").dockq

base = pd.read_csv(f"{R}/cached_baseline_per_input.csv").set_index("input_id")
common = adaptive.index.intersection(base.index)
a = adaptive.loc[common]
b = base.loc[common, "mean_top1_dockq"]
sp = win.set_index("input_id").loc[common, "split"]

print(f"\n  MATCHED on {len(common)} inputs (of 304 in round 1)")
print(f"    {'split':8s} {'n':>4s} {'fixed-10':>9s} {'adaptive':>9s} {'diff':>8s}")
for name, m in (("pooled", pd.Series(True, index=common)), ("train", sp=="train"), ("val", sp=="val")):
    if m.sum() == 0: continue
    print(f"    {name:8s} {int(m.sum()):4d} {b[m].mean():9.4f} {a[m].mean():9.4f} {a[m].mean()-b[m].mean():+8.4f}")

diff = (a - b)
print(f"\n  paired difference: mean {diff.mean():+.4f}, median {diff.median():+.4f}")
print(f"    adaptive better on {(diff>0).sum()}, worse on {(diff<0).sum()}, tied on {(diff==0).sum()}")
for thr in (0.23, 0.49, 0.80):
    print(f"    frac >= {thr}: fixed-10 {(b>=thr).mean():.4f}  adaptive {(a>=thr).mean():.4f}  "
          f"diff {(a>=thr).mean()-(b>=thr).mean():+.4f}")

import numpy as np
rng = np.random.default_rng(0)
v = diff.values
boot = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"\n  paired bootstrap (10,000 resamples over inputs):")
print(f"    mean diff {v.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
print(f"    CI {'EXCLUDES' if (lo>0 or hi<0) else 'INCLUDES'} zero")
# depth, for the cost side
import json, glob as g
dep = [json.load(open(f))["depth"] for f in g.glob(f"{R}/final/*/complete.json")]
print(f"\n  stop depth over {len(dep)} seeds: mean {np.mean(dep):.2f}, median {np.median(dep):.0f}, "
      f"vs fixed 10  ->  {100*(1-np.mean(dep)/10):.0f}% fewer trunk passes")

# --- published tables ---
import os
OUT = os.path.dirname(os.path.abspath(__file__))
out = pd.DataFrame({"input_id": common, "split": sp.loc[common].values,
                    "fixed10_top1_dockq": b.values, "adaptive_top1_dockq": a.values,
                    "diff": (a - b).values})
out.to_csv(f"{OUT}/interim_per_input.csv", index=False)
summ = []
for name, m in (("pooled", pd.Series(True, index=common)), ("train", sp == "train"), ("val", sp == "val")):
    if m.sum() == 0: continue
    summ.append({"split": name, "n_inputs": int(m.sum()),
                 "fixed10_mean_top1_dockq": b[m].mean(), "adaptive_mean_top1_dockq": a[m].mean(),
                 "paired_diff": a[m].mean() - b[m].mean()})
pd.DataFrame(summ).to_csv(f"{OUT}/interim_summary.csv", index=False)
pd.DataFrame([{"depth": k, "seeds": v} for k, v in sorted(collections.Counter(dep).items())]
             ).to_csv(f"{OUT}/interim_stop_depth.csv", index=False)
print(f"  wrote tables to {OUT}")
