"""Analysis 2: train vs validation at MATCHED candidate budgets (k seeds x 30 poses)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, pearsonr
import common as C

BUDGETS = [1, 2, 3]
DRAWS = 5


def subset_seeds(frame, k, draw):
    """Reproducible per-interface seed subset. Identical across checkpoints and scorers
    because the RNG is keyed only on (structure, interface, k, draw) -- never on epoch."""
    keep = []
    for (st, iface), g in frame.groupby(["structure", "interface"], sort=False):
        seeds = np.sort(g.seed.unique())
        if len(seeds) < k:
            continue
        rng = np.random.default_rng(abs(hash((st, iface, k, draw))) % (2**32))
        pick = rng.choice(seeds, size=k, replace=False)
        keep.append(g[g.seed.isin(pick)])
    return pd.concat(keep, ignore_index=True) if keep else frame.iloc[:0]


def metrics(frame, score):
    rows = []
    for (st, iface), g in frame.groupby(["structure", "interface"], sort=False):
        p, y, dq = (g[score].to_numpy(float), g.dockq_percentile.to_numpy(float),
                    g.dockq.to_numpy(float))
        sp = spearmanr(p, y)[0] if p.std() > 1e-12 and y.std() > 1e-12 else np.nan
        pe = pearsonr(p, y)[0] if p.std() > 1e-12 and y.std() > 1e-12 else np.nan
        j = int(np.argmax(p))
        rows.append(dict(structure=st, interface=iface, n=len(p), spearman=sp, pearson=pe,
                         selected_dockq=dq[j], acc023=float(dq[j] > 0.23),
                         acc049=float(dq[j] > 0.49), oracle_dockq=float(dq.max()),
                         regret=float(dq.max() - dq[j]),
                         mse=float(np.mean((p - y) ** 2)) if score == "predicted" else np.nan,
                         mse_centred=(float(np.mean((p - p.mean() + y.mean() - y) ** 2))
                                      if score == "predicted" else np.nan)))
    d = pd.DataFrame(rows)
    out = {}
    for c in ("spearman", "pearson", "selected_dockq", "acc023", "acc049", "oracle_dockq",
              "regret", "mse", "mse_centred"):
        out[c] = float(d.groupby("structure")[c].mean().mean())
    out["interfaces"], out["complexes"] = len(d), d.structure.nunique()
    return out


def main():
    rows = []
    for split in ("train", "holdout"):
        for ep in C.epochs(split):
            d = C.load(split, ep)
            avail = d.groupby(["structure", "interface"]).seed.nunique()
            for k in BUDGETS + ["all"]:
                if k == "all":
                    subs = [d]
                else:
                    subs = [subset_seeds(d, k, i) for i in range(DRAWS)]
                for scorer in ("predicted", "shipped"):
                    acc = [metrics(s, scorer) for s in subs if len(s)]
                    if not acc:
                        continue
                    m = {kk: float(np.mean([a[kk] for a in acc])) for kk in acc[0]}
                    rows.append(dict(split=split, epoch=ep, budget=str(k), scorer=scorer,
                                     draws=len(acc), seeds_available=float(avail.mean()),
                                     coverage=float((avail >= (k if k != "all" else 1)).mean()), **m))
            print(f"    {split} ep{ep} done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv("tables/a2_budgets.csv", index=False)
    print(f"  wrote tables/a2_budgets.csv ({len(R)} rows)")


if __name__ == "__main__":
    main()
