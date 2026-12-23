"""Analysis 4: is the fine-tuned score complementary to shipped ipTM?"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import common as C

ALPHAS = np.round(np.arange(0, 1.0001, 0.1), 2)
# Normalisation: within-interface PERCENTILE RANK of each score. Rank-based, so it is
# invariant to each score's own scale and offset -- the thing Analysis 1 shows differs.
NORM = "within-interface percentile rank (average ranks, (r-1)/(n-1))"


def rank_pct(v):
    from scipy.stats import rankdata
    r = rankdata(v, method="average")
    return (r - 1) / (len(v) - 1) if len(v) > 1 else np.zeros(len(v))


def main():
    rows = []
    for split in ("train", "holdout"):
        for ep in C.epochs(split):
            d = C.load(split, ep)
            parts = []
            for _, g in d.groupby(["structure", "interface"], sort=False):
                h = g.copy()
                h["np_"] = rank_pct(g.predicted.to_numpy(float))
                h["ns_"] = rank_pct(g.shipped.to_numpy(float))
                parts.append(h)
            d = pd.concat(parts, ignore_index=True)
            for a in ALPHAS:
                d["comb"] = (1 - a) * d.ns_ + a * d.np_
                per = []
                for (st, iface), g in d.groupby(["structure", "interface"], sort=False):
                    c = g.comb.to_numpy(float); dq = g.dockq.to_numpy(float)
                    y = g.dockq_percentile.to_numpy(float)
                    j = int(np.argmax(c))
                    per.append(dict(structure=st, spearman=spearmanr(c, y)[0],
                                    selected_dockq=dq[j], acc023=float(dq[j] > 0.23),
                                    acc049=float(dq[j] > 0.49)))
                P = pd.DataFrame(per)
                rows.append(dict(split=split, epoch=ep, alpha=float(a), normalisation=NORM,
                    **{c: float(P.groupby("structure")[c].mean().mean())
                       for c in ("spearman", "selected_dockq", "acc023", "acc049")}))
            print(f"    {split} ep{ep} done", flush=True)
    pd.DataFrame(rows).to_csv("tables/a4_blend.csv", index=False)
    print("  wrote tables/a4_blend.csv")


if __name__ == "__main__":
    main()
