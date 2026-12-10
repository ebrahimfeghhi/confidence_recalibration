"""Analysis 3: where in the ranking does the model help? Top-K metrics + paired bootstrap."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import common as C

KS = [1, 3, 5, 10, 20, 50]
BOOT = 2000
RNG = np.random.default_rng(20261208)


def per_interface_topk(frame, score):
    """For each interface and K: quality of the top-K by `score`."""
    rows = []
    for (st, iface), g in frame.groupby(["structure", "interface"], sort=False):
        p = g[score].to_numpy(float); dq = g.dockq.to_numpy(float)
        pct = g.dockq_percentile.to_numpy(float)
        order = np.argsort(-p, kind="stable")
        best = dq.max()
        r = dict(structure=st, interface=iface, n=len(p), oracle=best)
        for k in KS:
            kk = min(k, len(p))
            top = order[:kk]
            r[f"best_at{k}"] = float(dq[top].max())
            r[f"acc023_at{k}"] = float((dq[top] > 0.23).any())
            r[f"acc049_at{k}"] = float((dq[top] > 0.49).any())
            r[f"mean_at{k}"] = float(dq[top].mean())
            r[f"regret_at{k}"] = float(best - dq[top].max())
            r[f"pct_at{k}"] = float(pct[top].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def complex_mean(d, col):
    return d.groupby("structure")[col].mean()


def paired_bootstrap(a, b, col):
    """Paired over COMPLEXES, preserving interface-within-complex averaging."""
    ca, cb = complex_mean(a, col), complex_mean(b, col)
    common_idx = ca.index.intersection(cb.index)
    diff = (ca[common_idx] - cb[common_idx]).to_numpy(float)
    n = len(diff)
    draws = RNG.integers(0, n, size=(BOOT, n))
    boots = diff[draws].mean(axis=1)
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    rows, bootrows = [], []
    for split in ("train", "holdout"):
        for ep in C.epochs(split):
            d = C.load(split, ep)
            tk = {s: per_interface_topk(d, s) for s in ("predicted", "shipped")}
            for s in ("predicted", "shipped"):
                t = tk[s]
                base = dict(split=split, epoch=ep, scorer=s, interfaces=len(t),
                            complexes=t.structure.nunique(),
                            oracle=float(complex_mean(t, "oracle").mean()))
                for k in KS:
                    rows.append(dict(**base, K=k,
                        **{m: float(complex_mean(t, f"{m}_at{k}").mean())
                           for m in ("best", "acc023", "acc049", "mean", "regret", "pct")}))
            for k in KS:
                for m in ("best", "acc023", "acc049", "regret"):
                    mu, lo, hi = paired_bootstrap(tk["predicted"], tk["shipped"], f"{m}_at{k}")
                    bootrows.append(dict(split=split, epoch=ep, K=k, metric=m,
                                         diff=mu, ci_lo=lo, ci_hi=hi,
                                         significant=bool(lo > 0 or hi < 0)))
            print(f"    {split} ep{ep} done", flush=True)
    pd.DataFrame(rows).to_csv("tables/a3_topk.csv", index=False)
    pd.DataFrame(bootrows).to_csv("tables/a3_bootstrap.csv", index=False)
    print("  wrote tables/a3_topk.csv and tables/a3_bootstrap.csv")


if __name__ == "__main__":
    main()
