"""Analysis 1: prediction calibration and an exact three-term MSE decomposition."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
import common as C

def per_interface(frame):
    """Exact decomposition per interface: MSE = offset^2 + (dsd)^2 + 2*sp*sy*(1-r).

    Population standard deviations make the identity exact. A constant prediction has
    undefined Pearson r; its correlation term is then 2*sp*sy = 0, so r is set to 1.0
    and the whole error lands in the offset and amplitude terms, which is correct.
    """
    rows = []
    for (st, iface), g in frame.groupby(["structure", "interface"], sort=False):
        p, y = g.predicted.to_numpy(float), g.dockq_percentile.to_numpy(float)
        n = len(p)
        mp, my = p.mean(), y.mean()
        sp, sy = p.std(ddof=0), y.std(ddof=0)
        if sp <= 1e-12 or sy <= 1e-12:
            r = 1.0
            rho = np.nan
        else:
            r = float(pearsonr(p, y)[0])
            rho = float(spearmanr(p, y)[0])
        mse = float(np.mean((p - y) ** 2))
        offset, amp, corr = (mp - my) ** 2, (sp - sy) ** 2, 2 * sp * sy * (1 - r)
        rows.append(dict(structure=st, interface=iface, n=n, mean_pred=mp, mean_true=my,
                         std_pred=sp, std_true=sy, pearson=r, spearman=rho, mse=mse,
                         const_mse=float(np.mean((my - y) ** 2)) + 0.0,
                         baseline_half=float(np.mean((0.5 - y) ** 2)),
                         offset_term=offset, amplitude_term=amp, correlation_term=corr,
                         residual=mse - (offset + amp + corr)))
    return pd.DataFrame(rows)


def corrected(frame):
    """MSE under four prediction transforms. Three are target-aware ORACLES, not deployable."""
    out = {}
    p, y = frame.predicted.to_numpy(float), frame.dockq_percentile.to_numpy(float)
    out["raw"] = float(np.mean((p - y) ** 2))
    # deployable: centre predictions on 0.5 with no target knowledge
    out["centre_at_half"] = float(np.mean((p - p.mean() + 0.5 - y) ** 2))
    # oracle: shift to the evaluated pool's actual target mean
    out["global_mean_corrected"] = float(np.mean((p - p.mean() + y.mean() - y) ** 2))
    g = frame.groupby(["structure", "interface"], sort=False)
    pi, yi = [], []
    aff = []
    for _, h in g:
        a, b = h.predicted.to_numpy(float), h.dockq_percentile.to_numpy(float)
        pi.append(a - a.mean() + b.mean()); yi.append(b)
        sa = a.std(ddof=0)
        if sa <= 1e-12:
            slope = 0.0
        else:
            slope = max(0.0, float(np.cov(a, b, ddof=0)[0, 1] / sa ** 2))  # nonnegative OLS
        aff.append((b.mean() + slope * (a - a.mean()) - b) ** 2)
    out["per_interface_mean_corrected"] = float(np.mean((np.concatenate(pi) - np.concatenate(yi)) ** 2))
    out["per_interface_affine"] = float(np.mean(np.concatenate(aff)))
    out["constant_half"] = float(np.mean((0.5 - y) ** 2))
    out["constant_pool_mean"] = float(np.mean((y.mean() - y) ** 2))
    return out


def main():
    iface_rows, summary = [], []
    for split in ("train", "holdout"):
        for ep in C.epochs(split):
            d = C.load(split, ep)
            pi = per_interface(d); pi["split"], pi["epoch"] = split, ep
            iface_rows.append(pi)
            cor = corrected(d)
            # complex-level aggregation of the decomposition, preserving convention
            agg = {k: float(pi.groupby("structure")[k].mean().mean())
                   for k in ("mse", "offset_term", "amplitude_term", "correlation_term",
                             "std_pred", "std_true", "mean_pred", "mean_true", "pearson")}
            summary.append(dict(split=split, epoch=ep, interfaces=len(pi),
                                poses=int(pi.n.sum()), **agg,
                                max_abs_residual=float(pi.residual.abs().max()), **cor))
            print(f"  {split:8s} ep{ep:<3d} mse {agg['mse']:.4f}  off {agg['offset_term']:.4f} "
                  f"amp {agg['amplitude_term']:.4f} cor {agg['correlation_term']:.4f} "
                  f"| sp {agg['std_pred']:.3f} sy {agg['std_true']:.3f} r {agg['pearson']:.3f}", flush=True)
    I = pd.concat(iface_rows, ignore_index=True); S = pd.DataFrame(summary)
    I.to_csv("tables/a1_per_interface.csv", index=False)
    S.to_csv("tables/a1_summary.csv", index=False)
    print(f"\n  exactness check: max |mse - (off+amp+cor)| = {I.residual.abs().max():.3e}")
    print(f"  wrote tables/a1_per_interface.csv ({len(I):,} rows) and tables/a1_summary.csv")


if __name__ == "__main__":
    main()
