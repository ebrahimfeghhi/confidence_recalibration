#!/usr/bin/env python
"""Per-batch gradient parity, with the median that becomes lambda_parity.

WHAT IS PLOTTED. One point per optimiser batch: ||g_std|| / ||g_ctr||, the ratio of the standard PAE
term's gradient norm to the centred term's, both taken from the SAME forward graphs and both
reduced before any clip. The horizontal line is the median over batches, which IS the lambda the
design says to use -- set lambda there and the two terms enter the update with equal gradient norm.

LOG Y, BECAUSE THE QUANTITY IS A RATIO. The values span two orders of magnitude and a ratio of 1/10
is as far from parity as 10 is; on a linear axis the sub-1 half of that range is squashed into a
sliver and the spread looks smaller than it is. The line at 1.0 is drawn for the same reason: it
marks where the two gradients would be equal, so the distance from it is the thing to read.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PURPLE, BLUE = "#3B2E5A", "#8FC2E3"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=os.path.join(HERE, "analysis/centred_parity/parity_full.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "figures/parity_probe.png"))
    ap.add_argument("--total", type=int, default=688, help="batches in a full epoch, for the title")
    a = ap.parse_args()

    d = pd.read_csv(a.csv)
    ok = d[(d.g_ctr > 0) & (d.g_std > 0) & np.isfinite(d.parity)].reset_index(drop=True)
    v = ok.parity.to_numpy(float)
    med = float(np.median(v))
    q1, q3 = float(np.percentile(v, 25)), float(np.percentile(v, 75))

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.5, 7.6), sharex=True,
                                 layout="constrained",
                                 gridspec_kw=dict(height_ratios=[1.0, 0.78]))
    ax.axhspan(q1, q3, color=BLUE, alpha=0.30, zorder=1,
               label=f"IQR  {q1:.3f} – {q3:.3f}")
    ax.axhline(1.0, color="0.55", lw=1.0, ls=(0, (4, 3)), zorder=2)
    ax.text(len(v) * 0.995, 1.0, "  equal gradient norms", va="center", ha="right",
            fontsize=8.5, color="0.4")
    ax.scatter(np.arange(1, len(v) + 1), v, s=26, color=BLUE, edgecolor=PURPLE,
               linewidth=0.6, zorder=3, label=f"one optimiser batch  (n={len(v)})")
    ax.axhline(med, color=PURPLE, lw=2.2, zorder=4,
               label=f"median = $\\lambda_{{parity}}$ = {med:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("optimiser batch")
    ax.set_ylabel(r"$\|g_{\mathrm{std}}\| \; / \; \|g_{\mathrm{ctr}}\|$")
    ax.set_title(f"Gradient parity of the standard and centred PAE terms\n"
                 f"{len(v)} of {a.total} batches in the epoch; K=8 siblings, 8 blueprints "
                 f"(64 poses) per batch; no optimiser step",
                 fontsize=10.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)

    # PANEL B: THE ANGLE, WHICH IS A DIFFERENT QUESTION FROM THE SIZE. Panel A says how big the
    # centred gradient is; this says whether it points anywhere new. A cosine near 0 means the term
    # is nearly orthogonal to the cross-entropy's gradient -- it supplies a direction the standard
    # loss is not already moving in, which is the case for the term existing at all. A cosine near 1
    # would mean it mostly rescales what is already there, and lambda would be a learning-rate knob
    # wearing another name. LINEAR AXIS HERE, unlike panel A: this is a correlation on [-1, 1], not
    # a ratio, and 0 is its natural centre rather than 1.
    c = ok.cosine.to_numpy(float)
    c = np.where(np.isfinite(c), c, np.nan)
    cmed = float(np.nanmedian(c))
    cq1, cq3 = float(np.nanpercentile(c, 25)), float(np.nanpercentile(c, 75))
    bx.axhspan(cq1, cq3, color=BLUE, alpha=0.30, zorder=1, label=f"IQR  {cq1:+.3f} – {cq3:+.3f}")
    bx.axhline(0.0, color="0.55", lw=1.0, ls=(0, (4, 3)), zorder=2)
    bx.text(len(v) * 0.995, 0.0, "  orthogonal", va="bottom", ha="right", fontsize=8.5,
            color="0.4")
    bx.scatter(np.arange(1, len(c) + 1), c, s=26, color=BLUE, edgecolor=PURPLE,
               linewidth=0.6, zorder=3)
    bx.axhline(cmed, color=PURPLE, lw=2.2, zorder=4, label=f"median = {cmed:+.3f}")
    bx.set_xlabel("optimiser batch")
    bx.set_ylabel(r"$\cos(g_{\mathrm{std}},\, g_{\mathrm{ctr}})$")
    bx.set_title("Angle between the two gradients: does the centred term point anywhere new?",
                 fontsize=10, loc="left")
    bx.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    for _a in (ax, bx):
        for _s in ("top", "right"):
            _a.spines[_s].set_visible(False)
        _a.grid(axis="y", color="0.9", lw=0.7)
        _a.set_axisbelow(True)
    fig.savefig(a.out, dpi=170)
    print(f"  batches {len(v)}; median {med:.6f}; IQR {q1:.4f}-{q3:.4f}; "
          f"min {v.min():.4f}; max {v.max():.4f}")
    print(f"  below 1.0 (centred term larger): {int((v < 1).sum())}/{len(v)}")
    print(f"  cosine: median {cmed:+.4f}  IQR {cq1:+.4f}-{cq3:+.4f}  "
          f"min {np.nanmin(c):+.4f}  max {np.nanmax(c):+.4f}")
    print(f"  cosine > 0 in {int(np.nansum(c > 0))}/{int(np.isfinite(c).sum())} batch(es); "
          f"|cosine| < 0.3 in {int(np.nansum(np.abs(c) < 0.3))}")
    print(f"  -> {a.out}")


if __name__ == "__main__":
    main()
