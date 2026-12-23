"""Reproduce Figure 4 from the accompanying per-pose SAbDab2 input table."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oracle_agreement_curves import draw_curves

HERE = Path(__file__).resolve().parent


def main():
    data = pd.read_csv(HERE / "figure3_input.csv.gz", float_precision="round_trip")
    if data.duplicated(["site", "seed", "sample"]).any():
        raise ValueError("Repeated pose for an interface")
    size = data.groupby("site").site.transform("size")
    assert (size > 1).all() and np.isfinite(data[["dockq", "iptm", "loss"]]).all().all()
    for raw, col, ascending in [("dockq", "dockq_pct", True), ("loss", "agreement_pct", False),
                                 ("iptm", "iptm_pct", True)]:
        rank = data.groupby("site")[raw].rank(ascending=ascending, method="average")
        percentile = (rank - 1) * 100 / (size - 1)
        np.testing.assert_allclose(percentile, data[col])
    X = np.column_stack([np.ones(len(data)), data.dockq_pct - 50, data.agreement_pct - 50])
    y = data.iptm_pct.to_numpy()
    weights = 1 / size.to_numpy()
    def fit(x):
        w = np.sqrt(weights)
        coef = np.linalg.lstsq(w[:, None] * x, w * y, rcond=None)[0]
        r2 = 1 - np.sum(weights*(y-x@coef)**2)/np.sum(weights*(y-np.average(y,weights=weights))**2)
        return coef, r2
    beta, r2 = fit(X)
    _, r2_quality = fit(X[:, :2])
    print(f"rows={len(data)}, sites={data.site.nunique()}, structures={data.pdb.nunique()}")
    print(f"intercept, DockQ, agreement: {beta}; R2: {r2_quality:.7f} -> {r2:.7f}")
    # The original fit reported sandwich intervals clustered by PDB structure.
    terms = pd.read_csv(HERE / "figure3_coefficients.csv").set_index("term")
    terms = terms.loc[["DockQ_percentile", "agreement_percentile"]]
    np.testing.assert_allclose(beta[1:], terms.estimate)
    estimates = terms[["estimate", "cluster_95_low", "cluster_95_high"]] * 10

    fig = plt.figure(figsize=(8.25, 5.9))
    left = fig.add_axes([.094, .552, .375, .275])
    right = fig.add_axes([.602, .552, .375, .275])
    curves = pd.read_csv(HERE / "oracle_agreement_curves.csv")
    draw_curves(curves, [left, right])
    fig.text(.018, .957, "A", fontsize=16, weight="bold")
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=2,
               bbox_to_anchor=(.5,.998), frameon=False)
    fig.text(.018, .382, "B", fontsize=16, weight="bold")
    fig.text(.081, .382, "Association with ipTM percentile", fontsize=12, weight="bold")
    ax = fig.add_axes([.261, .134, .699, .223])
    ax.axvline(0, color="#586975", linewidth=1)
    for y, (_, row) in zip([1, 0], estimates.iterrows()):
        estimate, lower, upper = row
        ax.errorbar(estimate, y, xerr=[[estimate-lower], [upper-estimate]],
                    fmt="o", markersize=8, color="#126b67", elinewidth=2, capsize=5)
        ax.text(estimate, y+.17, f"+{estimate:.2f}", ha="center", va="bottom",
                color="#164d4c", fontsize=10)
    ax.set(xlim=(-.2,4.5), ylim=(-.5,1.55), xticks=range(5),
           yticks=[1,0], yticklabels=["DockQ", "Trunk–pose agreement"],
           xlabel="Predicted change in ipTM percentile points\nfor a 10-point increase in predictor percentile")
    ax.tick_params(length=0, pad=6)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#8998a2")
    ax.grid(axis="x", color="#e2e7eb", lw=.7)
    ax.set_axisbelow(True)
    fig.savefig(HERE/"figure4.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
