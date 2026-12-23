"""Do neighbouring distance bins map to nearly the same vector in the injection layer?

THE HYPOTHESIS THIS TESTS. The injection is z_pair += linear_no_bias_d(one_hot(d)) +
linear_no_bias_d_wo_onehot(d). one_hot puts a pair in EXACTLY ONE bin, so the first term is a
single column of that layer's weight: bin b contributes W[:, b]. If adjacent columns are nearly
identical, then two sibling poses whose residue pair differs by a bin or two inject almost the
same vector, while poses that differ grossly inject a very different one. That would explain the
measured 93.9% loss of sibling share at P1 (median 0.783 -> 0.047) WITHOUT any of it being the
binning's fault -- the PD/PH points already showed the encoding preserves the differences
(PH > PD on 41 of 50 interfaces).

WEIGHTS ONLY. No forward pass, no pose, no GPU: the question is a property of the layer.

THE BASELINE IS THE POINT. "Adjacent columns are similar" means nothing on its own, because in a
c_z-dimensional space with 39 columns any two might be similar. So adjacent pairs are compared
against ALL non-adjacent pairs of the same matrix. If adjacency is not special, the hypothesis is
wrong and the layer treats a one-bin move like any other move.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/ebrahim/Protenix")
sys.path.insert(0, os.path.join(ROOT, "phases"))
sys.path.insert(0, os.path.join(ROOT, "run_logging"))
os.environ.setdefault("LAYERNORM_TYPE", "openfold")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", default="/home/ebrahim/checkpoint")
    ap.add_argument("--model-name", default="protenix-v2")
    ap.add_argument("--out-csv", default=f"{ROOT}/analysis/layer_sibling_share/"
                                         f"injection_bin_geometry.csv")
    ap.add_argument("--out-png", default=f"{ROOT}/figures/injection_bin_geometry.png")
    a = ap.parse_args()

    import numpy as np
    import torch
    import phase_j_rescore_cache as RC

    model, _ = RC.build_model(a.ckpt_dir, a.model_name, "cpu")
    ch = model.confidence_head
    W = ch.linear_no_bias_d.weight.detach().cpu().float().numpy()      # [c_z, num_bins]
    Wr = ch.linear_no_bias_d_wo_onehot.weight.detach().cpu().float().numpy()   # [c_z, 1]
    lower = ch.lower_bins.detach().cpu().float().numpy()
    cz, nb = W.shape
    if nb != len(lower):
        raise SystemExit(f"STOP: weight has {nb} input(s) but there are {len(lower)} bins; the "
                         f"columns cannot be bins")
    print(f"linear_no_bias_d weight: c_z={cz}, bins={nb}, "
          f"{lower[0]:.2f} to {lower[-1]:.2f} A step {lower[1] - lower[0]:.2f}")

    n = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)
    cos = n.T @ n                                                       # [nb, nb]
    iu = np.triu_indices(nb, k=1)
    sep = (iu[1] - iu[0])
    adj = cos[iu][sep == 1]
    non = cos[iu][sep > 1]
    norms = np.linalg.norm(W, axis=0)
    step = np.linalg.norm(W[:, 1:] - W[:, :-1], axis=0)
    rel = step / (0.5 * (norms[1:] + norms[:-1]))

    print(f"\ncosine between bin vectors")
    print(f"  ADJACENT bins (one bin apart, n={len(adj)}): "
          f"median {np.median(adj):+.4f}  mean {adj.mean():+.4f}  "
          f"range {adj.min():+.4f} to {adj.max():+.4f}")
    print(f"  NON-adjacent pairs            (n={len(non)}): "
          f"median {np.median(non):+.4f}  mean {non.mean():+.4f}  "
          f"range {non.min():+.4f} to {non.max():+.4f}")
    print(f"\nstep size between neighbouring bins, relative to a bin vector's own norm")
    print(f"  median {np.median(rel):.4f}   min {rel.min():.4f}   max {rel.max():.4f}")
    print(f"  (a value near 0 means a one-bin move barely changes the injected vector; "
          f"near sqrt(2)={2 ** 0.5:.3f} means the two are orthogonal and unrelated)")
    print(f"\nbin vector norms: median {np.median(norms):.4f}  "
          f"min {norms.min():.4f}  max {norms.max():.4f}")
    print(f"raw-distance term: ||W_raw|| = {np.linalg.norm(Wr):.6f} per angstrom, so a 2 A "
          f"sibling difference injects {2 * np.linalg.norm(Wr):.4f} "
          f"against a typical bin vector of {np.median(norms):.4f}")

    rows = []
    for b in range(nb):
        rows.append(dict(bin_index=b, lower_edge=f"{lower[b]:.4f}",
                         vector_norm=f"{norms[b]:.6f}",
                         cos_to_next=f"{cos[b, b + 1]:.6f}" if b + 1 < nb else "",
                         step_to_next=f"{step[b]:.6f}" if b + 1 < nb else "",
                         rel_step_to_next=f"{rel[b]:.6f}" if b + 1 < nb else ""))
    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n-> {a.out_csv}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    DARK, LIGHT = "#3B2E5A", "#8FC2E3"
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.2))
    ax[0].plot(lower[:-1], cos[np.arange(nb - 1), np.arange(1, nb)], "o-", color=DARK, ms=3,
               lw=1.3, label="adjacent bins")
    ax[0].axhline(float(np.median(non)), color=LIGHT, lw=2,
                  label=f"median non-adjacent ({np.median(non):+.2f})")
    ax[0].set_xlabel("bin lower edge (A)")
    ax[0].set_ylabel("cosine with the next bin")
    ax[0].set_title("Do neighbouring bins share a direction?", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False)
    ax[1].plot(lower[:-1], rel, "o-", color=DARK, ms=3, lw=1.3)
    ax[1].axhline(2 ** 0.5, color=LIGHT, lw=2, label="orthogonal (unrelated)")
    ax[1].set_xlabel("bin lower edge (A)")
    ax[1].set_ylabel("step / bin norm")
    ax[1].set_title("How far is one bin's move?", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out_png), exist_ok=True)
    fig.savefig(a.out_png, dpi=200)
    print(f"-> {a.out_png}")


if __name__ == "__main__":
    main()
