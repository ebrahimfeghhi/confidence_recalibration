"""Figures for the DockQ-percentile diagnostics. Palette: dark purple + light blue only."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

P, B, G = C.PURPLE, C.BLUE, C.GREY
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def fig_a1_stack():
    S = pd.read_csv("tables/a1_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, split, title in zip(axes, ("train", "holdout"), ("Train", "Validation")):
        d = S[S.split == split].sort_values("epoch")
        e = d.epoch.to_numpy()
        ax.bar(e, d.offset_term, color=P, label="offset $(\\bar p-\\bar y)^2$", width=.7)
        ax.bar(e, d.amplitude_term, bottom=d.offset_term, color=B,
               label="amplitude $(\\sigma_p-\\sigma_y)^2$", width=.7)
        ax.bar(e, d.correlation_term, bottom=d.offset_term + d.amplitude_term,
               color=G, label="correlation $2\\sigma_p\\sigma_y(1-r)$", width=.7)
        ax.axhline(d.constant_half.iloc[0], color="k", ls="--", lw=1,
                   label="constant-0.5 baseline")
        ax.set_title(f"{title}: MSE decomposition", fontsize=10)
        ax.set_xlabel("full epoch")
    axes[0].set_ylabel("MSE contribution")
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout(); fig.savefig("figures/a1_mse_decomposition.png"); plt.close(fig)


def fig_a1_corrected():
    S = pd.read_csv("tables/a1_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, split, title in zip(axes, ("train", "holdout"), ("Train", "Validation")):
        d = S[S.split == split].sort_values("epoch")
        ax.plot(d.epoch, d.raw, "-o", color=P, ms=4, label="raw predictions")
        ax.plot(d.epoch, d.centre_at_half, "-s", color=B, ms=4,
                label="centred at 0.5 (deployable)")
        ax.plot(d.epoch, d.per_interface_mean_corrected, "--^", color=P, ms=4, alpha=.6,
                label="per-interface mean removed (oracle)")
        ax.plot(d.epoch, d.per_interface_affine, "--v", color=B, ms=4, alpha=.6,
                label="per-interface affine (oracle)")
        ax.axhline(d.constant_half.iloc[0], color="k", ls=":", lw=1.2, label="constant-0.5")
        ax.set_title(f"{title}: MSE under corrections", fontsize=10); ax.set_xlabel("full epoch")
    axes[0].set_ylabel("MSE")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig("figures/a1_corrected_mse.png"); plt.close(fig)


def fig_a1_dists():
    I = pd.read_csv("tables/a1_per_interface.csv")
    ep = I.epoch.max()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col, lab in zip(axes, ("mean_pred", "std_pred"),
                            ("per-interface mean prediction", "per-interface std of prediction")):
        for split, c, nm in (("train", P, "train"), ("holdout", B, "validation")):
            v = I[(I.split == split) & (I.epoch == ep)][col].dropna()
            ax.hist(v, bins=40, alpha=.65, color=c, label=nm)
        t = I[(I.split == "holdout") & (I.epoch == ep)]
        ref = 0.5 if col == "mean_pred" else t.std_true.mean()
        ax.axvline(ref, color="k", ls="--", lw=1,
                   label="target mean 0.5" if col == "mean_pred" else f"target std {ref:.3f}")
        ax.set_xlabel(lab); ax.set_ylabel("interfaces"); ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"Prediction calibration per interface, full epoch {ep}", fontsize=10)
    fig.tight_layout(); fig.savefig("figures/a1_distributions.png"); plt.close(fig)


def fig_a1b_levels():
    R = pd.read_csv("tables/a1b_seed_offsets.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for split, c, nm in (("train", P, "train"), ("holdout", B, "validation")):
        d = R[R.split == split].sort_values("epoch")
        ax.plot(d.epoch, d.ss_seed_pct, "-o", color=c, ms=4, label=f"{nm}: between seeds")
        ax.plot(d.epoch, d.ss_interface_pct, "--s", color=c, ms=4, alpha=.55,
                label=f"{nm}: between interfaces")
    ax.set_xlabel("full epoch"); ax.set_ylabel("% of prediction-error variance")
    ax.set_title("Where the prediction error lives", fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    d = R[R.split == "holdout"].sort_values("epoch")
    ax.plot(d.epoch, d.mse_raw, "-o", color=P, ms=4, label="raw")
    ax.plot(d.epoch, d.mse_iface_centred, "-s", color=B, ms=4, label="per-interface centred")
    ax.plot(d.epoch, d.mse_seed_centred, "-^", color=G, ms=4, label="per-SEED centred")
    S = pd.read_csv("tables/a1_summary.csv")
    ax.axhline(S[S.split == "holdout"].constant_half.iloc[0], color="k", ls=":", lw=1.2,
               label="constant-0.5")
    ax.set_xlabel("full epoch"); ax.set_ylabel("validation MSE")
    ax.set_title("Removing per-seed offsets (oracle)", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); fig.savefig("figures/a1b_error_levels.png"); plt.close(fig)


def fig_a2():
    if not os.path.exists("tables/a2_budgets.csv"):
        return
    R = pd.read_csv("tables/a2_budgets.csv")
    for metric, fname, ylab in (("spearman", "a2_spearman", "within-interface Spearman"),
                                ("selected_dockq", "a2_selected", "mean selected DockQ")):
        budgets = [b for b in ("1", "2", "3", "all") if b in set(R.budget)]
        fig, axes = plt.subplots(1, len(budgets), figsize=(3.1 * len(budgets), 3.3), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, b in zip(axes, budgets):
            for split, c, nm in (("train", P, "train"), ("holdout", B, "validation")):
                d = R[(R.budget == b) & (R.split == split) & (R.scorer == "predicted")].sort_values("epoch")
                ax.plot(d.epoch, d[metric], "-o", color=c, ms=3.5, label=f"{nm} (tuned)")
                s = R[(R.budget == b) & (R.split == split) & (R.scorer == "shipped")].sort_values("epoch")
                if len(s):
                    ax.axhline(s[metric].mean(), color=c, ls=":", lw=1.2, label=f"{nm} ipTM")
            ax.set_title(f"budget: {b} seed(s)" if b != "all" else "all evaluated", fontsize=9)
            ax.set_xlabel("full epoch")
        axes[0].set_ylabel(ylab); axes[0].legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(f"figures/{fname}.png"); plt.close(fig)


def fig_a3():
    if not os.path.exists("tables/a3_topk.csv"):
        return
    T = pd.read_csv("tables/a3_topk.csv"); Bt = pd.read_csv("tables/a3_bootstrap.csv")
    ep = T[T.split == "holdout"].epoch.max()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, m, lab in zip(axes[:2], ("best", "acc023"),
                          ("best DockQ in top K", "fraction with an acceptable pose in top K")):
        for s, c, nm in (("predicted", P, "fine-tuned"), ("shipped", B, "shipped ipTM")):
            d = T[(T.split == "holdout") & (T.epoch == ep) & (T.scorer == s)].sort_values("K")
            ax.plot(d.K, d[m], "-o", color=c, ms=4, label=nm)
        o = T[(T.split == "holdout") & (T.epoch == ep)].oracle.iloc[0]
        if m == "best":
            ax.axhline(o, color="k", ls="--", lw=1, label="oracle")
        ax.set_xscale("log"); ax.set_xticks([1, 3, 5, 10, 20, 50]); ax.set_xticklabels([1, 3, 5, 10, 20, 50])
        ax.set_xlabel("K"); ax.set_ylabel(lab); ax.legend(frameon=False, fontsize=7.5)
    ax = axes[2]
    d = Bt[(Bt.split == "holdout") & (Bt.epoch == ep) & (Bt.metric == "best")].sort_values("K")
    ax.errorbar(d.K, d["diff"], yerr=[d["diff"] - d.ci_lo, d.ci_hi - d["diff"]],
                fmt="o", color=P, capsize=3, ms=4)
    ax.axhline(0, color="k", lw=1)
    ax.set_xscale("log"); ax.set_xticks([1, 3, 5, 10, 20, 50]); ax.set_xticklabels([1, 3, 5, 10, 20, 50])
    ax.set_xlabel("K"); ax.set_ylabel("best DockQ: tuned - ipTM\n(95% paired CI)")
    fig.suptitle(f"Validation, full epoch {ep}", fontsize=10)
    fig.tight_layout(); fig.savefig("figures/a3_topk.png"); plt.close(fig)


def fig_a4():
    if not os.path.exists("tables/a4_blend.csv"):
        return
    A = pd.read_csv("tables/a4_blend.csv")
    ep = A[A.split == "holdout"].epoch.max()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, m, lab in zip(axes, ("spearman", "selected_dockq", "acc049"),
                          ("Spearman", "mean selected DockQ", "fraction > DockQ 0.49")):
        for split, c, nm in (("train", P, "train"), ("holdout", B, "validation")):
            d = A[(A.split == split) & (A.epoch == ep)].sort_values("alpha")
            if len(d):
                ax.plot(d.alpha, d[m], "-o", color=c, ms=3.5, label=nm)
        ax.set_xlabel(r"$\alpha$  (0 = ipTM only, 1 = tuned only)"); ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"Blending within-interface rank percentiles, full epoch {ep}", fontsize=10)
    fig.tight_layout(); fig.savefig("figures/a4_blend.png"); plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_a1_stack, fig_a1_corrected, fig_a1_dists, fig_a1b_levels, fig_a2, fig_a3, fig_a4):
        try:
            fn(); print(f"  {fn.__name__} ok", flush=True)
        except Exception as e:
            print(f"  {fn.__name__} FAILED: {e}", flush=True)
