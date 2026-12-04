"""Does each physics feature track pose quality when only the trunk moves, or only the noise?

ONE FEATURE AT A TIME, NO MODEL. Every earlier attempt on this question fitted something --
a pooled ridge, a per-interface ridge -- and a fitted model's failure is ambiguous: it can mean
the signal is absent or that the fit was wrong. A per-feature rank correlation cannot be wrong
in that way. If a feature orders poses by quality, its Spearman with DockQ says so; if it does
not, no combination rule was going to rescue it on its own.

THE TWO CONDITIONS are matched in pool size and in interface, and differ in exactly one thing:
  TRUNK ONLY   one pinned pose index, swept over 15 seeds. The diffusion noise is byte-identical
               at every seed, so the trunk is the only thing that moves. Five such pools per
               interface, one per pinned index.
  NOISE ONLY   one seed, swept over its 15 poses. The trunk is shared, so the diffusion noise is
               the only thing that moves. Fifteen such pools, one per seed.
Before the pinned poses were featurised this comparison was impossible: the "trunk" arm had to
be faked with the free grid, where changing the seed changes the trunk AND the noise together.

THE JOIN IS PER POSE, NOT PER INTERFACE. AFilter is keyed by (pdb, antigen MODEL chain); an
interface's name carries REFERENCE chains. Matching the two namings directly is only correct
where they coincide, and it silently drops every interface where they differ -- the same bug
that was halving the DeepRank cohort. Worse for a multi-copy antigen: DockQ lays the model over
whichever copy fits a given pose best, so the right antigen row changes from pose to pose. The
DockQ tables carry the pair OST actually scored in `model_chains`, and that is the key used
here, one lookup per (interface, seed, sample).

WHAT IS NOT CONTROLLED, deliberately. The trunk arm spans more DockQ than the noise arm, and a
feature has more range to be right about there. This reports the raw correlations; matching the
spread is a separate question and mixing it in here would stop this being the simple measurement
it is meant to be.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

N = 15
PINNED_IDS = [200, 201, 202, 203, 204]
FREE_IDS = [*range(5), *range(100, 110)]


def antigen_per_pose(dockq_csvs, roles_csv):
    """(interface, seed, sample) -> the antigen MODEL chain OST used for that pose."""
    r = pd.read_csv(roles_csv, usecols=["pdb", "model_chain", "role"])
    ag = set(map(tuple, r[r.role.str.startswith("ag")][["pdb", "model_chain"]].to_numpy()))
    out = []
    for path in dockq_csvs:
        d = pd.read_csv(path, usecols=["iface", "seed", "sample", "dockq", "model_chains"])
        d = d.dropna(subset=["model_chains", "dockq"]).rename(columns={"iface": "interface"})
        pdb = d.interface.str.split("_").str[0]
        anti = [next((c for c in str(mc).split("+") if (p, c) in ag), None)
                for p, mc in zip(pdb, d.model_chains)]
        out.append(pd.DataFrame({"pdb": pdb.to_numpy(), "interface": d.interface.to_numpy(),
                                 "seed": d.seed.to_numpy(), "sample": d["sample"].to_numpy(),
                                 "dockq": d.dockq.to_numpy(), "antigen": anti}))
    d = pd.concat(out, ignore_index=True).dropna(subset=["antigen"])
    # DEDUPE ON THE POSE "sample". The DockQ tables overlap: dockq_components.csv carries samples
    # 0-4 AND 100-104 once its pass reaches them, and poses_extra/dockq_extra.csv carries
    # 100-104 too. Concatenating both silently doubles those rows, and a "pool of 15" sorted by
    # sample then reads 0-104 twice over and never sees 105-109 at all. Keeping the first row
    # per key makes the result independent of which files are passed.
    n = len(d)
    d = d.drop_duplicates(subset=["interface", "seed", "sample"])
    if len(d) < n:
        print(f"  dropped {n - len(d):,} duplicate pose row(s) from overlapping DockQ tables")
    return d


def spearman_rows(a, b):
    """Spearman per row of two [k, N] arrays; nan where either row is constant."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra = ra - ra.mean(axis=1, keepdims=True)
    rb = rb - rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(axis=1) * (rb ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (ra * rb).sum(axis=1) / den, np.nan)


def arm(frame, features, group_key, sweep_key, ids):
    """Mean Spearman(feature, DockQ) over pools formed by fixing group_key and sweeping ids."""
    rows = []
    for gval, g in frame.groupby(group_key, sort=True):
        g = g[g[sweep_key].isin(ids)]
        piv_q = g.pivot_table(index=group_key, columns=sweep_key, values="dockq")
        if g[sweep_key].nunique() != len(ids):
            continue
        q = g.sort_values(sweep_key).dockq.to_numpy()[None, :]
        if len(q[0]) != len(ids):
            continue
        x = g.sort_values(sweep_key)[features].to_numpy(float).T      # [feature, pose]
        rows.append(spearman_rows(x, np.repeat(q, len(features), axis=0)))
    return np.array(rows) if rows else None


def plot(out, n_iface, n_struct, stem):
    """Every feature, both arms, as |Spearman| and sorted by the trunk-only magnitude.

    MAGNITUDE, NOT SIGNED VALUE. The question is whether a feature carries ordering information
    on an axis, and a feature that points the other way still carries it. Two hydrogen-bond
    terms do flip sign between the arms, but both are weak in both arms (|rho| 0.12 and 0.09,
    neither clearing 0.15), so a signed plot invites reading a direction change into two
    correlations that are near zero either way.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from layout_check import assert_clean

    d = out.sort_values("abs_trunk")
    y = np.arange(len(d))
    fig = plt.figure(figsize=(9.5, 12))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.22, 7.0, 0.5])
    top.text(.012, .4, "Physics that tracks quality across trunks goes silent inside one",
             fontsize=13, fontweight="bold", ha="left", va="center")
    ax = mid.subplots()
    mid.subplots_adjust(left=.27, right=.97, top=.985, bottom=.055)

    ax.barh(y + .2, d.abs_trunk, height=.4, color="#4B2E83",
            label="Trunk only (15 seeds, noise pinned)")
    ax.barh(y - .2, d.abs_noise, height=.4, color="#5FA8DC",
            label="Noise only (15 poses, one seed)")
    ax.errorbar(d.abs_trunk, y + .2, xerr=1.96 * d.trunk_se, fmt="none", ecolor="#2c1a4d", lw=.8)
    ax.errorbar(d.abs_noise, y - .2, xerr=1.96 * d.noise_se, fmt="none", ecolor="#2f6f96", lw=.8)
    ax.axvline(.15, color="#999999", lw=.9, ls=":")
    ax.text(.152, len(d) - .6, "|rho| = 0.15", fontsize=7.5, color="#777777", va="top")
    ax.set_yticks(y)
    ax.set_yticklabels(d.feature, fontsize=8)
    ax.set_ylim(-.8, len(d) - .2)
    ax.set_xlim(0, max(d.abs_trunk.max(), d.abs_noise.max()) * 1.18)
    ax.set_xlabel("|Spearman with DockQ| inside a pool of 15")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)

    bot.text(.012, .88,
             f"{n_iface} SAbDab2 interfaces from {n_struct} structures carrying both arms, sorted by the trunk-only magnitude. Each bar is the mean over that interface's pools -- 5 pinned pose\n"
             f"indices for the trunk arm, 15 seeds for the noise arm -- then over interfaces with equal weight; whiskers are 95% intervals. AFilter rows are joined to a pose by the antigen model\n"
             f"chain OST actually scored for it, so a multi-copy antigen reads its own copy. Mean |rho| over all features: {out.abs_trunk.mean():.3f} trunk only against {out.abs_noise.mean():.3f} noise only. No model is fitted.",
             fontsize=7.2, ha="left", va="top")
    assert_clean(fig)
    outp = Path(__file__).resolve().parent / f"{stem}.png"
    fig.savefig(outp, dpi=180, bbox_inches="tight")
    print(f"wrote {outp.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afilter", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True,
                    help="every DockQ csv carrying model_chains: originals, 100-104, 105-109, "
                         "and the pinned 200-204")
    ap.add_argument("--stem", default="feature_signal_by_axis")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    af = pd.read_csv(a.afilter)
    # NUMERIC COLUMNS ONLY. The table also carries bookkeeping columns such as the batch tag,
    # which are not features and cannot be correlated with anything.
    features = [c for c in af.columns
                if c not in ("pdb", "antigen", "seed", "sample")
                and pd.api.types.is_numeric_dtype(af[c])]
    dropped = [c for c in af.columns
               if c not in ("pdb", "antigen", "seed", "sample") and c not in features]
    if dropped:
        print(f"  not features, skipped: {', '.join(dropped)}")
    af = af.dropna(subset=features)
    d = link.merge(af, on=["pdb", "antigen", "seed", "sample"], how="inner")
    print(f"joined: {len(d):,} pose rows, {d.interface.nunique()} interfaces, "
          f"{d.pdb.nunique()} structures, {len(features)} features")

    trunk_rows, noise_rows, kept = [], [], []
    for interface, g in d.groupby("interface", sort=True):
        t, n = [], []
        for samp in PINNED_IDS:                       # trunk only: fix the pose, sweep seeds
            s = g[g["sample"].eq(samp)].sort_values("seed")
            if len(s) >= N:
                s = s.iloc[:N]
                t.append(spearman_rows(s[features].to_numpy(float).T,
                                       np.repeat(s.dockq.to_numpy()[None, :], len(features), 0)))
        for seed, s in g[g["sample"].isin(FREE_IDS)].groupby("seed"):  # noise only
            s = s.sort_values("sample")
            if len(s) >= N:
                s = s.iloc[:N]
                n.append(spearman_rows(s[features].to_numpy(float).T,
                                       np.repeat(s.dockq.to_numpy()[None, :], len(features), 0)))
        if t and n:
            trunk_rows.append(np.nanmean(t, axis=0))
            noise_rows.append(np.nanmean(n, axis=0))
            kept.append(interface)

    trunk = np.array(trunk_rows)
    noise = np.array(noise_rows)
    print(f"{len(kept)} interfaces with both arms complete "
          f"({len({k.split('_')[0] for k in kept})} structures)\n")

    out = pd.DataFrame({"feature": features,
                        "trunk_only": np.nanmean(trunk, axis=0),
                        "noise_only": np.nanmean(noise, axis=0),
                        "trunk_se": np.nanstd(trunk, axis=0, ddof=1) / np.sqrt(len(trunk)),
                        "noise_se": np.nanstd(noise, axis=0, ddof=1) / np.sqrt(len(noise))})
    out["abs_trunk"] = out.trunk_only.abs()
    out["abs_noise"] = out.noise_only.abs()
    out = out.sort_values("abs_trunk", ascending=False)
    pd.concat([out, pd.DataFrame({"feature": ["N_INTERFACES"], "trunk_only": [len(kept)]})]
              ).to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)

    print(f"{'feature':26s} {'trunk only':>12s} {'noise only':>12s} {'noise/trunk':>12s}")
    for _, r in out.head(15).iterrows():
        ratio = r.abs_noise / r.abs_trunk if r.abs_trunk > 1e-9 else np.nan
        print(f"{r.feature:26s} {r.trunk_only:+12.3f} {r.noise_only:+12.3f} {ratio:12.2f}")
    print(f"\nfeatures with |rho| >= 0.15  --  trunk only: "
          f"{int((out.abs_trunk >= .15).sum())} of {len(out)}   "
          f"noise only: {int((out.abs_noise >= .15).sum())} of {len(out)}")
    print(f"mean |rho|  --  trunk only {out.abs_trunk.mean():.3f}   "
          f"noise only {out.abs_noise.mean():.3f}   "
          f"ratio {out.abs_noise.mean() / out.abs_trunk.mean():.2f}")
    plot(out, len(kept), len({k.split("_")[0] for k in kept}), a.stem)
    print(f"\nwrote {a.stem}.csv")


if __name__ == "__main__":
    main()
