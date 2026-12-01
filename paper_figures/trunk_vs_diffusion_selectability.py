"""At matched oracle gain, how much of it does each selector actually take?

THE QUESTION. Pinning the diffusion noise showed ipTM capturing 4% of what diffusion diversity
creates against 61% of what trunk diversity creates. That comparison is not yet conclusive,
because the two axes do not offer the same oracle headroom: trunk diversity spreads DockQ much
further, and a selector ranks widely-spaced candidates more easily. A low capture fraction on
the diffusion axis could therefore just be the smaller spread talking.

THE CONTROL. Sweep the pool from 1 to 15 on each axis separately and plot SELECTED gain against
ORACLE gain rather than against pool size. Oracle gain becomes the x axis, so the two arms are
compared at equal headroom everywhere along it instead of at one hand-picked pool size. If a
selector ranks both kinds of diversity equally well the curves coincide; if it is blind to
diffusion the diffusion curve is flatter at every x. Reading the vertical gap at the diffusion
arm's endpoint answers "shrink the seed count until the oracle gains match, then compare".

    arm A, trunk only      k = 1..15 seeds, one PINNED pose index -> noise identical across seeds
    arm B, diffusion only  p = 1..15 poses, one seed              -> trunk identical across poses

Both on the same interfaces, each against its own one-candidate baseline. Arm A repeats over its
5 pinned indices, arm B over its 15 seeds; curves are the mean and bands the range across those
repeats. y = x is perfect selection.

TWO SELECTORS, ONE COHORT. The figure is 2 x 3: row A reads the pools with ipTM, row B with
DeepRank-Ab, three metrics across. DeepRank's pinned scores cover fewer structures than ipTM's,
so both rows are computed on the INTERSECTION of the two cohorts -- two rows on two different
sets of interfaces would not be comparable. Oracle gain does not depend on the selector, so on
that shared cohort the two rows share an x axis per column and differ only in what is selected.

TIES. The selector takes the first candidate to reach the running best score, matching
figure2_iptm_15poses' stable argsort.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import matplotlib.patheffects as pe

from layout_check import assert_clean
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = ["Mean DockQ", "Acceptable or better", "Medium or better"]
TITLES = ["Mean DockQ", "Acceptable or better (DockQ ≥ 0.23)", "Medium or better (DockQ ≥ 0.49)"]
THRESHOLDS = [None, .23, .49]
PINNED_IDS = np.arange(200, 205)
MASTER_POSES = np.array([*range(5), *range(100, 110)])
N = 15
DRAWS = 300
# (key, master score column, row letter, label)
SELECTORS = [("iptm", "iptm", "A", "ipTM"),
             ("deeprank", "deeprank_dockq", "B", "DeepRank-Ab")]
# Neither colour should read as a verdict: trunk diversity is not "good" and diffusion
# diversity is not "bad", they are two places the same quality comes from.
COLORS = {"Trunk diversity": "#4B2E83", "Diffusion diversity": "#5FA8DC"}


def running_pick(quality, score):
    """[draw, k] DockQ of the first candidate holding the best score among the first k+1."""
    prev = np.concatenate([np.full((len(score), 1), -np.inf),
                           np.maximum.accumulate(score, axis=1)[:, :-1]], axis=1)
    lead = np.maximum.accumulate(np.where(score > prev, np.arange(score.shape[1]), -1), axis=1)
    return np.take_along_axis(quality, lead, axis=1)


def accumulate(q, s, order, out, r):
    """Add one repeat's [metric, selector, pool] curve, averaged over draws, into out[r]."""
    qq, ss = q[order], s[order]
    oracle, selected = np.maximum.accumulate(qq, axis=1), running_pick(qq, ss)
    assert (oracle >= selected - 1e-9).all()
    for m, thr in enumerate(THRESHOLDS):
        for j, v in enumerate((selected, oracle)):
            out[r, m, j] += (v if thr is None else v >= thr).mean(axis=0)


def deeprank_by_interface(pinned_deeprank, roles_csv, dockq_rows):
    """DeepRank's key is (pdb, antigen MODEL chain); an interface's name carries REFERENCE
    chains. Resolving one to the other is per POSE, not per interface.

    WHY PER POSE. An interface name like 2vyr_BG names reference chains B and G. Its antigen
    is reference B, whose role row gives model chain B -- but 2vyr has a second, identical
    antigen copy at model chain C, and DockQ's chain mapping lays the model over whichever
    copy fits that pose best. 2vyr_BG's pinned poses come back as model pair "B+A" at samples
    200, 202 and 203 and "C+A" at 201. One antigen per interface therefore reads the WRONG
    copy's DeepRank score on some poses of every multi-copy antigen.

    WHAT THE PREVIOUS VERSION DID, and why it looked fine. It matched the interface's
    reference letters directly against `model_chain`, which is only correct where the two
    namings happen to coincide. That silently dropped every interface where they differ --
    340 of 703 pinned interfaces survived -- so the cohort was selected on a chain-naming
    coincidence rather than on the data, and within it a multi-copy antigen could still be
    read off the wrong copy.

    `dockq_rows` is the pinned DockQ frame, which carries `model_chains` per (interface, seed,
    sample): the model pair OST actually scored. The antigen is whichever of that pair has an
    "ag" role, so the join key is this pose's own copy.
    """
    r = pd.read_csv(roles_csv, usecols=["pdb", "model_chain", "role"])
    ag = set(map(tuple, r[r.role.str.startswith("ag")][["pdb", "model_chain"]].to_numpy()))

    rows = dockq_rows.dropna(subset=["model_chains"])
    pdbs = rows.interface.str.split("_").str[0]
    anti = [next((c for c in str(mc).split("+") if (p, c) in ag), None)
            for p, mc in zip(pdbs, rows.model_chains)]
    link = pd.DataFrame({"pdb": pdbs.to_numpy(), "antigen": anti,
                         "interface": rows.interface.to_numpy(),
                         "seed": rows.seed.to_numpy(),
                         "sample": rows["sample"].to_numpy()}).dropna(subset=["antigen"])

    d = pd.read_csv(pinned_deeprank, usecols=["pdb", "antigen", "seed", "sample",
                                              "predicted_dockq"])
    d = d[d["sample"].isin(PINNED_IDS)]
    return link.merge(d, on=["pdb", "antigen", "seed", "sample"], how="inner")[
        ["interface", "seed", "sample", "predicted_dockq"]].rename(
        columns={"predicted_dockq": "score"})


def load(pinned_dockq, pinned_iptm, master, pinned_deeprank, roles_csv):
    """{selector key: (pinned frame, master frame)}, both scored by that selector."""
    dq = pd.read_csv(pinned_dockq,
                     usecols=["iface", "seed", "sample", "dockq", "model_chains"])
    dq = dq[dq["sample"].isin(PINNED_IDS)].rename(columns={"iface": "interface"})

    score_cols = [c for _, c, _, _ in SELECTORS]
    cols = ["dataset", "interface", "seed", "pose", "pose_set", "dockq", *score_cols]
    fre = pd.read_csv(master, usecols=cols)
    keep = fre.dataset.eq("sabdab") & (
        (fre.pose_set.eq("orig") & fre.pose.between(0, 4)) |
        (fre.pose_set.eq("regen") & fre.pose.between(100, 109)))
    fre = fre[keep].drop(columns=["dataset", "pose_set"])

    it = pd.read_csv(pinned_iptm, usecols=["iface", "seed", "sample", "iptm"])
    it = it.rename(columns={"iface": "interface", "iptm": "score"})
    dr = deeprank_by_interface(pinned_deeprank, roles_csv, dq)

    out = {}
    for (key, score_col, _, _), pinned_score in zip(SELECTORS, [it, dr]):
        f = fre.rename(columns={score_col: "score"})[
            ["interface", "seed", "pose", "dockq", "score"]].dropna(subset=["dockq", "score"])
        p = dq.drop(columns=["model_chains"]).merge(
            pinned_score, on=["interface", "seed", "sample"], how="inner")
        p = p.rename(columns={"sample": "pose"}).dropna(subset=["dockq", "score"])
        out[key] = (p, f)
    return out


def cohort_of(pin, fre):
    """Interfaces with 15 seeds x 5 pinned poses AND 15 seeds x all 15 master poses."""
    a = pin.groupby(["interface", "seed"]).pose.nunique().eq(len(PINNED_IDS))
    a = a.groupby("interface").sum()
    b = fre.groupby(["interface", "seed"]).pose.nunique().eq(N)
    b = b.groupby("interface").sum()
    return sorted(set(a[a >= N].index) & set(b[b >= N].index))


def compute(pin, fre, cohort):
    rng = np.random.default_rng(20261202)
    trunk = np.zeros((len(PINNED_IDS), len(METRICS), 2, N))
    diff = np.zeros((N, len(METRICS), 2, N))
    pin_g = {k: v for k, v in pin[pin.interface.isin(cohort)].groupby("interface")}
    fre_g = {k: v for k, v in fre[fre.interface.isin(cohort)].groupby("interface")}
    for interface in cohort:
        p, f = pin_g[interface], fre_g[interface]
        seeds = np.sort(p.seed.unique())[:N]

        # ARM A: fix the pinned pose, scale seeds. One shared seed permutation per draw.
        order = np.argsort(rng.random((DRAWS, N)), axis=1)
        for r, pose in enumerate(PINNED_IDS):
            row = p[p.pose.eq(pose)].set_index("seed").reindex(seeds)
            assert row.dockq.notna().all(), f"{interface} pinned pose {pose} short a seed"
            accumulate(row.dockq.to_numpy(), row.score.to_numpy(), order, trunk, r)

        # ARM B: fix the seed, scale poses. One shared pose permutation per draw.
        order = np.argsort(rng.random((DRAWS, N)), axis=1)
        fseeds = np.sort(f.seed.unique())[:N]
        for r, seed in enumerate(fseeds):
            row = f[f.seed.eq(seed)].set_index("pose").reindex(MASTER_POSES)
            assert row.dockq.notna().all(), f"{interface} seed {seed} short a pose"
            accumulate(row.dockq.to_numpy(), row.score.to_numpy(), order, diff, r)
    return trunk / len(cohort), diff / len(cohort)


def tidy(trunk, diff, selector):
    rows = []
    for name, a in [("Trunk diversity", trunk), ("Diffusion diversity", diff)]:
        gain = a - a[:, :, :, :1]
        for m, metric in enumerate(METRICS):
            for k in range(N):
                o, s = gain[:, m, 1, k], gain[:, m, 0, k]
                rows.append((selector, name, metric, k + 1, o.mean(), s.mean(),
                             o.min(), o.max(), s.min(), s.max(),
                             a[:, m, 1, k].mean(), a[:, m, 0, k].mean()))
    return pd.DataFrame(rows, columns=["selector", "arm", "metric", "pool", "oracle_gain",
                                       "selected_gain", "oracle_lo", "oracle_hi", "selected_lo",
                                       "selected_hi", "oracle_abs", "selected_abs"])


def matched_bracket(d):
    """(x, diffusion selected gain, trunk selected gain read at that same oracle gain)."""
    t = d.query("arm == 'Trunk diversity'").sort_values("pool")
    b = d.query("arm == 'Diffusion diversity'").sort_values("pool")
    xm = b.oracle_gain.to_numpy()[-1]
    return xm, b.selected_gain.to_numpy()[-1], float(
        np.interp(xm, t.oracle_gain.to_numpy(), t.selected_gain.to_numpy()))


def in_range_ticks(top, nbins=5):
    """MaxNLocator values that actually fall inside [0, top].

    MaxNLocator hands back ticks past the view limit; matplotlib does not DRAW those, but the
    label artists still exist, still report visible, and still carry a window extent sitting
    outside the axes -- which is what layout_check sees colliding with the band above. Fixing
    the locator is the honest fix; hiding them from the check would not be.
    """
    v = MaxNLocator(nbins=nbins).tick_values(0, top)
    return [t for t in v if -1e-12 <= t <= top + 1e-12]


def draw_row(axes, df, label, top_by_metric, with_titles):
    for col, (ax, metric) in enumerate(zip(axes, METRICS)):
        d_all = df[df.metric.eq(metric)]
        top = top_by_metric[metric]
        if with_titles:
            ax.set_title(TITLES[col], loc="left", fontsize=8.8, pad=6)
        ax.plot([0, top], [0, top], lw=.7, color="#9A9A9A", ls=(0, (1.6, 1.8)), zorder=1)
        # Sits ABOVE the diagonal, the one region no curve can enter.
        ax.text(top * .60, top * .645, "perfect selection", fontsize=6.4, color="#8A8A8A",
                ha="center", va="bottom", rotation=45, rotation_mode="anchor")
        for name, color in COLORS.items():
            d = d_all.query("arm == @name").sort_values("pool")
            x, y = d.oracle_gain.to_numpy(), d.selected_gain.to_numpy()
            ax.fill_between(x, d.selected_lo, d.selected_hi, color=color, alpha=.20, lw=0,
                            zorder=2)
            ax.plot(x, y, color=color, lw=1.7, zorder=4)
            ax.plot(x[-1], y[-1], "o", ms=3.4, color=color, zorder=5)
        # THE MATCHED READING: at the diffusion arm's endpoint, how much higher is trunk?
        xm, yd, ym = matched_bracket(d_all)
        ax.plot([xm, xm], [yd, ym], lw=.9, color="#3A3A3A", zorder=6)
        for yy in (yd, ym):
            ax.plot([xm - top * .012, xm + top * .012], [yy, yy], lw=.9, color="#3A3A3A",
                    zorder=6)
        lab = f"{ym - yd:+.3f}" if col == 0 else f"{100 * (ym - yd):+.1f} pp"
        txt = ax.annotate(lab, xy=(xm, (ym + yd) / 2), xytext=(-7, 0),
                          textcoords="offset points", ha="right", va="center",
                          fontsize=7.6, color="#2A2A2A", zorder=8)
        txt.set_path_effects([pe.Stroke(linewidth=2.3, foreground="white"), pe.Normal()])
        ax.set_xlabel("Oracle gain over one candidate")
        if col == 0:
            ax.set_ylabel(f"{label}-selected gain")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal", adjustable="box")
        ticks = in_range_ticks(top)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(width=.6, length=2.5, pad=3)


def plot(df, cohort, stem):
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    # THREE SUBFIGURES, NOT ONE suptitle/supxlabel PAIR. set_aspect("equal") resizes the axes
    # boxes after constrained layout has reserved space, so a figure-level suptitle used to
    # land on the top row's y tick labels. A subfigure band cannot be entered by the panels.
    fig = plt.figure(figsize=(9.8, 8.15), layout="constrained")
    fig.get_layout_engine().set(h_pad=.04, w_pad=.08, hspace=.0, wspace=.0)
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.40, 6.95, 0.80])
    rows = body.subfigures(2, 1, hspace=0.0)

    top_by_metric = {m: df[df.metric.eq(m)].oracle_gain.max() * 1.06 for m in METRICS}
    for rowfig, (key, _, letter, label) in zip(rows, SELECTORS):
        axes = rowfig.subplots(1, 3)
        draw_row(axes, df[df.selector.eq(key)], label, top_by_metric, with_titles=True)
        rowfig.suptitle(f"{letter}    {label} as the selector", x=0.006, ha="left",
                        weight="bold", fontsize=9.6)

    head.text(0.006, .45, "What each selector takes from each kind of diversity, "
              "at matched oracle gain", ha="left", va="center", weight="bold", fontsize=11)
    handles = [Line2D([], [], lw=2.0, color=c, label=n) for n, c in COLORS.items()]
    head.legend(handles=handles, loc="center right", bbox_to_anchor=(.997, .45), ncol=2,
                frameon=False, fontsize=8.2, handlelength=1.9, columnspacing=1.5)

    structures = len({i.split("_")[0] for i in cohort})
    foot.text(
        0.006, .88,
        f"SAbDab2, {len(cohort):,} interfaces across {structures} structures — the one cohort both selectors cover, so the two rows are the same interfaces. Each curve sweeps\n"
        f"its pool from 1 to 15 candidates: trunk varies seeds at one pinned pose index (identical diffusion noise), diffusion varies poses within one seed (identical\n"
        f"trunk). Bands span the 5 pinned indices and the 15 seeds respectively. The bracket is the extra DockQ that trunk diversity yields at the same oracle gain.\n"
        f"Oracle gain is a property of the pool, not of the selector, so each column's x axis is identical in both rows and only the selected gain differs.",
        ha="left", va="top", fontsize=7.05, linespacing=1.5)
    assert_clean(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pinned-dockq", type=Path, required=True)
    ap.add_argument("--pinned-iptm", type=Path, required=True)
    ap.add_argument("--master", type=Path, required=True)
    ap.add_argument("--pinned-deeprank", type=Path, required=True,
                    help="collect_deeprank_scores.py output covering samples 200-204")
    ap.add_argument("--roles", type=Path,
                    default=Path("../extra_training/training/fold/chain_roles_all.csv"))
    ap.add_argument("--stem", default="trunk_vs_diffusion_selectability")
    ap.add_argument("--cohort-file", type=Path,
                    help="one interface per line: restrict to these and refuse any that are "
                         "no longer eligible. Exists so a mapping fix can be reported twice -- "
                         "on the cohort the old mapping produced, where only the SCORES change, "
                         "and on the cohort the new one produces, where the INTERFACES change "
                         "too -- instead of confounding the two in a single number.")
    a = ap.parse_args()

    frames = load(a.pinned_dockq, a.pinned_iptm, a.master, a.pinned_deeprank, a.roles)
    cohorts = {k: set(cohort_of(*v)) for k, v in frames.items()}
    for (key, _, _, label) in SELECTORS:
        print(f"{label:12s} own cohort: {len(cohorts[key])} interfaces, "
              f"{len({i.split('_')[0] for i in cohorts[key]})} structures")
    cohort = sorted(set.intersection(*cohorts.values()))
    if a.cohort_file:
        want = {ln.strip() for ln in a.cohort_file.read_text().split("\n") if ln.strip()}
        missing = sorted(want - set(cohort))
        if missing:
            print(f"  {len(missing)} of {len(want)} requested interfaces are not eligible now; "
                  f"first few: {', '.join(missing[:5])}")
        cohort = sorted(want & set(cohort))
        print(f"  restricted to --cohort-file: {len(cohort)} interfaces")
    if not cohort:
        raise SystemExit("no interface satisfies both arms for both selectors")

    parts = []
    for (key, _, _, label) in SELECTORS:
        trunk, diff = compute(*frames[key], cohort)
        parts.append(tidy(trunk, diff, key))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(HERE / f"{a.stem}.csv", index=False)
    plot(df, cohort, a.stem)

    structures = len({i.split("_")[0] for i in cohort})
    print(f"\nSHARED COHORT: {len(cohort)} interfaces, {structures} structures")
    wide = df.pivot_table(index=["metric", "arm", "pool"], columns="selector",
                          values="oracle_gain")
    print(f"max |oracle gain difference between the two rows| = "
          f"{(wide['iptm'] - wide['deeprank']).abs().max():.2e}")
    for (key, _, letter, label) in SELECTORS:
        print(f"\n{letter}  {label}")
        for metric in METRICS:
            d = df[df.selector.eq(key) & df.metric.eq(metric)]
            e = d[d.pool.eq(N)].set_index("arm")
            t, b = e.loc["Trunk diversity"], e.loc["Diffusion diversity"]
            _, yd, ym = matched_bracket(d)
            print(f"  {metric:22s} oracle gain: trunk {t.oracle_gain:+.4f}  diffusion "
                  f"{b.oracle_gain:+.4f} | selected: trunk {t.selected_gain:+.4f}  diffusion "
                  f"{b.selected_gain:+.4f} | AT MATCHED ORACLE trunk {ym:+.4f} vs "
                  f"{yd:+.4f} = {ym - yd:+.4f}")
