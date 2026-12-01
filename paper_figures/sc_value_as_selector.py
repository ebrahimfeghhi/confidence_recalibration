"""Figure 5, but with shape complementarity as the selector instead of a learned score.

WHY. sc_value is the single physics feature that carries the most ordering information when the
trunk moves (Spearman +0.212 against DockQ across trunks, the top of 47) and almost none when
only the diffusion noise moves (+0.049). That is a statement about rank correlation. Figure 5
asks a different and more practical question -- how much DockQ does a selector actually CAPTURE
from each kind of diversity, read at matched oracle gain so the two arms are compared at equal
headroom. Putting sc_value through the same machinery says whether the correlation gap turns
into a selection gap, and does it with a selector nobody trained: no weights, no fitting, just
how well the two surfaces fit together.

Reuses trunk_vs_diffusion_selectability's compute, tidy and plot unchanged, so the curves are
built and drawn exactly as the ipTM and DeepRank-Ab rows are. The only new work is joining
sc_value to a pose, which has to be done per pose: AFilter is keyed by (pdb, antigen MODEL
chain) and an interface's name carries REFERENCE chains, and for a multi-copy antigen DockQ
lays the model over whichever copy fits that pose best. The DockQ tables record the pair OST
actually scored, so that is the key.
"""
import argparse
from pathlib import Path

import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from layout_check import assert_clean
from trunk_vs_diffusion_selectability import (MASTER_POSES, METRICS, N, PINNED_IDS, cohort_of,
                                              compute, draw_row, matched_bracket, tidy)


def antigen_per_pose(dockq_csvs, roles_csv):
    """(interface, seed, sample) -> antigen MODEL chain, from the pair OST actually scored."""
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
                                 "seed": d.seed.to_numpy(), "pose": d["sample"].to_numpy(),
                                 "dockq": d.dockq.to_numpy(), "antigen": anti}))
    d = pd.concat(out, ignore_index=True).dropna(subset=["antigen"])
    # DEDUPE ON THE POSE "pose". The DockQ tables overlap: dockq_components.csv carries samples
    # 0-4 AND 100-104 once its pass reaches them, and poses_extra/dockq_extra.csv carries
    # 100-104 too. Concatenating both silently doubles those rows, and a "pool of 15" sorted by
    # sample then reads 0-104 twice over and never sees 105-109 at all. Keeping the first row
    # per key makes the result independent of which files are passed.
    n = len(d)
    d = d.drop_duplicates(subset=["interface", "seed", "pose"])
    if len(d) < n:
        print(f"  dropped {n - len(d):,} duplicate pose row(s) from overlapping DockQ tables")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--afilter", required=True)
    ap.add_argument("--roles", required=True)
    ap.add_argument("--dockq", nargs="+", required=True)
    ap.add_argument("--feature", default="sc_value")
    ap.add_argument("--negate", action="store_true",
                    help="the selector always takes the HIGHEST score, so a feature where LOWER "
                         "is better -- clash terms, binding energy, total energy -- has to be "
                         "negated or the selector deliberately picks the worst pose. Four of the "
                         "five strongest features are of that kind; running them without this "
                         "returns large negative gains, which is the flag missing and not a "
                         "finding.")
    ap.add_argument("--stem", default="sc_value_as_selector")
    a = ap.parse_args()

    link = antigen_per_pose(a.dockq, a.roles)
    af = pd.read_csv(a.afilter, usecols=["pdb", "antigen", "seed", "sample", a.feature])
    af = af.rename(columns={"sample": "pose", a.feature: "score"}).dropna(subset=["score"])
    if a.negate:
        af["score"] = -af["score"]
    d = link.merge(af, on=["pdb", "antigen", "seed", "pose"], how="inner")

    pin = d[d.pose.isin(PINNED_IDS)][["interface", "seed", "pose", "dockq", "score"]]
    fre = d[d.pose.isin(MASTER_POSES)][["interface", "seed", "pose", "dockq", "score"]]
    cohort = cohort_of(pin, fre)
    print(f"{a.feature}: {len(d):,} pose rows | cohort {len(cohort)} interfaces, "
          f"{len({i.split('_')[0] for i in cohort})} structures")
    if not cohort:
        raise SystemExit("STOP: no interface carries both arms")

    trunk, diff = compute(pin, fre, cohort)
    df = tidy(trunk, diff, a.feature)
    df.to_csv(Path(__file__).resolve().parent / f"{a.stem}.csv", index=False)

    # ONE ROW, drawn by Figure 5's own draw_row so the panels are identical in construction.
    # Its plot() hard-codes the two learned selectors, which is why the figure is assembled
    # here rather than reused whole.
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(9.8, 4.5), layout="constrained")
    fig.get_layout_engine().set(h_pad=.04, w_pad=.08, hspace=.0, wspace=.0)
    head, body, foot = fig.subfigures(3, 1, height_ratios=[0.40, 3.40, 0.95])
    head.text(.006, .35, "Shape complementarity picks up trunk diversity and misses "
                         "diffusion diversity, like the learned scorers",
              fontsize=11, fontweight="bold", ha="left", va="center")
    axes = body.subplots(1, 3)
    top_by_metric = {m: df[df.metric.eq(m)].oracle_gain.max() * 1.06 for m in METRICS}
    draw_row(axes, df, f"{a.feature}", top_by_metric, with_titles=True)

    n_struct = len({i.split("_")[0] for i in cohort})
    foot.text(.006, .92,
              f"SAbDab2, {len(cohort):,} interfaces across {n_struct} structures. The selector is Rosetta's {a.feature} alone -- no weights and nothing fitted -- picking the pose with the highest\n"
              f"value. Trunk diversity varies seeds at one pinned pose index, so the diffusion noise is identical; diffusion diversity varies poses within one seed, so the trunk is identical. Both are\n"
              f"measured against a one-candidate baseline over 300 draws. Bands span the 5 pinned indices and the 15 seeds. The bracket is the extra DockQ trunk diversity yields at the same oracle\n"
              f"gain. AFilter rows are joined per pose by the antigen model chain OST actually scored, so a multi-copy antigen reads its own copy.",
              fontsize=6.9, ha="left", va="top")
    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{a.stem}.png"
    fig.savefig(out, dpi=200)
    print(f"wrote {out.name}")
    for m in METRICS:
        b = matched_bracket(df[df.metric.eq(m)])
        print(f"  {m}: {b}")


if __name__ == "__main__":
    main()
