"""Where does DockQ's variation live: between interfaces, between seeds, or among poses of a seed?

THE HANDOFF ALREADY DID THIS FOR ipTM. This is the same three-level split applied to the LABEL, so
the two can be read side by side. The share that matters is the last one: the fraction of all DockQ
variation that sits among the 15 poses of a single seed. That is the variation a selector working
inside one seed could in principle exploit, and the ceiling on what sibling ranking can ever buy.

NESTED SUMS OF SQUARES, NOT A VARIANCE-COMPONENTS MODEL. For a nested grouping the total sum of
squares splits exactly into three pieces:

    SS_total   = SUM over poses of (y - grand mean)^2
    SS_iface   = SUM over interfaces of n_i * (iface mean - grand mean)^2
    SS_seed    = SUM over (iface, seed) of n_is * (seed mean - iface mean)^2
    SS_pose    = SUM over poses of (y - seed mean)^2

and SS_iface + SS_seed + SS_pose == SS_total identically, for ANY group sizes. That is why this is
reported rather than a mixed model's variance components: the identity needs no balance assumption
and no fitting, so the three shares cannot be an artefact of an estimator. The script asserts the
identity rather than trusting it.

TWO VIEWS, BECAUSE THEY ANSWER DIFFERENT QUESTIONS.
  pooled    one split over the whole table. Dominated by the big, easy-vs-hard spread between
            interfaces, which is the honest answer to "where is DockQ's variance overall".
  per-iface the same split computed inside each interface separately, then the MEDIAN across
            interfaces of the pose share. This is the per-target number, and it is the one the
            handoff's "share of within-example variance that lies between siblings" compares to.
            The pooled and median numbers differ a lot, and neither is wrong -- a weighted mean
            over interfaces is pulled by the few interfaces with huge internal spread.

NO WEIGHTING, NO FILTERING, NO EXCLUSIONS. Every row of the label table is used as it stands. The
point of the number is to describe the data that exists, so trimming it would defeat the purpose.
Unbalanced cells are fine by the identity above; the script reports the balance it found so the
reader can see whether the per-interface medians rest on 15 poses per seed or on fewer.

CAVEAT ON THE LABELS. A duplicated-antigen defect inflates DockQ on a minority of rows (the label
was scored on whichever matching chain pair scored best, not on the pair the features were built
on). Rerun this once the canonical-pair labels land; the pose share is the quantity most exposed to
it, because a swapped label moves one pose and not its seed's mean.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def split(df, value, iface_key, seed_key):
    """-> (ss_iface, ss_seed, ss_pose, ss_total) by the exact nested identity.

    Group means are taken with transform so every pose carries its own group's mean; the three
    sums of squares are then differences of columns, which is both the clearest statement of the
    identity and the cheapest way to get it.
    """
    y = df[value].to_numpy(float)
    grand = y.mean()
    m_if = df.groupby(iface_key, sort=False)[value].transform("mean").to_numpy(float)
    m_sd = df.groupby([iface_key, seed_key], sort=False)[value].transform("mean").to_numpy(float)
    ss_iface = float(((m_if - grand) ** 2).sum())
    ss_seed = float(((m_sd - m_if) ** 2).sum())
    ss_pose = float(((y - m_sd) ** 2).sum())
    ss_total = float(((y - grand) ** 2).sum())
    return ss_iface, ss_seed, ss_pose, ss_total


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--value", default="dockq",
                    help="column to decompose. dockq is the label; iptm reproduces the handoff's "
                         "frozen-score decomposition on exactly the same rows and grouping, which "
                         "is the only fair way to compare the two.")
    ap.add_argument("--iface-key", default="interface")
    ap.add_argument("--seed-key", default="seed")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    d = pd.read_csv(a.labels)
    d = d.dropna(subset=[a.value])
    print(f"{a.labels}: {len(d):,} rows | {d[a.iface_key].nunique():,} interfaces | "
          f"{d.groupby(a.iface_key)[a.seed_key].nunique().median():.0f} seeds per interface "
          f"(median) | {d.groupby([a.iface_key, a.seed_key]).size().median():.0f} poses per seed "
          f"(median)")
    sz = d.groupby([a.iface_key, a.seed_key]).size()
    print(f"balance: {int((sz == 15).sum()):,} of {len(sz):,} (interface, seed) cells hold "
          f"exactly 15 poses; min {sz.min()}, max {sz.max()}")

    ss_if, ss_sd, ss_ps, ss_tot = split(d, a.value, a.iface_key, a.seed_key)
    # THE IDENTITY IS ASSERTED, NOT ASSUMED. If it fails the grouping is wrong (a seed appearing
    # under two interfaces, say), and every share below would be meaningless.
    assert abs(ss_if + ss_sd + ss_ps - ss_tot) < 1e-6 * max(ss_tot, 1.0), "nested SS identity broke"

    print(f"\npooled decomposition of {a.value} variance ({len(d):,} poses)")
    print(f"  between interfaces              {100 * ss_if / ss_tot:6.2f}%")
    print(f"  between seeds of one interface  {100 * ss_sd / ss_tot:6.2f}%")
    print(f"  among poses of one seed         {100 * ss_ps / ss_tot:6.2f}%   <- the number")
    within = ss_sd + ss_ps
    print(f"  (of the {100 * within / ss_tot:.2f}% that is WITHIN an interface, "
          f"{100 * ss_sd / within:.1f}% is between seeds and {100 * ss_ps / within:.1f}% "
          f"among poses)")

    rows = []
    for iface, g in d.groupby(a.iface_key, sort=False):
        if g[a.seed_key].nunique() < 2:
            continue
        _i, s_sd, s_ps, _t = split(g, a.value, a.iface_key, a.seed_key)
        tot = s_sd + s_ps                      # _i is 0 inside one interface by construction
        if tot <= 0:
            continue
        rows.append(dict(interface=iface, n=len(g), var_within=tot / len(g),
                         seed_share=s_sd / tot, pose_share=s_ps / tot))
    per = pd.DataFrame(rows)
    print(f"\nper-interface split of WITHIN-interface variance ({len(per):,} interfaces with "
          f"2+ seeds)")
    for q in (10, 25, 50, 75, 90):
        print(f"  {q:3d}th pct   between seeds {100 * per.seed_share.quantile(q / 100):6.2f}%   "
              f"among poses {100 * per.pose_share.quantile(q / 100):6.2f}%")
    print(f"  MEDIAN pose share {100 * per.pose_share.median():.2f}%  "
          f"(mean {100 * per.pose_share.mean():.2f}%)")

    if a.out:
        per.to_csv(a.out, index=False)
        print(f"\nper-interface shares -> {a.out}")


# DOMAIN-FREE VOCABULARY. The table below is written for a reader outside the field, so every
# displayed word is neutral: example = interface, blueprint = seed, structure = one generated
# candidate (the 15 of a blueprint are its siblings), quality = DockQ, base score = ipTM. The swap
# touches DISPLAYED TEXT ONLY -- the column names the frame is grouped and indexed on are never
# renamed, so no relabelling can silently reindex anything.
NEUTRAL = {"dockq": "Quality", "iptm": "Base score"}
LEVELS = ["Between examples",
          "Between blueprints of one example",
          "Among structures of one blueprint"]


def markdown(labels, iface_key, seed_key, values):
    """-> one markdown table per view, as a single string. Reproducible: no hand-typed numbers."""
    d = pd.read_csv(labels)
    cols, per_cols = {}, {}
    for v in values:
        g = d.dropna(subset=[v])
        ss_if, ss_sd, ss_ps, ss_tot = split(g, v, iface_key, seed_key)
        assert abs(ss_if + ss_sd + ss_ps - ss_tot) < 1e-6 * max(ss_tot, 1.0)
        cols[v] = [100 * ss_if / ss_tot, 100 * ss_sd / ss_tot, 100 * ss_ps / ss_tot]
        within = ss_sd + ss_ps
        rows = []
        for _k, h in g.groupby(iface_key, sort=False):
            if h[seed_key].nunique() < 2:
                continue
            _i, s_sd, s_ps, _t = split(h, v, iface_key, seed_key)
            if s_sd + s_ps > 0:
                rows.append(s_ps / (s_sd + s_ps))
        s = pd.Series(rows)
        per_cols[v] = [100 * ss_ps / within, 100 * s.median(),
                       100 * s.quantile(.25), 100 * s.quantile(.75)]
    head = " | ".join(NEUTRAL.get(v, v) for v in values)
    out = [f"**Where the variance sits** ({len(d):,} structures, "
           f"{d[iface_key].nunique():,} examples, 15 blueprints each, 15 structures each)",
           "", f"| Level | {head} |", "|---|" + "---|" * len(values)]
    for i, lev in enumerate(LEVELS):
        out.append(f"| {lev} | " + " | ".join(f"{cols[v][i]:.2f}%" for v in values) + " |")
    out += ["",
            "**Of the variance left INSIDE one example, the share among structures of one "
            "blueprint**", "",
            f"| View | {head} |", "|---|" + "---|" * len(values)]
    for i, lab in enumerate(["Pooled over all examples",
                             "Median example",
                             "25th percentile example",
                             "75th percentile example"]):
        out.append(f"| {lab} | " + " | ".join(f"{per_cols[v][i]:.2f}%" for v in values) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    if "--markdown" in sys.argv:
        print(markdown(HERE / "pose_agreement_free15.csv.gz", "interface", "seed",
                       ["dockq", "iptm"]))
    else:
        main()
