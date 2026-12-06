"""Figure 3: ipTM follows the seed, not the pose. THREE PANELS, ONE ARGUMENT.

VOCABULARY. A "seed" is one trunk and the 15 poses sampled from it; "agreement" is a pose's mean
pose-to-pose DockQ with its own 14 siblings (paper_v2/iptm_vs_agreement.py), and "cross-seed
agreement" is that same quantity measured against ANOTHER seed's 15 poses. Quality is DockQ
against the deposited structure; the score is ipTM.

    A  the four scores. The step between blueprints is four times the gap between a good pose
       and its bad sibling inside either one.
    B  score against cross-agreement with the host. Every bad sibling is genuinely mismatched
       with the host -- all 64 below 0.11, against the good poses' 0.28 to 0.95 -- and 39 of them
       still clear 0.49, so not fitting the host costs a pose almost nothing.
    C  score against the host's own average. A transplanted pose lands at its host's level:
       Spearman +0.998 for the good poses, +0.937 for the bad siblings.

B AND C SHARE A VERTICAL AXIS and are read as a pair: B says the score ignores how well the pose
fits the host, C says it tracks the host itself. The two colours are labelled once, in A, and
carry through.

THE 0.002 IN C IS NOT TOO GOOD TO BE TRUE, which was the obvious objection. The host's OWN 15
poses sit a median 0.0008 from their own average -- tighter than the transplanted good pose's
0.0017 -- because a high-agreement blueprint scores everything it is given at nearly one level.
And the fed structure was never the host's own pose: the nearest host pose is 8.2 A away in the
tightest of the 64 cases, median 24.3 A, and none is byte-identical.

THE EXPERIMENT. Pick a SOURCE blueprint S whose candidates barely agree with each other (mean
agreement < 0.23) and which happens to hold both a good candidate H (DockQ > 0.49) and a bad one
W (DockQ <= 0.23). Pick a TARGET blueprint T of the same group pair whose candidates do agree and
are good (mean agreement > 0.49, mean quality > 0.49). Then score H and W under BOTH blueprints.
One case per example, 64 examples, 284 forward passes.

WHY W IS THE WHOLE CONTROL. If the score read the pose, moving H onto T would lift H and leave W
where it was. If the score reads the blueprint, T lifts both alike and the lift cancels in H minus
W. Nothing else has to be matched between S and T for that to hold, which is why nothing else is.

THE DIAGONAL IS NOT DECORATION. H and W are also rescored under their own blueprint S, reproducing
a number the store already holds -- median |recomputed - stored| 2.6e-05 over 142 rows. A cross
whose diagonal does not reproduce is a bug, not a finding.

THE 64, AND THE SEVEN THAT ARE NOT HERE. Seven of the 71 selected cases carry a DockQ measured on
a different model chain pair than the one their features describe, which is the defect
--require-label-pair exists for, so H and W there are not reliably the good and bad candidate.
They are dropped rather than plotted, by the same check the trainer uses.

"USUALLY" IS LOAD-BEARING IN THE TITLE. The pose effect is +0.13 at the median, but the bad
siblings run from 0.069 to 0.947 under the better blueprint and 39 of 64 clear 0.49, so for some
cases the pose moves the score a long way. The median is the claim; the spread is in the dots.

THE LAYOUT IS ON A FIXED GRID, not placed by hand: pose names are axis labels under their own
columns, each median number sits at the same offset right of its bar, and each effect label is
centred on its arrow. Hand placement is what made the first three drafts collide.
"""
import argparse
import collections
import csv
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The renderer uses isolated Python and explicit source directories.
sys.path.insert(0, str(ROOT / "extra_training" / "phases"))
sys.path.insert(0, str(HERE))
import rank_loss as RKL                                                   # noqa: E402

GOOD, BAD, GREY = "#3B2A6B", "#6FA8D6", "#555555"


def load_label_pairs(stores):
    pairs = collections.defaultdict(set)
    for path in stores:
        with path.open(newline="") as fh:
            for row in csv.DictReader(fh):
                chains = (row.get("model_chains") or "").split("+")
                if len(chains) != 2 or any(len(chain) != 1 for chain in chains):
                    continue
                pair = tuple(sorted(ord(chain) - ord("A") for chain in chains))
                try:
                    key = row["iface"], int(row["seed"]), int(row["sample"])
                    score = round(float(row["dockq"]), 4)
                except (KeyError, TypeError, ValueError):
                    continue
                pairs[key].add((pair, score))
    return pairs


def load_four(cases_csv, scores_csv, roles_csv, dockq_stores):
    """Everything the three panels need, over the cases whose H and W both pass the label check.

    The label-pair check is the trainer's own (--require-label-pair): a case whose quality was
    measured on a different model chain pair than its features describe is not reliably a good
    candidate and a bad one, so it is dropped rather than plotted.
    """
    roles = RKL.load_roles(roles_csv)
    pairs = load_label_pairs(dockq_stores)
    cases = {c["example"]: c for c in csv.DictReader(open(cases_csv))}
    clean, dropped = set(), []
    for ex, c in cases.items():
        pr = RKL.parse_iface(c["group_pair"], roles)
        if pr is None:
            dropped.append(ex)
            continue
        asym = tuple(sorted(map(int, pr[1])))
        if all(any(pair == asym and abs(quality - float(c["quality_" + role])) <= .002
                   for pair, quality in pairs[c["group_pair"], int(c["S"]), int(c[role])])
               for role in ("H", "W")):
            clean.add(ex)
        else:
            dropped.append(ex)
    sc = collections.defaultdict(dict)
    for r in csv.DictReader(open(scores_csv)):
        sc[r["example"]][(r["role"], "own" if r["diagonal"] == "1" else "better")] = \
            float(r["iptm"])
    ex = sorted(e for e in clean if len(sc.get(e, {})) == 4
                and cases[e]["cross_agreement_H_T"].strip()
                and cases[e]["mean_score_T"].strip())
    D = {k: np.array([sc[e][k] for e in ex]) for k in
         (("H", "own"), ("W", "own"), ("H", "better"), ("W", "better"))}
    D["xH"] = np.array([float(cases[e]["cross_agreement_H_T"]) for e in ex])
    D["xW"] = np.array([float(cases[e]["cross_agreement_W_T"]) for e in ex])
    D["meanT"] = np.array([float(cases[e]["mean_score_T"]) for e in ex])
    return D, ex, sorted(set(dropped))


def panel_a(ax, D):
    """The four scores. Pose names are axis labels under their own columns, median numbers sit at
    one fixed offset right of each bar, and each effect label is centred on its arrow -- nothing
    is placed by hand, which is what stopped the labels colliding."""
    data = [D[k] for k in (("H", "own"), ("W", "own"), ("H", "better"), ("W", "better"))]
    xs = [0.0, 0.8, 2.4, 3.2]
    cols = [GOOD, BAD, GOOD, BAD]
    med = [float(np.median(d)) for d in data]
    rng = np.random.default_rng(0)
    for x, d, c, m in zip(xs, data, cols, med):
        ax.scatter(x + rng.uniform(-0.07, 0.07, len(d)), d, s=9, color=c, alpha=0.22,
                   linewidths=0, zorder=1)
        ax.hlines(m, x - 0.17, x + 0.17, color=c, lw=3.5, zorder=3)
        ax.text(x + 0.26, m, f"{m:.2f}", color=c, fontsize=9, ha="left", va="center")

    def effect(x, lo, hi, label):
        ax.annotate("", xy=(x, hi), xytext=(x, lo),
                    arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2, shrinkA=0, shrinkB=0))
        ax.text(x + 0.08, (lo + hi) / 2, f"{label}\n+{hi - lo:.2f}", color=GREY, fontsize=9,
                ha="left", va="center")

    effect(1.62, (med[0] + med[1]) / 2, (med[2] + med[3]) / 2, "seed\neffect")
    effect(4.05, med[3], med[2], "pose effect")
    ax.set_xticks(xs)
    ax.set_xticklabels(["good\npose", "bad\nsibling"] * 2, fontsize=9)
    for tick, c in zip(ax.get_xticklabels(), cols):
        tick.set_color(c)
    ax.tick_params(axis="x", length=0, pad=6)
    for x, label in ((0.4, "own seed\n(low agreement)"),
                     (2.8, "better seed\n(high agreement)")):
        ax.text(x, -0.30, label, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=9)
    ax.set_xlim(-0.45, 5.4)
    ax.set_ylabel("ipTM")
    ax.set_title("The seed sets ipTM;\nthe pose adjusts it slightly", loc="left",
                 fontsize=11, pad=8)
    return med


def panel_b(ax, D):
    """Score against how well the pose fits the host. The bad siblings form a vertical stripe at
    the far left spanning most of the score range. NO GUIDE LINE: 0.5 is not a threshold in score
    units, and an unlabelled rule invites the reader to supply a meaning it does not have."""
    ax.scatter(D["xW"], D[("W", "better")], s=22, color=BAD, alpha=0.85, linewidths=0, zorder=3)
    ax.scatter(D["xH"], D[("H", "better")], s=22, color=GOOD, alpha=0.8, linewidths=0, zorder=3)
    ax.set_xlim(-0.03, 1.0)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("cross-seed agreement with the better seed")
    ax.set_title("Poses that don't fit the better\nseed still score high under it",
                 loc="left", fontsize=11, pad=8)


def panel_c(ax, D):
    """Score against the host's own level, with the identity line. rho is printed rather than
    drawn as a fit, because the claim is rank agreement and not a slope."""
    from scipy import stats
    rH = stats.spearmanr(D["meanT"], D[("H", "better")]).statistic
    rW = stats.spearmanr(D["meanT"], D[("W", "better")]).statistic
    ax.plot([0, 1], [0, 1], ls="--", lw=0.9, color="#999999", zorder=1)
    ax.scatter(D["meanT"], D[("W", "better")], s=22, color=BAD, alpha=0.85, linewidths=0, zorder=3)
    ax.scatter(D["meanT"], D[("H", "better")], s=22, color=GOOD, alpha=0.8, linewidths=0, zorder=3)
    # rho ROUNDS TO +1.00 AND THAT LOOKS LIKE A BUG, so it is written as the bound it clears.
    ax.text(0.04, 0.96, f"good pose    rho > {np.floor(rH * 100) / 100:.2f}", color=GOOD,
            fontsize=9, transform=ax.transAxes, va="top")
    ax.text(0.04, 0.89, f"bad sibling  rho {rW:+.2f}", color=BAD, fontsize=9,
            transform=ax.transAxes, va="top")
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("the better seed's own mean ipTM")
    ax.set_title("A transplanted pose scores at\nits host seed's own level", loc="left",
                 fontsize=11, pad=8)
    return rH, rW


def draw(D, out):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig = plt.figure(figsize=(11.6, 3.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 1, 1], wspace=0.30)
    axA = fig.add_subplot(gs[0])
    axB = fig.add_subplot(gs[1])
    axC = fig.add_subplot(gs[2], sharey=axB)          # B AND C SHARE THE VERTICAL AXIS
    med = panel_a(axA, D)
    panel_b(axB, D)
    rho = panel_c(axC, D)
    axB.set_ylabel("ipTM under the better seed")
    plt.setp(axC.get_yticklabels(), visible=False)
    # BOX ASPECT, NOT DATA ASPECT. set_aspect("equal") would shrink B and C against A and leave
    # three boxes of different heights. Fixing the BOX to 1 gives B and C square panels -- and
    # with both their axes running 0-1 that still puts C's diagonal at a true 45 degrees -- while
    # A takes 1/1.5, the reciprocal of its width ratio, so all three boxes are the same height.
    axB.set_box_aspect(1)
    axC.set_box_aspect(1)
    axA.set_box_aspect(1 / 1.5)
    for ax in (axA, axB, axC):
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.spines[["top", "right"]].set_visible(False)
    for ax, letter in ((axA, "A"), (axB, "B"), (axC, "C")):
        ax.text(-0.06, 1.16, letter, transform=ax.transAxes, fontsize=13, fontweight="bold",
                va="top", ha="right")
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return med, rho


def main():
    ap = argparse.ArgumentParser()
    d = ROOT / "extra_training" / "docs"
    ap.add_argument("--cases", default=str(d / "cross_blueprint_cases_xagree.csv"),
                    help="the case file WITH the cross-agreement columns filled; the bare "
                         "cross_blueprint_cases.csv leaves panels B and C empty")
    ap.add_argument("--scores", default=str(d / "cross_blueprint_case_scores.csv"))
    ap.add_argument("--roles",
                    default=str(ROOT / "extra_training" / "training" / "fold" /
                                "chain_roles_all.csv"))
    ap.add_argument("--dockq-store", type=Path, action="append",
                    help="DockQ CSV for verifying model chain pairs. Repeat for additional stores.")
    ap.add_argument("--stem", default="figure3")
    a = ap.parse_args()

    default_store = ROOT / "extra_training/training/fold/dockq_components.csv"
    stores = [default_store]
    if a.dockq_store:
        stores = [path.resolve() for path in a.dockq_store]
        missing = [str(path) for path in stores if not path.is_file() or not path.stat().st_size]
        if missing:
            ap.error("missing or empty DockQ store(s): " + ", ".join(missing))
    D, ex, dropped = load_four(a.cases, a.scores, a.roles, stores)
    if not ex:
        raise SystemExit(f"No complete Figure 3 cases passed the DockQ model-pair check. "
                         f"Rejected {len(dropped)} case(s).")
    med, (rH, rW) = draw(D, str(HERE / a.stem))
    w = D[("W", "better")]
    print(f"{len(ex)} example(s) plotted, {len(dropped)} dropped by the label-pair check "
          f"({', '.join(dropped)})")
    print(f"A  medians: good/own {med[0]:.3f}  bad/own {med[1]:.3f}  good/better {med[2]:.3f}  "
          f"bad/better {med[3]:.3f}")
    print(f"   blueprint effect {(med[2] + med[3]) / 2 - (med[0] + med[1]) / 2:+.3f}   "
          f"pose effect {med[2] - med[3]:+.3f}")
    print(f"B  cross-agreement: good {D['xH'].min():.3f}-{D['xH'].max():.3f}, "
          f"bad {D['xW'].min():.3f}-{D['xW'].max():.3f}; "
          f"{int((w > 0.49).sum())} of {len(w)} bad sibling(s) still above 0.49")
    print(f"C  Spearman vs the host's own average: good {rH:+.3f}, bad {rW:+.3f}")
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
