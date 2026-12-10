"""Plot the verified Figure 3 comparison of pose quality and blueprint context.

The same two source poses are scored under their own blueprint and under the
selected alternative. The native model chain pair follows each source pose.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cohort import COHORT, ORIGINAL, source_cohort  # noqa: E402

GOOD, BAD, GREY = "#3B2A6B", "#6FA8D6", "#555555"


def csv_rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def model_pair(value):
    return tuple(sorted(value.split("+"))) if value else ()


def case_scores(case_path, verified_path):
    """Join raw Figure 3 cases to their verified native-score rows."""
    cases = list(csv_rows(case_path))
    wanted = {}
    for c in cases:
        pdb, interface, src, target = (c[k] for k in ("example", "group_pair", "S", "T"))
        if source_cohort(c.get(COHORT, c.get("split"))) != ORIGINAL or src == target:
            raise ValueError(f"Expected an original-cohort case with two distinct blueprints for {pdb}")
        for role in ("H", "W"):
            k = pdb, interface, src, int(c[role])
            if k in wanted:
                raise ValueError(f"Duplicate case pose {k}")
            wanted[k] = role, target, float(c[f"quality_{role}"])
    result = []
    for row in csv_rows(verified_path):
        k = row["structure"], row["interface"], row["seed"], int(row["pose"])
        if k not in wanted:
            continue
        role, target, quality = wanted.pop(k)
        pair = model_pair(row["dockq_chains"])
        score = float(row["iptm"])
        if (len(pair) != 2 or pair != model_pair(row["iptm_chains"])
                or not math.isclose(quality, float(row["dockq"]), abs_tol=5.01e-5)
                or not 0 <= score <= 1):
            raise ValueError(f"Case quality or model chain pair disagrees with the verified table: {k}")
        result.append((k[0], k[1], k[2], target, k[3], role, pair, float(row["dockq"]), score))
    if wanted or len(result) != 2 * len(cases):
        raise ValueError(f"Figure 3 cases miss {len(wanted)} exact pose labels")
    return sorted(result)

def load_four(cases_csv, scores_csv, verified_csv):
    """Validate each of the four scores against the same pose and model chains."""
    cases = {c["example"]: c for c in csv_rows(Path(cases_csv))}
    expected, found = {}, {}
    for pdb, interface, src, target, pose, role, pair, quality, own in case_scores(
            Path(cases_csv), Path(verified_csv)):
        for trunk in (src, target):
            expected[pdb, role, trunk] = interface, src, pose, pair, quality, own
    with open(scores_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            key = row["example"], row["role"], row["trunk_blueprint"]
            if key not in expected or key in found:
                raise ValueError(f"Unexpected or duplicate Figure 3 score: {key}")
            interface, src, pose, pair, quality, own = expected[key]
            score = float(row["iptm"])
            diagonal = key[2] == src
            if (row["group_pair"] != interface or row["pose_blueprint"] != src
                    or int(row["pose"]) != pose or tuple(row["model_chains"].split("+")) != pair
                    or not math.isclose(float(row["quality"]), quality, abs_tol=1e-9)
                    or int(row["diagonal"]) != int(diagonal) or not 0 <= score <= 1
                    or (diagonal and not math.isclose(score, own, abs_tol=1e-8))):
                raise ValueError(f"Score and verified source pose disagree: {key}")
            found[key] = score
    if set(expected) != set(found):
        raise ValueError(f"Missing {len(expected.keys() - found.keys())} Figure 3 scores")
    examples = sorted(cases)
    panels = {(role, level): np.array([found[ex, role, cases[ex][seed]] for ex in examples])
              for role in ("H", "W") for level, seed in (("own", "S"), ("better", "T"))}
    for out, name in (("xH", "cross_agreement_H_T"), ("xW", "cross_agreement_W_T"),
                      ("meanT", "mean_score_T")):
        val = np.array([float(cases[ex][name]) for ex in examples])
        if not ((val >= 0) & (val <= 1)).all():
            raise ValueError(f"Invalid or missing case values in {name}")
        panels[out] = val
    return panels, examples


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
    ap.add_argument("--cases", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--verified-scores", required=True)
    ap.add_argument("--stem", default="figure3")
    a = ap.parse_args()

    D, ex = load_four(a.cases, a.scores, a.verified_scores)
    if not ex:
        raise SystemExit("No verified Figure 3 cases")
    med, (rH, rW) = draw(D, str(HERE / a.stem))
    w = D[("W", "better")]
    print(f"{len(ex)} sequence-verified examples plotted")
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
