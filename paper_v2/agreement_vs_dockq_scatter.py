"""Every pose: its agreement with its siblings against its true DockQ.

WHAT IT IS FOR. The two quantities correlate at 0.707, and a single number cannot say whether that
is one tight band or a cloud with structure in it. The scatter shows the shape: where agreement
is informative about quality, where it is not, and what the failure modes look like.

OVERPLOTTING IS THE WHOLE DIFFICULTY. 244,710 points drawn opaque is a black rectangle that says
only "both variables span their range". Drawn at alpha 0.015 the ink accumulates as density, so a
region twice as populated is twice as dark, and the rasterized=True keeps the pdf a few hundred kB
instead of tens of MB. --hexbin gives the same information as a binned density with a colour bar,
which is easier to read quantitatively and harder to read as individual poses; both are provided
because they answer slightly different questions.

THE DIAGONAL IS NOT A FIT, it is y = x. Agreement is itself a DockQ, so the diagonal is where a
pose agrees with its siblings exactly as well as it agrees with the truth. Points above it are
poses whose siblings are WORSE than the truth would suggest -- a correct pose in a scattered seed.
Points below are poses that agree with their siblings while all of them are wrong together, which
is the failure mode this paper is about.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from layout_check import assert_clean  # noqa: E402
from paper_style import FS, INK, panel, use  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", default=HERE / "pose_agreement_free15.csv.gz")
    ap.add_argument("--hexbin", action="store_true")
    ap.add_argument("--stem", default="agreement_vs_dockq_scatter")
    a = ap.parse_args()

    d = pd.read_csv(a.table, usecols=["structure", "dockq", "agreement"]).dropna()
    x, y = d.agreement.to_numpy(), d.dockq.to_numpy()
    r, rs = pearsonr(x, y)[0], spearmanr(x, y)[0]
    print(f"{len(d):,} poses | {d.structure.nunique()} structures | "
          f"pearson {r:+.3f}  spearman {rs:+.3f}")
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        m = (x >= lo) & (x < hi)
        print(f"  agreement {lo:.1f}-{hi:.1f}: {m.sum():>7,} poses, median DockQ "
              f"{np.median(y[m]):.3f}, {100*(y[m] >= .23).mean():.0f}% acceptable")

    use()
    fig, ax = plt.subplots(figsize=(4.9, 4.6))
    fig.subplots_adjust(left=.125, right=.975, top=.93, bottom=.25)
    if a.hexbin:
        hb = ax.hexbin(x, y, gridsize=60, bins="log", cmap="Blues", mincnt=1,
                       extent=(0, 1, 0, 1), linewidths=0)
        cb = fig.colorbar(hb, ax=ax, pad=.02, fraction=.046)
        cb.set_label("poses per bin (log)", fontsize=FS["label"], color=INK)
        cb.ax.tick_params(labelsize=FS["tick"], width=0, length=0, colors="#6B6B70")
        cb.outline.set_visible(False)
    else:
        ax.scatter(x, y, s=1.4, c="#1f67ad", alpha=.015, lw=0, rasterized=True, zorder=2)
    ax.plot([0, 1], [0, 1], color="#9A9AA0", lw=.9, ls=(0, (3, 2.5)), zorder=3)
    panel(ax)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=np.arange(0, 1.01, .2),
           yticks=np.arange(0, 1.01, .2), ylabel="DockQ against the true structure",
           xlabel="Agreement with the 14 sibling poses")
    ax.text(.03, .965, f"r = {r:+.3f}   ρ = {rs:+.3f}", transform=ax.transAxes,
            fontsize=FS["label"], va="top", color=INK)
    fig.text(.125, .935, "Agreement against true quality, one dot per pose",
             weight="bold", fontsize=FS["panel_title"], va="bottom")
    fig.text(.125, .03,
             f"SAbDab2 free axis, {len(d):,} poses across {d.structure.nunique()} structures.\n"
             "Agreement is a pose's mean pairwise DockQ against the other 14 poses of\n"
             "its own seed, so it contains no reference structure. Dashed line is y = x,\n"
             "not a fit: below it sit poses that agree with their siblings while all of\n"
             "them are wrong together.", fontsize=FS["caption"], va="bottom", linespacing=1.5)
    assert_clean(fig)
    for ext in ("png", "pdf"):
        fig.savefig(HERE / f"{a.stem}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {a.stem}.png")


if __name__ == "__main__":
    main()
