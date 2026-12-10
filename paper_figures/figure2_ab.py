"""Manuscript Figure 2: seed scaling (A) above ipTM pose gains by seed count (B).

Both rows are regenerated from the master CSV, not composited from the standalone PNGs. Row A is
figure2.plot drawn on axes handed in from here; row B is iptm_pose_gains_by_seed.plot the same way.
Those modules still own their own figures when run standalone, so the single-panel figures in the
repo are unchanged. Row B's compute keeps its self-checks against figure2_iptm_15poses.csv.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figure2
import iptm_pose_gains_by_seed as pose_gains
from figure2_iptm_15poses import DRAWS, HERE, compute as seed_compute

STEM = "figure2_ab"
LABEL = "ipTM-selected"
WIDTH, HEIGHT = 9.4, 6.1
# Shared column geometry so the three metrics line up between the two rows. Row A's gap brackets
# and their labels sit outside the axes, which is what the right margin and the wide wspace buy.
LEFT, RIGHT, WSPACE = .078, .918, .48
# Per row: axes top, axes bottom, and the y of the panel letter and its heading (figure fractions).
ROWS = [(.8689, .6230, .9574), (.4016, .1557, .4951)]
HEADINGS = ["Seed scaling", "ipTM selection as poses are added"]


def main(master):
    panel_a, sites, structures = seed_compute(master, all_poses_by_seed=True)
    panel_a = panel_a.rename(columns={"panel": "poses_per_seed", "count": "seeds"})
    panel_a.poses_per_seed = panel_a.poses_per_seed.map({"2A": 1, "2B": 15})
    panel_b, sites_b, structures_b = pose_gains.compute(master)
    # Both rows must describe the same cohort, or the shared caption would be wrong.
    assert (sites, structures) == (sites_b, structures_b), (sites, structures, sites_b, structures_b)

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    rows = [[fig.add_subplot(spec) for spec in
             fig.add_gridspec(1, 3, left=LEFT, right=RIGHT, top=top, bottom=bottom, wspace=WSPACE)]
            for top, bottom, _ in ROWS]

    legends = [figure2.plot(panel_a, sites, structures, LABEL, axes=rows[0]),
               pose_gains.plot(panel_b, sites, structures, axes=rows[1])]
    for (_, _, y), letter, heading in zip(ROWS, ["A", "B"], HEADINGS):
        fig.text(.012, y, letter, fontsize=11.8, weight="bold", va="center")
        fig.text(LEFT, y, heading, fontsize=9.5, weight="bold", va="center")
    fig.legend(handles=legends[0], loc="center right", bbox_to_anchor=(.997, ROWS[0][2]),
               ncol=4, frameon=False, handlelength=2.6, columnspacing=1.2, fontsize=8)
    fig.legend(*legends[1], loc="center right", bbox_to_anchor=(.997, ROWS[1][2]),
               ncol=4, frameon=False, columnspacing=1.1, fontsize=8)
    fig.text(LEFT, .032, f"{sites:,} SAbDab2 interfaces across {structures} structures, "
             f"{DRAWS} paired draws. A: bands span the middle 95% of draws. "
             "B: gains are relative to one pose on the same seeds.",
             fontsize=7.2, color="#41474c")
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"{STEM}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    return sites, structures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("master", type=Path)
    sites, structures = main(parser.parse_args().master)
    print(f"{STEM}.png / .pdf: {sites:,} interfaces, {structures} structures, {DRAWS} draws")
