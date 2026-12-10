"""Overlay pooled mean energies from the matched 15-seed interface comparison."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, NullLocator

HERE = Path(__file__).resolve().parent


def plot(source):
    table = pd.read_csv(source)
    energy = table[["pool1", "pool10"]]
    assert table.interface.is_unique and np.isfinite(energy).all().all()
    # One decade per positive bin above 0.1; retain negative and near-zero means.
    edges = np.r_[-0.1, 0., 10.**np.arange(-1, 17)]
    fig, ax = plt.subplots(figsize=(8.3, 4.2))
    for key, label, color, style in [
        ("pool1", "1 original pose per seed", "#18628b", "-"),
        ("pool10", "10 poses per seed", "#bc5a1e", "--"),
    ]:
        counts, _ = np.histogram(table[key], bins=edges)
        assert counts.sum() == len(table)
        ax.stairs(counts, edges, fill=True, facecolor=color, alpha=.10, linewidth=0)
        ax.stairs(counts, edges, label=label, color=color, linewidth=2.1, linestyle=style)
    ax.set_xscale("symlog", linthresh=.1, linscale=.9)
    ticks = [-.1, 0, .1, 10, 1e3, 1e6, 1e9, 1e12, 1e15]
    ax.set_xticks(ticks, labels=["−0.1", "0", "0.1", "10", "$10^3$", "$10^6$", "$10^9$", "$10^{12}$", "$10^{15}$"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlim=(-.11, 1.4e16), ylim=(0,None), xlabel="Mean van der Waals energy per interface",
           ylabel="Number of interfaces")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    ax.grid(axis="y", color="#dce2e5", linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False)
    ax.set_title("Interface energies at 15 seeds", loc="left", weight="bold", pad=12)
    fig.subplots_adjust(left=.10, right=.975, bottom=.255, top=.87)
    fig.text(.10, .047, f"Each curve counts the same {len(table):,} interfaces once each. Above 0.1, each bin spans a tenfold increase.", size=9)
    for ext in ["png", "pdf"]:
        fig.savefig(HERE / f"interface_vdw_histogram.{ext}", facecolor="white", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    plot(parser.parse_args().source)
