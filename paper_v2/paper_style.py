"""One style definition for every figure in paper_v2.

WHY A MODULE AND NOT A CONVENTION. Figure 1 and Figure 2 were styled independently and drifted:
one had a black left spine, black tick labels and no gridlines, the other grey labels, gridlines
and no spine. Two panels of one paper differing in axis furniture read as two papers. Anything a
later figure needs in order to match is here, so matching is the default rather than a thing to
remember.

THE CHOICES. Light horizontal gridlines behind the data instead of a left spine: the gridline is
what a reader actually uses to compare a point against a tick, and the spine adds a heavy vertical
rule that competes with the data for no information. No vertical gridlines, because the x axis is
read by its labels rather than compared against. Grey tick labels, dark axis labels: the labels
name the quantity and should be read, the ticks only locate it.

FONT SIZES ARE A TABLE, not literals scattered through the scripts, so "make this match" is one
import rather than a search.
"""
import matplotlib.pyplot as plt

GRID = "#E6E6E6"      # gridlines and the bottom spine
TICK = "#6B6B70"      # tick labels
INK = "#1A1A1A"       # axis labels, value labels, body text

FS = {"tick": 8, "label": 8, "col_title": 8.6, "panel_title": 9.6,
      "panel_letter": 12, "fig_title": 11.5, "caption": 7.1, "legend": 7.4}

RC = {"font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": FS["tick"],
      "pdf.fonttype": 42, "axes.linewidth": .6}


def use():
    """Apply the shared rcParams. Call once before creating a figure."""
    plt.rcParams.update(RC)


def panel(ax, grid="y", bottom_spine=True):
    """Gridlines behind the data, no left spine, grey ticks. `grid` is "y", "x", "both" or None."""
    ax.set_axisbelow(True)                      # gridlines UNDER the lines, bands and bars
    if grid in ("y", "both"):
        ax.yaxis.grid(True, color=GRID, lw=.8)
    if grid in ("x", "both"):
        ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_visible(bottom_spine)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(width=0, length=0, pad=6, colors=TICK, labelsize=FS["tick"])
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_fontsize(FS["label"])
    ax.yaxis.label.set_fontsize(FS["label"])
    return ax
