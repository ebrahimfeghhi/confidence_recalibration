"""Refuse to save a figure whose text overlaps.

Hand-tuned subplots_adjust margins and absolute fig.text coordinates break the moment a title
gets longer, a panel is added or the figure is resized, and the breakage is invisible unless
somebody looks at the png. This renders the figure, takes the window extent of every visible
text artist, and raises if two of them intersect. Call it immediately before savefig.

Tick labels are included; a pair that merely touches is allowed through a small tolerance,
because adjacent tick labels legitimately sit shoulder to shoulder.
"""
from itertools import combinations

import matplotlib.pyplot as plt


def _texts(fig):
    out = []
    for t in fig.findobj(plt.Text):
        if not t.get_visible():
            continue
        s = t.get_text().strip()
        if not s:
            continue
        out.append(t)
    return out


def overlaps(fig, pad=1.0):
    """[(text a, text b, overlap area in px)] for every intersecting pair of text artists."""
    fig.canvas.draw()
    items = []
    for t in _texts(fig):
        try:
            bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
        except Exception:                                          # noqa: BLE001
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t, bb.expanded(1.0, 1.0)))
    bad = []
    for (ta, a), (tb, b) in combinations(items, 2):
        dx = min(a.x1, b.x1) - max(a.x0, b.x0)
        dy = min(a.y1, b.y1) - max(a.y0, b.y0)
        if dx > pad and dy > pad:
            bad.append((f"{ta.get_text()} @[{a.x0:.0f},{a.y0:.0f},{a.x1:.0f},{a.y1:.0f}]",
                        f"{tb.get_text()} @[{b.x0:.0f},{b.y0:.0f},{b.x1:.0f},{b.y1:.0f}]",
                        round(dx * dy, 1)))
    return bad


def assert_clean(fig, pad=1.0):
    bad = overlaps(fig, pad)
    if bad:
        lines = "\n".join(f"  {a!r}  x  {b!r}   ({area:.0f} px^2)" for a, b, area in bad)
        raise AssertionError(f"{len(bad)} overlapping text pair(s):\n{lines}")
