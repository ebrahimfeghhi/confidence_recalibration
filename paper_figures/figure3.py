"""Assemble manuscript Figure 3. Source-chart sampling notes appear in the caption."""
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent


def main():
    width = 2700
    rows = [("A", "iptm_pose_distance_ablation.png"),
            ("B", "deeprank_seed_scaling.png"),
            ("", "deeprank_pose_gains_by_seed.png")]
    panels = []
    for label, filename in rows:
        with Image.open(HERE / filename) as image:
            # The standalone charts repeat the sampling notes below the x labels.
            panel = image.convert("RGB").crop((0, 0, image.width, round(.894 * image.height)))
            panels.append((label, panel.resize((width, round(panel.height * width / panel.width)),
                                               Image.Resampling.LANCZOS)))
    gaps = [0, 75, 42]
    canvas = Image.new("RGB", (width, sum(p.height for _, p in panels) + sum(gaps)), "white")
    font = ImageFont.truetype(font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold")), 60)
    draw = ImageDraw.Draw(canvas)
    top = 0
    for (label, panel), gap in zip(panels, gaps):
        top += gap
        canvas.paste(panel, (0, top))
        draw.text((13, top + 2), label, fill="black", font=font)
        top += panel.height
    canvas.save(HERE / "figure3.png", dpi=(300, 300))


if __name__ == "__main__":
    main()
