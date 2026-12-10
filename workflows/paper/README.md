# Paper V2 figures

Use [the renderer](../render_paper.py) with the verified [score and agreement inputs](../../results/).

- `figure1.py` and `figure1_controlled.py` plot seed and pose scaling.
- `figure2.py` and the three `iptm_*.py` modules plot score agreement and fit the associated summaries.
- `figure3.py` renders the matched-blueprint comparison from the published case and score tables.
- `rebuild_figure2.py`, `rebuild_figure3.py`, `dockq_torch.py`, and `pose_files.py` rebuild agreement inputs from cached poses. The two test files check pose and chain attribution.
- `paper_style.py` and `layout_check.py` define the style and test figure layout.

The original GPU forward entry point and its cache dependencies are pinned in the [archive](../../archive/).
