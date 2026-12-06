# Confidence recalibration

Train and evaluate the Protenix confidence head on antibody–antigen poses. The active experiments are cropped PAE with an optional centred term and cropped PAE with within-seed DockQ ranking.

## Repository layout

| Folder | What you’ll find |
| --- | --- |
| [workflows/](workflows) | Commands for training, scoring, the fixed 200-blueprint diagnostic, and paper figures. Start with the [workflow README](workflows/README.md). |
| [results/](results) | The [verified ipTM and DockQ CSV](results/results459_chain_pair_iptm.csv) and its [coverage and column guide](results/README.md). |
| [archive/](archive) | Links to retired experiments in Git history. |

## Inside `workflows/`

| Folder | What it does |
| --- | --- |
| [paper/](workflows/paper) | Builds pose agreement and plots Figures 1–3 from the recorded inputs. |
| [manifests/](workflows/manifests) | Records the training split, fixed diagnostic cohort, and model chain index. |
| [runtime/](workflows/runtime) | Shared trainer, cache readers, loss functions, and OpenStructure adapter used by the commands above. |

Use [train.py](workflows/train.py) for a new run, [diagnose.py](workflows/diagnose.py) to compare saved heads, and [render_paper.py](workflows/render_paper.py) for figures. To rebuild the score table, follow the [scoring guide](workflows/SCORING.md).

The commands use the tracked manifests and verified score CSV from this checkout. Point `--data-root` to the Alderaan cache checkout for structures, poses, labels, and checkpoints. The [file guide](FILES.md) explains each tracked file.
