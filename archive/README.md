# Historical experiments

The remaining archive contains benchmark and diffusion-commit tools and their recorded outputs.
The active training, scoring, and paper workflows start in [workflows](../workflows/README.md).

The original 7txw analysis, steering, ConforNet, and ESM experiments and the confident-decoy JSON
backup are preserved at commit `f9c84551`. The old one-run training wrappers and superseded
data-preparation helpers are also available at that revision.

To inspect one file, use `git show f9c84551:<original-repository-path>`. To reproduce an experiment
with its original file layout, use `git worktree add --detach /tmp/confidence-history f9c84551`.
The [historical training inventory](../extra_training/docs/archive_index.json) records the run IDs,
arguments, and environment used by the old launch wrappers.
