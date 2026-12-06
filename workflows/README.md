# Confidence-head workflows

Run from this checkout on Alderaan. Training and diagnostics default to the tracked [manifests](manifests) and [verified score table](../results/results459_chain_pair_iptm.csv). The data checkout holds the pose banks, labels, checkpoints, and paper inputs.

```bash
PY=/home/ebrahim/Protenix/.venv/bin/python
DATA=/home/ebrahim/confidence_recalibration/extra_training
```

## Train

```bash
"$PY" -BI workflows/train.py pae --data-root "$DATA" --cards 4,7 --lambda 0.1
"$PY" -BI workflows/train.py ranking --data-root "$DATA" --cards 4,7 \
  --rank-weight "$RANK_WEIGHT" --inputs-dir /tmp/confidence-ranking-inputs
```

These commands preview the run. Add `--execute` once the named cards are free. Checkpoints and logs go to `workflows/runtime/training/runs/` in this checkout.

- **PAE** uses stock PAE over all valid pairs in a shared 256-token crop. Set λ to 0, 0.1, or 1. The existing trained runs are `psuwh4`, `aew5x4`, and `4atrhq`. The original λ=0.1 run resumed after an epoch with TF32 disabled. New launches enable TF32 from step one.
- **Ranking** adds centred DockQ regression over all 30 siblings per blueprint. It uses the pose-specific model chains and checks that the selected crop retains every scored chain. Set the ranking weight explicitly. Use `--grad-norm-every 1` to check both gradients in a smoke test.
- **Crops** are built by [build_crop_pool_abag.py](build_crop_pool_abag.py). From `$DATA`, run it with `--skip 9mx1,4zto,9q5m --out /tmp/confidence-crop-pool`.

## Evaluate 200 blueprints

```bash
"$PY" -BI workflows/diagnose.py run --data-root "$DATA" \
  --output-dir /tmp/confidence-diag200 --gpu 1
```

The shipped, λ=0.1, and λ=1.0 heads each score 30 uncropped poses on the same 200 blueprints. Read `summary.csv` for equal-blueprint averages and `by_blueprint.csv` for paired comparisons. Use `--arms` to distribute checkpoints across free cards, then run the `summarize` stage with the same output directory. The `check` stage validates the plan and DockQ coverage on CPU.

## Scores and Paper V2

- The consolidated score table is `$DATA/analysis/results459_chain_pair_iptm.csv`. [Scoring and verification](SCORING.md) explains the chain mapping and how to rebuild the table.
- Render the figures with the commands below. The default render uses the verified CSV for Figure 1 and the rebuilt agreement table for Figure 2. Figure 3 is selected explicitly with `--figures 3`.

```bash
"$PY" -BI workflows/render_paper.py --source-root "$(dirname "$DATA")" \
  --output-dir /tmp/confidence-paper --figures 1 \
  --fig1-verified-scores "$DATA/analysis/results459_chain_pair_iptm.csv"
```


Rebuild Figure 2's agreement inputs on CPU, then point the renderer at the new table.

```bash
"$PY" -BI workflows/paper/rebuild_figure2.py --source-root "$(dirname "$DATA")" \
  --corrected-scores results/results459_chain_pair_iptm.csv --output-dir /tmp/figure2-inputs
"$PY" -BI workflows/render_paper.py --source-root "$(dirname "$DATA")" \
  --output-dir /tmp/confidence-paper --figures 2 \
  --fig2-agreement /tmp/figure2-inputs/pose_agreement_free15_fig2.csv.gz
```

Figure 3's existing render uses the saved cross-blueprint cases and checks their exact model pairs. Rebuild case selection and cross-blueprint scores when the agreement inputs change.

The [runtime](runtime) contains the shared Python modules. [Manifests](manifests) holds the frozen cohort snapshots. Figure generation and its geometry helpers live in [paper](paper). The [archive index](../archive/README.md) points to past experiments.
