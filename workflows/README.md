# Confidence-head workflows

Run from this checkout on Alderaan. Training and diagnostics default to the tracked [manifests](manifests) and [verified score table](../results/results459_chain_pair_iptm.csv). The data checkout holds the pose banks, labels, checkpoints, and paper inputs.

```bash
PY=/home/ebrahim/Protenix/.venv/bin/python
DATA=/home/ebrahim/confidence_recalibration/extra_training
```

## Train

```bash
"$PY" -BI workflows/train.py pae --data-root "$DATA" --cards 4,7 --lambda 0.1
"$PY" -BI workflows/train.py pae --data-root "$DATA" --cards 0,1 --lambda 1 \
  --centred-pae-only --manifest workflows/manifests/centred_pae_train80.csv
```

These commands preview the run. Add `--execute` once the named cards are free. Checkpoints and logs go to `workflows/runtime/training/runs/` in this checkout.

- **PAE** uses stock PAE over all valid pairs in a shared 256-token crop. Set λ to 0, 0.1, or 1. The existing trained runs are `psuwh4`, `aew5x4`, and `4atrhq`. The original λ=0.1 run resumed after an epoch with TF32 disabled. New launches enable TF32 from step one.
- **Centred PAE only** uses `--centred-pae-only` with a positive λ. The trainer draws eight sibling poses from each seed and matches their centred expected PAE to centred aligned errors. It logs standard PAE with training weight zero. Use the original manifest for a matched comparison with `4atrhq`.
- **Trunk-pair masking** uses `--trunk-pair-drop 0.2` with any PAE arm. It drops the cached pair features for each sampled blueprint as a group during training. Protenix keeps the pose-derived distance features.
- **Dead operations** are frozen and skipped in every fresh run. The trainer verifies the shipped head's nine triangle operations and one pair transition on the configured kernels before building AdamW. Resuming an earlier arm verifies its eight candidate operations against the loaded checkpoint. It removes only verified dead parameters from AdamW and restores the surviving moments by name.
- **Crops** are built by [build_crop_pool_abag.py](build_crop_pool_abag.py). From `$DATA`, run it with `--skip 9mx1,4zto,9q5m --out /tmp/confidence-crop-pool`.

New runs use [the full-seed training manifest](manifests/centred_pae_train80_full_seeds.csv), which lists 15 cached seeds for each of the 365 included structures after the standard exclusions. Resuming a run uses the manifest recorded beside its checkpoint. Use `--manifest` to supply the original file if the checkpoint has moved.

*The three epoch-10 runs used the [original training manifest](manifests/centred_pae_train80.csv). It listed 15 seeds for 349 structures and one seed for 16 structures, for 5,251 blueprints. The other cached seeds for those 16 were available for evaluation and were outside the training population.*

## Compare saved heads

```bash
"$PY" -BI workflows/diagnose.py run --data-root "$DATA" \
  --output-dir /tmp/confidence-diag200 --gpu 1
```

The shipped head and the three epoch-10 heads (λ = 0, 0.1, and 1.0) each score the same 30 uncropped poses per blueprint. The default plan reproduces the original 200-structure comparison. To cover the whole training structure set, add `--plan workflows/manifests/diag365_plan.csv --expected-blueprints 365` and use a fresh output directory.

The full plan preserves the original 200 seeds. For each other structure, it takes the first eligible training seed in ascending SHA-256 order of `structure/seed`. Eligibility requires cached trunk and label files and complete pose IDs in the verified score table. The plan includes every recorded reference interface for each chosen blueprint. The diagnostic reports interfaces with no native contact separately.

Use `--arms` to distribute checkpoints across free cards. Then run the `summarize` stage with the same plan and output directory. The `check` stage validates the plan and DockQ coverage on CPU. The summary weights structures equally. Within each structure, selection metrics average over its eligible reference interfaces. The ipTM cell for each pose comes from the same model chain pair as its verified DockQ. Evaluation skips operations only after verifying zero residuals on the loaded checkpoint.

```bash
"$PY" -BI workflows/plot_diagnostics.py \
  --by-blueprint /tmp/confidence-diag200/by_blueprint.csv \
  --stem /tmp/diagnostic-comparison
```

The plot shows the mean and structure-bootstrap interval for each head in the original metric units. Use `--reference lam0` to measure paired changes against ordinary PAE fine-tuning. The 365-structure result measures performance on training complexes at one seed per structure.

For repeated seeds, use `--plan workflows/manifests/diag1063_plan.csv --expected-blueprints 1063 --expected-structures 365`. The plan adds the next two eligible seeds in the same hash order for the 349 structures with multiple seeds in the original training manifest. The other 16 contribute their one training seed. Large inputs use smaller pose batches, with the centred metrics still computed over all 30 poses and the intersection of their validity masks.

The multi-seed summary first averages interfaces within a blueprint and then blueprints within a structure. Each of the 365 structures receives equal weight. Spearman uses only interface groups with defined ranks for every included head. Plot `by_structure.csv` with `plot_diagnostics.py --by-structure` to bootstrap over structures.

To add the 20% trunk-pair-dropout head, run the same plan with `--arms pair-drop20 --pair-dropout-checkpoint <epoch-10-head>`. Include `pair-drop20` with the original four names in the summary command. Use the same output directory and plan.

## Scores and Paper V2

- The consolidated score table is `$DATA/analysis/results459_chain_pair_iptm.csv`. [Scoring and verification](SCORING.md) explains the chain mapping and how to rebuild the table.
- Render the figures with the commands below. The default render uses the verified CSV for Figure 1 and the rebuilt agreement table for Figure 2. Figure 3 reads the published cross-blueprint cases and scores.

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

To refresh Figure 3 after changing agreement, run [rebuild_figure3.py](paper/rebuild_figure3.py) with the updated Figure 2 table. It selects the cases and verifies agreement on CPU. Pass its `figure3_cases_xagree.csv` to [score_figure3.py](paper/score_figure3.py) with a free GPU. Render from the new case and score tables using `--fig3-cases` and `--fig3-scores`.

The [runtime](runtime) contains the shared Python modules. [Manifests](manifests) holds the frozen cohort snapshots. Figure generation and its geometry helpers live in [paper](paper). The [archive index](../archive/README.md) points to past experiments.
