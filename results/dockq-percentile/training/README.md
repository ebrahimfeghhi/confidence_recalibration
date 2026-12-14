# DockQ percentile training code

This directory preserves the workflow tree used for the published checkpoint snapshot. [`restore.sh`](restore.sh) checks out the [public base commit](https://github.com/ebrahimfeghhi/confidence_recalibration/commit/98194df88feaab6893261db1563b812084a6a06d), applies [`runtime.patch`](runtime.patch), and copies in the archived modules from [`source/`](source/). The restored workflow tree matches the experiment revision `09e76bb18ef0831d8bbd1e2b79dd78a5506de6da`. It lives in a separate checkout from the active trainer.

## Recipe

- **Target.** Rank each pose’s DockQ within its reference interface across all 15 seeds and 30 poses per seed. Average the ranks of ties and scale with `(rank - 1) / (n - 1)`. Rows with no native interface contact have no target.
- **Readout.** Pool the final pair features in both directions between the predicted chains assigned to that interface. A shared linear attention layer starts with zero weights, which gives uniform pooling over the visible pairs. A second linear layer maps the pooled features to a raw scalar.
- **Optimization.** Fine-tune the active confidence head and the new readout at learning rate `1e-3`, with 20 warmup updates. The objective is mean squared error on the raw percentile predictions. Standard PAE has weight zero.
- **Sampling.** Each optimizer update groups up to six complexes, with four or five seeds per complex and ten poses per seed. The sampler alternates four- and five-seed sweeps and covers the full 450-pose bank once in ten sweeps. A shared 256-token crop is selected from the pool to preserve scorable interface pairs.
- **Evaluation.** Score uncropped saved poses on fixed [evaluation plans](plans/). Each plan includes 30 poses per sampled seed, and may sample fewer than 15 seeds per complex. One checkpoint evaluation milestone is ten sampler sweeps, or one full pass.

## Restore and launch

```bash
bash results/dockq-percentile/training/restore.sh /path/to/new-dockq-checkout
cd /path/to/new-dockq-checkout

python -BI workflows/run_dockq_milestones.py \
  --data-root /path/to/experiment-data \
  --scores /path/to/original-scored-poses.csv \
  --plans /path/to/main-checkout/results/dockq-percentile/training/plans \
  --work /path/to/new-run-output \
  --cards 1,4,7 --epochs 100 --eval-every 10 --lr 1e-3
```

The command above checks the plan joins. Append `--execute` to launch after selecting the available GPU IDs. These arguments request ten full passes with uncropped evaluation after each pass.

Use the experiment’s original cache and labels under `training/fold/`, crop pool, and preparation files under the data root. The restored launcher also expects the historical Protenix environment and weights. The legacy launcher and scorer reference `/home/ebrahim/Protenix/.venv` and `/home/ebrahim/checkpoint`, respectively. Update those paths in the restored copy if using a different machine. The cache, weights, and score table are external inputs. The original score table used for the published snapshot has SHA-256 `391d529ef9d2f17f180378f24b4216e44a6e46cb86c2489d0ed48ff180948888`.

## Source guide

| Path | Purpose |
| --- | --- |
| [Milestone launcher](source/workflows/run_dockq_milestones.py) | Training, checkpoint resume, and periodic uncropped evaluation. |
| [Percentile targets](source/workflows/runtime/phases/dockq_percentile_targets.py) and [readout](source/workflows/runtime/phases/dockq_percentile_readout.py) | Pose-specific chain-pair targets and masked attention pooling with raw-output MSE. |
| [Coverage sampler](source/workflows/runtime/phases/dockq_coverage_sampler.py) and [crop prefetch](source/workflows/runtime/phases/crop_prefetch.py) | Full-pool pose scheduling, interface visibility checks, and crop loading. |
| [Evaluator](source/workflows/dockq_percentile_eval.py), [checkpoint reports](source/workflows/dockq_checkpoint_reports.py), and [loss reports](source/workflows/runtime/phases/dockq_loss_report.py) | Uncropped scoring, selection metrics, and curve generation. |
| [Regression tests](source/workflows/runtime/phases/test_dockq_coverage_sampler.py) and [shared-runtime tests](source/workflows/runtime/phases/test_within_seed_pae_rank.py) | CPU checks preserved with the workflow revision. |
| [Runtime patch](runtime.patch) | Historical wiring in the shared trainer, readouts, launcher, and diagnostic tools. |
