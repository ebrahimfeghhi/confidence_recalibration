# DockQ percentile experiment

This in-progress snapshot includes uncropped train and validation evaluations through epoch 70 and cropped training loss through epoch 80. The DockQ-only head was fine-tuned from shipped Protenix with raw-output percentile MSE at a learning rate of `1e-3`. The two PAE + DockQ arms are queued.

## Validation at epoch 70

| Metric | DockQ-only head | Shipped iPTM |
| --- | ---: | ---: |
| Spearman across seeds | 0.211 | 0.197 |
| Mean selected DockQ | 0.486 | 0.511 |
| Fraction above DockQ 0.23 | 63.4% | 67.8% |
| Fraction above DockQ 0.49 | 55.0% | 59.6% |
| Mean first acceptable rank ↓ | 39.9 | 44.0 |

DockQ percentile MSE was 0.1005 versus 0.0819 for the constant-0.5 predictor on the same targets.

## Files

| File | Contents |
| --- | --- |
| [Validation metrics](validation_checkpoint_metrics.png) | Uncropped validation selection and percentile loss at each completed checkpoint. |
| [Train metrics](train_checkpoint_metrics.png) | The same metrics on the fixed uncropped training cohort. |
| [Training loss plot](training_loss.png) and [CSV](training_loss.csv) | Per-epoch training MSE and the constant-0.5 reference on each epoch’s targets. |
| [Checkpoint metrics CSV](checkpoint_metrics.csv) | The values and cohort counts behind the train and validation plots. |

## Evaluation

The fixed train and validation sets contain 1,063 and 1,296 blueprints, respectively, with 30 uncropped poses per blueprint. Selection pools all evaluated seeds within each interface. Metrics are averaged within complex and then across complexes. First acceptable rank starts at 1 and includes only interfaces with a pose above DockQ 0.23.

Percentile targets are average ranks of DockQ over each interface’s full pose pool. The score table used for this snapshot has SHA-256 `391d529ef9d2f17f180378f24b4216e44a6e46cb86c2489d0ed48ff180948888`.
