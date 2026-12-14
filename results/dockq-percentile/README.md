# DockQ percentile experiment

The confidence head was fine-tuned from shipped Protenix to predict each pose’s DockQ percentile within its interface. It improved single-seed rank correlation on the comparison complexes. Shipped iPTM selected better poses on average when pooling seeds.

- [Training code and recipe](training/) preserves the trainer, sampler, readout, and evaluation plans in a separate checkout.
- [Findings](FINDINGS.md) summarizes the seed-budget comparison and what the loss revealed.

## Published snapshot after seven full passes

| Metric | DockQ percentile head | Shipped iPTM |
| --- | ---: | ---: |
| Pooled Spearman | 0.211 | 0.197 |
| Mean selected DockQ | 0.486 | 0.511 |
| Fraction above DockQ 0.23 | 63.4% | 67.8% |
| Fraction above DockQ 0.49 | 55.0% | 59.6% |
| Mean rank of first acceptable pose ↓ | 39.9 | 44.0 |

Percentile MSE was 0.1005 versus 0.0819 for the constant-0.5 predictor on the same targets. The fitted and comparison cohorts contain 1,063 and 1,296 sampled seeds, respectively, with 30 uncropped poses each. Selection pools the sampled seeds within each interface. Metrics are averaged within complex and then across complexes. First acceptable rank starts at 1 and includes interfaces with at least one pose above DockQ 0.23.

## Saved plots and data

| File | Contents |
| --- | --- |
| [Comparison checkpoint plot](validation_checkpoint_metrics.png) | Uncropped selection metrics and percentile loss on the comparison complexes. |
| [Fitted checkpoint plot](train_checkpoint_metrics.png) | The same metrics on the complexes used to fit the head. |
| [Cropped loss plot](training_loss.png) and [CSV](training_loss.csv) | Training MSE and the constant-0.5 reference through eight full passes. |
| [Checkpoint metrics CSV](checkpoint_metrics.csv) | The values and cohort counts behind the checkpoint plots. |

The archived plots and CSVs use ten sampler epochs per full pass. The checkpoint marked epoch 70 is seven full passes.
