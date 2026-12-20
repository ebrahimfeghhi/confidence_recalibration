# SAbDab2 confidence-head fine-tuning

Original five seeds × 30 poses per input. Uncropped ranking uses the saved chain-matched DockQ and iPTM and equal input weights. Train evaluations distinguish the original headroom-selected 500, random 500, held-out seed and full Train; Val is the existing 364-input validation split (363 scoreable). Do not compare different cohorts as if they were paired. No official Test metrics are included.

Collected 56 checkpoint metric records across 10 run configurations. The original report JSON is preserved and additional within-seed scores are recomputed from saved complete 30-pose groups where available.

[All checkpoint metrics](all_checkpoint_metrics.csv) · [All training loss](all_training_loss.csv) · [Run manifest](run_manifest.json)

| Run | Status |
|---|---|
| [PyTorch, 256-token crop, pose injection + PAE LayerNorm/readout](01-pytorch-crop256-pose-readout/README.md) | Superseded after epoch 8 training; Val through epoch 7, Train epoch 5 and matched PAE checks. |
| [Native full confidence head, 256-token crops, standard PAE](02-native-crop256-full-head/README.md) | 18 epochs, Train/Val checks and full Train epochs 12 and 15. |
| [Native full confidence head, 768-token crops, PAE, LR 1e-3](03-native-crop768-full-head/README.md) | Four epochs; fixed headroom Train early, random 500 later, full Val checks including half epochs. |
| [Native 768-token crop, two pose injection modules + PAE LayerNorm/readout](04-native-crop768-pose-readout/README.md) | Three evaluated epochs; fourth epoch partial. |
| [Native full head, standard PAE, train four seeds and hold out one seed per input](05-heldout-one-seed/README.md) | One epoch; held-out seed and training seed subset plus Val. |
| [Pose injection, first pair transition, PAE LayerNorm/readout, 768-token crops](06-first-pair-transition/README.md) | One epoch, random 500 Train and Val. |
| [Full-head DockQ percentile MSE with attention pooling, head LR 1e-4 / new readout 1e-3](07-dockq-percentile/README.md) | One epoch, random 500 Train and Val; crop audit is part of this result. |
| [Triangle LoRA plus pose injection and PAE readout, issue 18](08-triangle-lora/README.md) | Two training epochs with Val at both, random 500 Train at epoch 1; epoch 2 Train CSV incomplete. |
| [Full confidence head, standard PAE, 768-token crops, LR 1e-4, plain Adam](09-full-head-lr1e-4-adam/README.md) | Two completed epochs, random 500 Train and Val; later extension queued but no completed checkpoint result found. |
| [All four native confidence losses, full head, LR 1e-4](10-all-confidence-losses/README.md) | Stopped at half epoch for folding, 160,200 poses; no full epoch Train/Val result. |

Source files for the earlier native confidence-head runs are available on Alderaan; the later experiment branches contain the exact tracked implementations. Outputs shown are the measurements actually completed, including negative and partial runs.

[Shipped Val uncropped PAE baseline](shipped_val_pae_epoch00.json) · [Early native source snapshots](source_snapshots/README.md) · [Matched crop-context diagnostic](crop_context/README.md) · [Parameter movement](weight_movement/README.md).

## Last evaluated Val checkpoint for each arm

| Run | Epoch | Shipped top-1 | Fine-tuned top-1 | Δ | Fine-tuned >0.23 | Pooled Spearman | Within-seed Spearman |
|---|---:|---:|---:|---:|---:|---:|---:|
| [PyTorch, 256-token crop, pose injection + PAE LayerNorm/readout](01-pytorch-crop256-pose-readout/README.md) | 7 | 0.5228 | 0.5182 | -0.0046 | 0.6397 | 0.1705 | 0.1060 |
| [Native full confidence head, 256-token crops, standard PAE](02-native-crop256-full-head/README.md) | 18 | 0.5228 | 0.5136 | -0.0091 | 0.6316 | 0.1274 | 0.0429 |
| [Native full confidence head, 768-token crops, PAE, LR 1e-3](03-native-crop768-full-head/README.md) | 4 | 0.5227 | 0.5215 | -0.0011 | 0.6514 | 0.1596 | 0.0648 |
| [Native 768-token crop, two pose injection modules + PAE LayerNorm/readout](04-native-crop768-pose-readout/README.md) | 3 | 0.5227 | 0.5225 | -0.0001 | 0.6457 | 0.1625 | 0.1059 |
| [Native full head, standard PAE, train four seeds and hold out one seed per input](05-heldout-one-seed/README.md) | 1 | 0.5227 | 0.5194 | -0.0033 | 0.6463 | 0.1650 | 0.0762 |
| [Pose injection, first pair transition, PAE LayerNorm/readout, 768-token crops](06-first-pair-transition/README.md) | 1 | 0.5227 | 0.5225 | -0.0002 | 0.6443 | 0.1596 | 0.1039 |
| [Full-head DockQ percentile MSE with attention pooling, head LR 1e-4 / new readout 1e-3](07-dockq-percentile/README.md) | 1 | 0.5227 | 0.4827 | -0.0400 | 0.5993 | 0.0924 | 0.1095 |
| [Triangle LoRA plus pose injection and PAE readout, issue 18](08-triangle-lora/README.md) | 2 | 0.5227 | 0.5186 | -0.0041 | 0.6416 | 0.1818 | 0.1023 |
| [Full confidence head, standard PAE, 768-token crops, LR 1e-4, plain Adam](09-full-head-lr1e-4-adam/README.md) | 2 | 0.5227 | 0.5198 | -0.0028 | 0.6453 | 0.1719 | 0.0908 |

[Compact checkpoint scorecard](scorecard.csv) includes all complete measurements and explicitly distinguishes Train and Val subsets. The all-confidence run has no Val checkpoint because it was stopped at half an epoch.
