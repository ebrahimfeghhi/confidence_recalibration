# SAbDab2 triangle LoRA and full-head PAE

Epoch 1 is complete for both arms. The figures and training traces were captured on December 15, 2026 at 4:09 AM Pacific. Full-head epoch 2 was in progress. [Run specifications and queue](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/18#issuecomment-7719325457)

## Epoch 1 uncropped evaluation

| Pooled mean top-1 DockQ | Shipped | Triangle LoRA | Full head at 1e-4 |
| --- | ---: | ---: | ---: |
| Val | 0.52267 | 0.52198 | 0.52288 |
| Random-500 Train | 0.44321 | 0.45611 | 0.45236 |

Full-head PAE advanced first on the queue's primary metric, with a Val top-1 DockQ lead of 0.00090. Each input contributes five seeds with 30 poses per seed. Ranking averages across reference interfaces and gives each input equal weight. Val ranking covers 363 scored inputs out of 364 evaluated inputs.

- [Val ranking and uncropped PAE](val-epoch1.png)
- [Random-500 Train ranking and uncropped PAE](train-epoch1.png)
- [Evaluation metrics and full-precision queue decision](metrics.json)

## Cropped training loss

The two arms use the same 768-token crop mapping and batch schedule. Epoch 1 mean PAE was **2.56328** for LoRA and **2.56339** for full head. The full-head snapshot includes epoch 2 through update 182. Each curve averages the poses seen so far in its own epoch.

- [Triangle LoRA training curve](lora-cropped-loss.png)
- [Full-head PAE training curve](full-head-cropped-loss.png)
- [Logged cropped training loss](cropped-loss.csv)

## Full-head epoch 2

The shipped Protenix checkpoint has uncropped Val PAE **2.71688** on the same 364 inputs, 502 references, and 75,300 pose/reference pairs. The plot uses the same pose and reference keys for all checkpoints.

| Split | Epoch 1 PAE | Epoch 2 PAE | Epoch 1 pooled top-1 DockQ | Epoch 2 pooled top-1 DockQ |
| --- | ---: | ---: | ---: | ---: |
| Val | 2.69155 | 2.68767 | 0.52288 | 0.51983 |
| Random-500 Train | 2.53703 | 2.51768 | 0.45236 | 0.45763 |

[Uncropped Val PAE by checkpoint](val-pae-by-epoch.png) · [Plot data](val-pae-by-epoch.csv) · [Full ranking metrics](metrics.json)

[Random-500 Train by checkpoint](train-by-epoch.png) compares uncropped PAE and pooled ranking on the same 137,700 pose/reference pairs, including matched earlier checkpoints. [Plot data](train-by-epoch.csv)
