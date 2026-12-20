# Progress through epoch 50 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 50 | 0.01799 | 0.5584 | 68.21% | 63.58% | 43.82% | 0.1990 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 50 | 0.01728 | 0.4954 | 60.86% | 55.56% | 38.98% | 0.1778 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 50 | 0.01558 | 0.5687 | 71.49% | 64.58% | 41.39% | 0.2023 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 50 | 0.01556 | 0.5210 | 65.61% | 59.39% | 37.08% | 0.1620 |

Latest online centered MSE 0.014133; 6,784 real draws; training 18.57s, full Train eval 5.03s, full Val eval 0.74s; estimated remaining 0.0 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
