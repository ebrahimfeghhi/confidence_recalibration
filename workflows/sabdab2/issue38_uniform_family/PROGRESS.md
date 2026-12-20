# Progress through epoch 15 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 15 | 0.01396 | 0.5629 | 69.07% | 63.93% | 44.40% | 0.2069 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 15 | 0.01342 | 0.4982 | 61.20% | 56.15% | 39.14% | 0.1764 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 15 | 0.01334 | 0.5742 | 72.87% | 64.65% | 39.15% | 0.2170 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 15 | 0.01276 | 0.5286 | 66.75% | 59.39% | 37.58% | 0.1695 |

Latest online centered MSE 0.014048; 6,784 real draws; training 18.90s, full Train eval 4.88s, full Val eval 0.72s; estimated remaining 14.3 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
