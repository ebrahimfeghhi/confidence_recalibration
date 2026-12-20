# Progress through epoch 45 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 45 | 0.01347 | 0.5723 | 70.23% | 64.76% | 45.88% | 0.2057 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 45 | 0.01266 | 0.5066 | 62.22% | 56.76% | 40.34% | 0.1808 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 45 | 0.01302 | 0.5863 | 74.94% | 65.72% | 43.36% | 0.2238 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 45 | 0.01264 | 0.5340 | 67.32% | 60.15% | 38.73% | 0.1830 |

Latest online centered MSE 0.014106; 6,784 real draws; training 18.57s, full Train eval 5.05s, full Val eval 0.74s; estimated remaining 2.0 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
