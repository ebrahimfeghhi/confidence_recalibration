# Progress through epoch 30 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 30 | 0.01341 | 0.5733 | 70.14% | 65.18% | 44.63% | 0.2093 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 30 | 0.01252 | 0.5058 | 61.92% | 56.95% | 40.19% | 0.1752 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 30 | 0.01297 | 0.5865 | 75.01% | 64.97% | 42.59% | 0.2271 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 30 | 0.01266 | 0.5327 | 67.26% | 59.76% | 38.64% | 0.1849 |

Latest online centered MSE 0.014307; 6,784 real draws; training 18.72s, full Train eval 5.07s, full Val eval 0.75s; estimated remaining 8.2 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
