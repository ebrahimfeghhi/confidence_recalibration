# Progress through epoch 40 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 40 | 0.01635 | 0.5574 | 67.66% | 63.34% | 44.87% | 0.2015 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 40 | 0.01569 | 0.4958 | 60.76% | 55.78% | 39.11% | 0.1717 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 40 | 0.01473 | 0.5730 | 72.64% | 64.39% | 42.68% | 0.2104 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 40 | 0.01457 | 0.5247 | 66.17% | 59.66% | 38.45% | 0.1678 |

Latest online centered MSE 0.013191; 6,784 real draws; training 18.74s, full Train eval 4.98s, full Val eval 0.74s; estimated remaining 4.1 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
