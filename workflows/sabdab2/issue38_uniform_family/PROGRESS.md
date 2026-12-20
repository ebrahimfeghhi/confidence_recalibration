# Progress through epoch 5 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 5 | 0.01332 | 0.5725 | 70.14% | 65.37% | 45.54% | 0.1976 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 5 | 0.01275 | 0.5064 | 62.40% | 56.94% | 40.45% | 0.1681 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 5 | 0.01303 | 0.5879 | 75.15% | 67.23% | 43.66% | 0.2333 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 5 | 0.01243 | 0.5378 | 67.74% | 61.47% | 40.00% | 0.1881 |

Latest online centered MSE 0.014705; 6,784 real draws; training 18.97s, full Train eval 4.93s, full Val eval 0.74s; estimated remaining 18.6 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
