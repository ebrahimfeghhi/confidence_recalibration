# Progress through epoch 10 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 10 | 0.01736 | 0.5680 | 69.39% | 64.30% | 45.45% | 0.1920 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 10 | 0.01637 | 0.5009 | 61.27% | 56.06% | 40.29% | 0.1564 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 10 | 0.01486 | 0.5882 | 75.40% | 66.04% | 43.67% | 0.2157 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 10 | 0.01525 | 0.5343 | 67.34% | 60.42% | 38.54% | 0.1641 |

Latest online centered MSE 0.014249; 6,784 real draws; training 19.00s, full Train eval 5.04s, full Val eval 0.74s; estimated remaining 16.5 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
