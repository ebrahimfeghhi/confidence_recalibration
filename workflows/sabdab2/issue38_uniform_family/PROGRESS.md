# Progress through epoch 3 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 3 | 0.01364 | 0.5725 | 69.77% | 65.28% | 45.67% | 0.1967 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 3 | 0.01292 | 0.5032 | 61.68% | 56.49% | 40.60% | 0.1610 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 3 | 0.01301 | 0.5851 | 75.70% | 66.92% | 42.47% | 0.2322 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 3 | 0.01264 | 0.5354 | 67.83% | 60.87% | 38.89% | 0.1801 |

Latest online centered MSE 0.015297; 6,784 real draws; training 19.00s, full Train eval 4.85s, full Val eval 0.69s; estimated remaining 19.6 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
