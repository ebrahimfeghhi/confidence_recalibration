# Progress through epoch 35 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 35 | 0.01380 | 0.5757 | 70.70% | 65.67% | 46.15% | 0.2106 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 35 | 0.01289 | 0.5051 | 62.38% | 56.95% | 39.67% | 0.1815 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 35 | 0.01324 | 0.5812 | 73.73% | 65.75% | 40.79% | 0.2201 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 35 | 0.01314 | 0.5307 | 67.07% | 60.35% | 37.32% | 0.1768 |

Latest online centered MSE 0.014511; 6,784 real draws; training 18.63s, full Train eval 5.06s, full Val eval 0.74s; estimated remaining 6.1 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
