# Progress through epoch 25 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 25 | 0.01329 | 0.5776 | 71.21% | 65.44% | 46.43% | 0.2178 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 25 | 0.01255 | 0.5098 | 62.71% | 57.31% | 40.83% | 0.1891 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 25 | 0.01291 | 0.5849 | 74.36% | 66.29% | 42.45% | 0.2330 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 25 | 0.01269 | 0.5348 | 67.17% | 60.90% | 38.64% | 0.1907 |

Latest online centered MSE 0.014709; 6,784 real draws; training 19.07s, full Train eval 4.86s, full Val eval 0.73s; estimated remaining 10.3 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
