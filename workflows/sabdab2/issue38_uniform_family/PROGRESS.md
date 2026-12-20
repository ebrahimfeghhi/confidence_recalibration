# Progress through epoch 20 of 50

Every completed epoch includes the full Train and Val interface pools. Equal-family and equal-input weighting are reported independently. Epoch 0 is shipped iPTM.

| Split | Weighting | Epoch | Centered MSE | Mean top-1 DockQ | ≥0.23 | ≥0.49 | ≥0.80 | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train | Equal family | 0 | 0.01504 | 0.5787 | 70.52% | 65.76% | 45.19% | 0.2012 |
| Train | Equal family | 20 | 0.01332 | 0.5733 | 70.30% | 65.12% | 45.64% | 0.2129 |
| Train | Equal input | 0 | 0.01363 | 0.5085 | 62.58% | 57.05% | 40.50% | 0.1704 |
| Train | Equal input | 20 | 0.01296 | 0.5074 | 62.31% | 56.95% | 40.45% | 0.1824 |
| Val | Equal family | 0 | 0.01389 | 0.5936 | 74.43% | 67.37% | 44.71% | 0.2407 |
| Val | Equal family | 20 | 0.01296 | 0.5844 | 73.69% | 65.87% | 42.62% | 0.2398 |
| Val | Equal input | 0 | 0.01371 | 0.5411 | 67.15% | 62.32% | 40.11% | 0.1818 |
| Val | Equal input | 20 | 0.01228 | 0.5323 | 66.91% | 60.35% | 38.57% | 0.1906 |

Latest online centered MSE 0.014824; 6,784 real draws; training 18.70s, full Train eval 4.87s, full Val eval 0.69s; estimated remaining 12.3 minutes.

[All epoch metrics](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
