# Native full confidence head, 768-token crops, PAE, LR 1e-3

Four epochs; fixed headroom Train early, random 500 later, full Val checks including half epochs.

[Source reports](records.json) · [Checkpoint metrics](checkpoint_metrics.csv) · [Training loss](training_loss.csv)

The original source report JSON, exact cohort sizes and source hashes are preserved in records.json.

## Figures and supplemental results

- [fullhead-1e-3-train-bootstrap.png](fullhead-1e-3-train-bootstrap.png)
- [fullhead-1e-3-train-within-vs-pooled.png](fullhead-1e-3-train-within-vs-pooled.png)
- [fullhead-1e-3-val-within-vs-pooled.png](fullhead-1e-3-val-within-vs-pooled.png)
- [fullhead-1e-3-within-vs-pooled.md](fullhead-1e-3-within-vs-pooled.md)
- [sabdab2_native_crop768_uncropped_random_train_epoch04.png](sabdab2_native_crop768_uncropped_random_train_epoch04.png)
- [sabdab2_native_crop768_uncropped_val_epoch04.png](sabdab2_native_crop768_uncropped_val_epoch04.png)
- [sabdab2_native_crop768_val_top10_epoch04.png](sabdab2_native_crop768_val_top10_epoch04.png)
- [sabdab2_native_crop768_val_top5_epoch04.png](sabdab2_native_crop768_val_top5_epoch04.png)
