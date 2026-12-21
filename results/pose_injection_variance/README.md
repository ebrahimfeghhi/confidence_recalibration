# Pose-specific variation at each confidence head layer

![Within-seed variance share](pose_injection_variance_by_layer.png)

This figure recreates the original 50-interface experiment from the earlier dataset, with 15 trunk seeds and 15 diffusion poses per seed. For each interface and representation element, total variance across poses and seeds is partitioned into within-seed and between-seed sums of squares. Each displayed bar is the mean across interfaces of the within-seed sum of squares divided by the total within-interface sum of squares. The DockQ reference and iPTM bar use the same decomposition of their scalar scores.

The raw and one-hot binned distance representations have within-seed variance shares of 66.2% and 78.8%, respectively. The pair representation immediately after both additive pose-injection projections has an 8.3% share. The four Pairformer blocks remain around 8–10%, followed by 16.7% at the PAE logits and 13.8% for iPTM. The injected pair representation contains the pre-existing trunk contribution, so the variance shares describe relative contributions in each representation; they do not establish the absolute amount of geometric information preserved or a causal effect of the projection weights alone.

`layer_sibling_share.csv` is the unchanged original report from [commit 4df34c622](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/4df34c622/extra_training/analysis/layer_sibling_share), with SHA256 `7e2d6bb395b0dc374a7fce91bb94b0e91a83ec7cef3f5f776fd5259a31995d1c`. The original diagnostic implementation is [layer_sibling_share.py](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/4df34c622/extra_training/run_logging/layer_sibling_share.py). The cohort predates the current SAbDab2 Train/Val/Test split.

Run `python plot.py` to recreate the PNG from the CSV.
