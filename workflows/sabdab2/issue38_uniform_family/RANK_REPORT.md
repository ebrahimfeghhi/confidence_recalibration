# First acceptable pose rank backfill for issue #38

Every checkpoint from shipped epoch 0 to fixed final epoch 50 was re-evaluated on the same full original 450-pose pools. Evaluation only, no optimizer updates. All recomputed top-1 identities, native DockQ outcomes and winner scores match the original evaluation exactly. Folding was restored and new exports verified on each project GPU.

Rank 1 denotes the highest scored pose. The first acceptable pose has native DockQ ≥0.23. Exclude reference interfaces without an acceptable candidate (904 Train and 129 Val); inclusion is fixed across checkpoints. Aggregate equal interfaces within reference, references within input, and equal inputs within family when applying equal-family weights. Lower values are better.

| Split | Weighting | Shipped rank | Epoch 50 rank | Difference [paired group-bootstrap 95% CI] |
|---|---|---:|---:|---:|
| Train | equal_family | 42.98 | 37.78 | -5.20 [-8.60, -2.39] |
| Train | equal_input | 39.70 | 33.97 | -5.72 [-6.84, -2.97] |
| Val | equal_family | 37.90 | 32.82 | -5.08 [-11.64, +0.01] |
| Val | equal_input | 55.27 | 48.11 | -7.15 [-11.25, -1.64] |

The final model improves the mean first-acceptable rank even though the top-1 metrics in the fixed final-checkpoint comparison deteriorate. The paired intervals resample merged groups 10,000 times. They compare the fixed epoch-50 checkpoint with shipped, without selecting a checkpoint based on held-out results.

Rank computation took 4.68 minutes. The second GPU drain was slower because all three cards were executing large structure exports; total wall pause request to last resumed worker 9.51 minutes. All original worker parents and the 20-seed stop guard were preserved. Verified new exports: {'3': {'fold_count_delta': 2, 'new_exporter_pids': [2870563, 2886343], 'worker_state': 'S'}, '4': {'fold_count_delta': 2, 'new_exporter_pids': [2870750], 'worker_state': 'R'}, '7': {'fold_count_delta': 2, 'new_exporter_pids': [2870719], 'worker_state': 'R'}}. Peak sampled account CPU 4.5 cores, RAM 110.0 GB; minimum free host CPU 263.8 cores.

[All metrics including rank](metrics.csv) · [Train curves](train_learning_curves.png) · [Val curves](val_learning_curves.png) · [Online loss](online_loss.png)
