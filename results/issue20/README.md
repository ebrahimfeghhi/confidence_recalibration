# Val ranking gains by Train antigen similarity

This analysis uses the frozen SAbDab2 v0.3.0 Val split and the antigen neighbor screen from [issue #20](https://github.com/ebrahimfeghhi/confidence_recalibration/issues/20). Each prediction row uses the saved pose-specific chain mapping. All three checkpoints share the identical 502 references and 75,300 reference–seed–pose keys. One input has no scorable interface. One additional input has constant DockQ in every seed and contributes to top-1 only.

The primary comparison is the change in within-seed Spearman from shipped to full-head PAE at learning rate 1e-3, epoch 4. Its high-minus-low TM-bin difference is −0.0444 with a 95% Oxford-cluster bootstrap interval of [−0.1433, +0.0705]. Neither weighting scheme gives a clear positive similarity advantage on any of the three ranking outcomes.

![Paired gains versus TM-score](antigen-tm-paired-gains.png)

## Files

| File | Contents |
| --- | --- |
| `SAbDab2_Val_neighbors.csv` | Structural and sequence similarity metadata supplied in issue #20 |
| `analyze.py` | Frozen-manifest checks, matched metrics, and cluster bootstrap |
| `plot.py` | Figure generation from the per-input results |
| `per-input.csv` | Similarity, cluster, baselines, gains, and valid group counts by input and checkpoint |
| `bin-summary.csv` | Counts, rankings, and DockQ baselines by TM bin |
| `cluster-bootstrap.csv` | High-minus-low differences with 95% intervals and leave-one-cluster ranges |
| `analysis.json` | Manifest checksum, prediction filenames, and bootstrap settings |
| `antigen-tm-paired-gains.png` | Continuous TM-score plot |

## Reproduce from existing outputs

Run from this directory with Python 3.10+ and NumPy, pandas, and Matplotlib. On Alderaan, set `READY` to the `extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready` directory in the training checkout. The commands read the manifest and existing uncropped Val CSVs.

```sh
NATIVE="$READY/native-train"

python analyze.py \
  --manifest "$READY/first-run/manifest.json" \
  --neighbors SAbDab2_Val_neighbors.csv \
  --full-1e3 "$NATIVE/crop768-epochs3/checkpoints/val_epoch04.csv" \
  --full-1e4 "$NATIVE/crop768-full-head-lr1e-4-epoch1/checkpoints-epochs2-adam/val_epoch02.csv" \
  --lora "$NATIVE/crop768-triangle-lora-epochs2/checkpoints/val_epoch01.csv" \
  --output reproduced

python plot.py reproduced/per-input.csv reproduced/antigen-tm-paired-gains.png
```
