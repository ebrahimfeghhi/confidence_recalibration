# SAbDab2 full-head DockQ percentile, epoch 1

Initialized from shipped Protenix and fitted for one full pass over the five Train seeds. The run uses the existing 768-token crop and rotating-reference schedule, zero-initialized attention pooling, raw-output percentile MSE, and AdamW. Learning rates are 0.0001 for pretrained weights and 0.001 for the new readout, with 20 linear warmup updates.

Cropped training MSE was 0.104767 across 606,060 of 606,210 interface targets. The unchanged crop omitted every scored pair for 150 of 320,250 scheduled poses.

Each scored reference interface has 150 uncropped poses (five seeds × 30 poses). Within-seed ranking uses 30 candidates at a time and averages metrics across seeds. Pooled ranking uses all 150 candidates. Both scorers use the same OST-assigned chain pair on each pose. Interface metrics are averaged within reference, then over references of the same model input, with equal weight per input. First acceptable rank starts at 1 and averages groups with at least one pose above DockQ 0.23.

| Cohort | Ranking | Scorer | Mean top-1 DockQ | Top-1 > 0.23 | Top-1 > 0.49 | Spearman | First acceptable rank ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train (random 500) | Within seed | Shipped iPTM | 0.3986 | 49.21% | 43.46% | 0.0727 | 5.65 |
| Train (random 500) | Within seed | DockQ percentile | 0.4209 | 54.25% | 44.62% | 0.2036 | 4.28 |
| Train (random 500) | Pooled | Shipped iPTM | 0.4432 | 54.63% | 48.69% | 0.1488 | 16.14 |
| Train (random 500) | Pooled | DockQ percentile | 0.4618 | 59.77% | 50.23% | 0.2288 | 13.74 |
| Val | Within seed | Shipped iPTM | 0.4775 | 59.21% | 53.80% | 0.1010 | 5.29 |
| Val | Within seed | DockQ percentile | 0.4727 | 58.54% | 53.13% | 0.1095 | 4.86 |
| Val | Pooled | Shipped iPTM | 0.5227 | 64.27% | 60.30% | 0.1526 | 19.81 |
| Val | Pooled | DockQ percentile | 0.4827 | 59.93% | 54.47% | 0.0924 | 17.77 |

| Cohort | Scored inputs | Percentile MSE | Constant 0.5 MSE |
| --- | ---: | ---: | ---: |
| Train (random 500) | 500/500 | 0.080148 | 0.080253 |
| Val | 363/364 | 0.088768 | 0.082134 |
