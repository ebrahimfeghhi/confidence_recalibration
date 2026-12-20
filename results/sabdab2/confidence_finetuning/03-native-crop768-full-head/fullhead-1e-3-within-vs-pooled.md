# Full-head PAE at 1e-3

All evaluated poses were uncropped. Within-seed ranking picks the highest iPTM among each seed's 30 poses, then averages the five selections. Pooled ranking picks once from all 150 poses per interface. The oracle makes the same picks using the highest DockQ. Fractions count selected poses strictly above each threshold. The aggregation averages interfaces within each reference, then references within a model input, and gives each scored input equal weight.

## Val

363 of 364 Val inputs have scored interfaces.

| Checkpoint | Within-seed mean DockQ | Within >0.23 | Within >0.49 | Pooled mean DockQ | Pooled >0.23 | Pooled >0.49 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped | 0.478 | 59.2% | 53.8% | 0.523 | 64.3% | 60.3% |
| Epoch 1 | 0.476 | 59.4% | 53.5% | 0.518 | 64.9% | 59.1% |
| Epoch 2 | 0.477 | 59.6% | 53.6% | 0.522 | 65.0% | 59.8% |
| Epoch 2.5 | 0.475 | 59.4% | 53.5% | 0.523 | 65.6% | 60.4% |
| Epoch 3 | 0.474 | 59.2% | 53.2% | 0.521 | 65.0% | 59.7% |
| Epoch 3.5 | 0.473 | 58.9% | 53.1% | 0.522 | 65.1% | 59.7% |
| Epoch 4 | 0.474 | 59.2% | 53.3% | 0.522 | 65.1% | 60.0% |
| Oracle | 0.566 | 69.8% | 59.9% | 0.657 | 82.4% | 69.4% |
| Epoch 4 minus shipped | -0.0033 | +0.01 pp | -0.49 pp | -0.0011 | +0.86 pp | -0.26 pp |
| Oracle minus epoch 4 | +0.0914 | +10.55 pp | +6.63 pp | +0.1352 | +17.26 pp | +9.32 pp |

## Random-500 Train

All 500 fixed Train inputs have scored interfaces. Saved matching Train reports start at epoch 2.5.

| Checkpoint | Within-seed mean DockQ | Within >0.23 | Within >0.49 | Pooled mean DockQ | Pooled >0.23 | Pooled >0.49 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shipped | 0.399 | 49.2% | 43.5% | 0.443 | 54.6% | 48.7% |
| Epoch 2.5 | 0.432 | 57.3% | 44.9% | 0.492 | 64.6% | 52.5% |
| Epoch 3 | 0.432 | 57.6% | 44.7% | 0.489 | 64.4% | 51.7% |
| Epoch 4 | 0.438 | 58.6% | 45.7% | 0.501 | 65.7% | 54.5% |
| Oracle | 0.513 | 67.1% | 51.7% | 0.620 | 79.2% | 66.6% |
| Epoch 4 minus shipped | +0.0393 | +9.36 pp | +2.28 pp | +0.0576 | +11.08 pp | +5.86 pp |
| Oracle minus epoch 4 | +0.0755 | +8.50 pp | +5.98 pp | +0.1194 | +13.45 pp | +12.05 pp |

