# Issue #34: 51-value neighborhood gradient-boosting experiment

All 2,135 distinct model inputs, 6,784 scored reference interfaces, and 3,052,800 pose-interface rows. Original 15 × 30 candidate bank and exact original grouped Train folds. Shipped baseline exactly reproduced at every interface. No Val, Test, later seeds, GPU work, or new structures. All 55 fits used the same depth-3, 100-iteration HGB hyperparameters, no early stopping, and equal merged-group training weights. No model selection on held-out outer folds.

## Equal-group primary results (222 groups)

| Model | Equal-group ≥0.23 | Mean selected DockQ | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 | Input-weighted ≥0.23 | Input-weighted mean DockQ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 70.52% | 0.5787 | 65.76% | 45.19% | 71.70% | 71.94% | 62.58% | 0.5085 |
| Own iPTM only (raw) | 67.70% | 0.5487 | 62.81% | 39.90% | 70.12% | 70.68% | 61.16% | 0.4931 |
| Own iPTM only (relative) | 71.32% | 0.5804 | 65.47% | 45.72% | 71.86% | 71.94% | 62.76% | 0.5090 |
| Own iPTM only (hybrid) | 69.87% | 0.5766 | 65.52% | 44.52% | 71.71% | 71.95% | 62.48% | 0.5102 |
| Raw 51 | 69.34% | 0.5690 | 65.02% | 43.66% | 71.00% | 71.43% | 65.53% | 0.5240 |
| Relative 51 | 69.54% | 0.5756 | 65.38% | 44.94% | 70.91% | 71.94% | 63.04% | 0.5146 |
| Hybrid 101 | 69.82% | 0.5778 | 65.34% | 45.07% | 71.63% | 72.07% | 62.48% | 0.5128 |
| Hybrid minus own iPTM | 69.18% | 0.5745 | 65.21% | 44.15% | 71.84% | 72.09% | 63.42% | 0.5159 |
| Hybrid minus neighbor iPTM | 70.17% | 0.5756 | 64.99% | 45.81% | 71.04% | 71.91% | 61.56% | 0.5079 |
| Hybrid minus top-10 distance | 69.99% | 0.5764 | 65.53% | 44.72% | 70.78% | 72.05% | 62.49% | 0.5131 |
| Hybrid minus within-seed distance | 70.18% | 0.5774 | 65.83% | 45.48% | 71.17% | 72.39% | 64.19% | 0.5187 |
| Hybrid minus complex mean iPTM | 69.95% | 0.5778 | 66.07% | 44.55% | 71.22% | 72.23% | 62.10% | 0.5112 |

Of the three full representations, Hybrid 101 has the highest observed equal-group acceptable rate, 69.82% versus shipped 70.52%. Paired change -0.69 pp (95% CI [-2.03, +0.47]). All variants are exploratory fixed comparisons; the highest observed row was not chosen via a nested selection procedure.

## Paired top-1 comparisons

| Model | Baseline | Equal-group ≥0.23 change (pp) [95% CI] | Mean selected DockQ change [95% CI] | Groups improved / tied / worse on ≥0.23 | Rescues / losses (interfaces) |
|---|---|---:|---:|---:|---:|
| Own iPTM only (raw) | Shipped iPTM | -2.81 [-4.97, -0.99] | -0.0301 [-0.0463, -0.0163] | 9 / 188 / 25 | 100 / 183 |
| Own iPTM only (relative) | Shipped iPTM | +0.81 [+0.09, +1.66] | +0.0017 [-0.0013, +0.0050] | 10 / 209 / 3 | 17 / 5 |
| Own iPTM only (hybrid) | Shipped iPTM | -0.65 [-2.16, +0.51] | -0.0021 [-0.0070, +0.0019] | 4 / 212 / 6 | 15 / 19 |
| Raw 51 | Shipped iPTM | -1.18 [-3.06, +0.44] | -0.0097 [-0.0242, +0.0018] | 13 / 194 / 15 | 416 / 127 |
| Relative 51 | Shipped iPTM | -0.98 [-2.64, +0.43] | -0.0031 [-0.0119, +0.0051] | 11 / 199 / 12 | 243 / 122 |
| Hybrid 101 | Shipped iPTM | -0.69 [-2.03, +0.47] | -0.0009 [-0.0088, +0.0067] | 12 / 197 / 13 | 154 / 123 |
| Hybrid minus own iPTM | Shipped iPTM | -1.33 [-2.98, +0.01] | -0.0042 [-0.0122, +0.0034] | 10 / 198 / 14 | 250 / 105 |
| Hybrid minus neighbor iPTM | Shipped iPTM | -0.34 [-1.76, +0.94] | -0.0031 [-0.0123, +0.0054] | 14 / 196 / 12 | 123 / 141 |
| Hybrid minus top-10 distance | Shipped iPTM | -0.52 [-1.87, +0.69] | -0.0023 [-0.0098, +0.0050] | 11 / 199 / 12 | 143 / 139 |
| Hybrid minus within-seed distance | Shipped iPTM | -0.34 [-1.92, +1.02] | -0.0013 [-0.0091, +0.0062] | 12 / 202 / 8 | 180 / 76 |
| Hybrid minus complex mean iPTM | Shipped iPTM | -0.56 [-1.83, +0.48] | -0.0010 [-0.0085, +0.0062] | 11 / 200 / 11 | 121 / 120 |
| Raw 51 | Own iPTM only (raw) | +1.63 [+0.25, +3.26] | +0.0204 [+0.0087, +0.0329] | 23 / 189 / 10 | 474 / 102 |
| Relative 51 | Own iPTM only (relative) | -1.78 [-3.34, -0.49] | -0.0048 [-0.0133, +0.0032] | 10 / 196 / 16 | 235 / 126 |
| Hybrid 101 | Own iPTM only (hybrid) | -0.05 [-1.31, +1.35] | +0.0012 [-0.0055, +0.0080] | 13 / 196 / 13 | 152 / 117 |
| Hybrid minus own iPTM | Hybrid 101 | -0.64 [-1.66, -0.02] | -0.0033 [-0.0056, -0.0013] | 3 / 211 / 8 | 164 / 50 |
| Hybrid minus neighbor iPTM | Hybrid 101 | +0.35 [-0.32, +1.17] | -0.0022 [-0.0073, +0.0019] | 9 / 204 / 9 | 71 / 120 |
| Hybrid minus top-10 distance | Hybrid 101 | +0.17 [-0.31, +0.78] | -0.0014 [-0.0042, +0.0013] | 7 / 209 / 6 | 68 / 95 |
| Hybrid minus within-seed distance | Hybrid 101 | +0.36 [-0.89, +1.49] | -0.0004 [-0.0047, +0.0043] | 14 / 200 / 8 | 187 / 114 |
| Hybrid minus complex mean iPTM | Hybrid 101 | +0.13 [-0.18, +0.65] | -0.0000 [-0.0027, +0.0033] | 4 / 213 / 5 | 40 / 70 |

## Outside all #33 pilot groups
575 distinct inputs, 172 groups, 2115 interfaces. The same out-of-fold predictions are evaluated on the restricted population.

| Model | Equal-group ≥0.23 | Mean selected DockQ | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 | Input-weighted ≥0.23 | Input-weighted mean DockQ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 73.12% | 0.6002 | 68.68% | 46.84% | 74.09% | 74.29% | 74.49% | 0.6248 |
| Own iPTM only (raw) | 70.96% | 0.5744 | 65.74% | 41.92% | 72.96% | 73.34% | 73.78% | 0.6095 |
| Own iPTM only (relative) | 73.81% | 0.6008 | 68.11% | 47.27% | 74.20% | 74.29% | 74.86% | 0.6251 |
| Own iPTM only (hybrid) | 72.16% | 0.5959 | 68.10% | 45.76% | 74.03% | 74.23% | 74.02% | 0.6231 |
| Raw 51 | 71.84% | 0.5885 | 67.43% | 44.82% | 73.63% | 74.08% | 73.84% | 0.6199 |
| Relative 51 | 71.61% | 0.5914 | 67.21% | 45.54% | 72.91% | 73.84% | 73.69% | 0.6216 |
| Hybrid 101 | 71.80% | 0.5933 | 67.01% | 45.85% | 73.83% | 74.17% | 73.79% | 0.6219 |
| Hybrid minus own iPTM | 71.11% | 0.5903 | 67.03% | 44.80% | 73.95% | 74.10% | 73.44% | 0.6195 |
| Hybrid minus neighbor iPTM | 72.45% | 0.5919 | 66.92% | 46.42% | 72.90% | 73.84% | 74.20% | 0.6233 |
| Hybrid minus top-10 distance | 72.21% | 0.5929 | 67.32% | 45.39% | 72.53% | 73.88% | 73.87% | 0.6213 |
| Hybrid minus within-seed distance | 72.21% | 0.5943 | 67.84% | 46.27% | 73.25% | 74.64% | 74.20% | 0.6220 |
| Hybrid minus complex mean iPTM | 72.09% | 0.5937 | 68.00% | 45.10% | 73.30% | 74.31% | 73.99% | 0.6231 |

## Excluding the two largest merged groups
918 distinct inputs, 220 groups, 3081 interfaces. The same out-of-fold predictions are evaluated on the restricted population.

| Model | Equal-group ≥0.23 | Mean selected DockQ | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 | Input-weighted ≥0.23 | Input-weighted mean DockQ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 70.73% | 0.5808 | 66.02% | 45.37% | 71.88% | 72.09% | 72.61% | 0.6059 |
| Own iPTM only (raw) | 67.91% | 0.5505 | 63.04% | 40.05% | 70.28% | 70.79% | 71.14% | 0.5857 |
| Own iPTM only (relative) | 71.55% | 0.5825 | 65.72% | 45.90% | 72.03% | 72.09% | 73.02% | 0.6071 |
| Own iPTM only (hybrid) | 70.08% | 0.5786 | 65.77% | 44.70% | 71.88% | 72.09% | 72.43% | 0.6075 |
| Raw 51 | 69.46% | 0.5706 | 65.26% | 43.82% | 71.08% | 71.49% | 72.16% | 0.6060 |
| Relative 51 | 69.73% | 0.5776 | 65.64% | 45.11% | 71.03% | 72.03% | 72.33% | 0.6109 |
| Hybrid 101 | 70.04% | 0.5798 | 65.60% | 45.24% | 71.77% | 72.16% | 72.47% | 0.6118 |
| Hybrid minus own iPTM | 69.36% | 0.5764 | 65.47% | 44.32% | 71.96% | 72.17% | 72.08% | 0.6087 |
| Hybrid minus neighbor iPTM | 70.41% | 0.5777 | 65.25% | 45.99% | 71.22% | 72.04% | 72.70% | 0.6120 |
| Hybrid minus top-10 distance | 70.21% | 0.5784 | 65.79% | 44.89% | 70.90% | 72.11% | 72.36% | 0.6100 |
| Hybrid minus within-seed distance | 70.36% | 0.5792 | 66.08% | 45.66% | 71.30% | 72.50% | 72.57% | 0.6091 |
| Hybrid minus complex mean iPTM | 70.18% | 0.5798 | 66.33% | 44.72% | 71.40% | 72.35% | 72.51% | 0.6122 |

## Unambiguous chain-copy assignments
1975 distinct inputs, 207 groups, 5762 interfaces. The same out-of-fold predictions are evaluated on the restricted population.

| Model | Equal-group ≥0.23 | Mean selected DockQ | ≥0.49 | ≥0.80 | Top-5 ≥0.23 | Top-10 ≥0.23 | Input-weighted ≥0.23 | Input-weighted mean DockQ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shipped iPTM | 70.69% | 0.5787 | 65.82% | 44.88% | 71.94% | 72.20% | 62.10% | 0.5029 |
| Own iPTM only (raw) | 67.75% | 0.5468 | 62.72% | 39.50% | 70.24% | 70.64% | 60.68% | 0.4874 |
| Own iPTM only (relative) | 71.55% | 0.5807 | 65.47% | 45.51% | 72.11% | 72.20% | 62.27% | 0.5035 |
| Own iPTM only (hybrid) | 70.01% | 0.5767 | 65.56% | 44.15% | 71.95% | 72.21% | 62.02% | 0.5050 |
| Raw 51 | 69.15% | 0.5665 | 64.79% | 43.00% | 70.93% | 71.39% | 65.26% | 0.5199 |
| Relative 51 | 69.48% | 0.5743 | 65.35% | 44.85% | 70.77% | 71.88% | 62.57% | 0.5090 |
| Hybrid 101 | 69.79% | 0.5763 | 65.15% | 44.89% | 71.62% | 72.09% | 62.02% | 0.5077 |
| Hybrid minus own iPTM | 69.11% | 0.5733 | 64.98% | 43.84% | 71.84% | 72.11% | 63.09% | 0.5113 |
| Hybrid minus neighbor iPTM | 70.07% | 0.5736 | 64.69% | 45.49% | 70.99% | 71.92% | 61.04% | 0.5025 |
| Hybrid minus top-10 distance | 69.97% | 0.5744 | 65.27% | 44.44% | 70.71% | 71.98% | 62.01% | 0.5076 |
| Hybrid minus within-seed distance | 70.17% | 0.5762 | 65.63% | 45.27% | 71.10% | 72.40% | 63.87% | 0.5144 |
| Hybrid minus complex mean iPTM | 69.93% | 0.5766 | 65.94% | 44.53% | 71.18% | 72.26% | 61.62% | 0.5058 |

## Provenance, missing slots, and resource use

- Exact Train snapshot SHA-256 8c38c76ab323bc3e46ea012cca921a0b299fc2f524756f4e718e538d54a3fbe4; outer folds SHA-256 bf4c07cef7c4b19db0b522182cbf78b0a3ecc6a285cb7177fab7256dd129c911. Matrix axes, pose mapping, native and iPTM scores and archive provenance agree with the independently audited #34 cache.
- 648,448,588 valid unordered prediction-to-prediction comparisons. 1,045,816 of 30,528,000 nearest-neighbor slots are missing, and 4,404,474 of 88,531,200 within-seed slots are missing. 104,576 pose-interface rows have no valid neighbors; 104,752 have no valid siblings. NaN slots are preserved and no candidates removed.
- Mean iPTM is always raw in full representations. Own-iPTM-only controls contain only own iPTM (one or two representations). All full representations and ablations use the same frozen candidate identities and targets.
- 459,900 mapped rows use native-reference-dependent equivalent-copy assignment. 1,975 inputs and 5,762 interfaces lack the equivalent-chain-copy ambiguity flag in the source inventory. Sensitivity in the preceding table retains these unambiguous inputs only.
- Cache extraction 3.7s, assembly 21.7s, 55 fits 68.7s, evaluation 5.4s.
- Extract sampled peak account CPU 76.6 cores and RAM 89.5 GB, minimum host free cores 190.6, minimum host available RAM 777.6 GB.
- Fit sampled peak account CPU 63.6 cores and RAM 104.0 GB, minimum host free cores 204.1, minimum host available RAM 771.5 GB.
- Independent synthetic tests and 220 direct pose-row checks passed. Every fit completed exactly 100 iterations. All feature shards, memory-mapped arrays and fitted models are saved on Alderaan (see README). Group, fold, input-weighted and paired interval results are available in the accompanying CSVs.
