# Preliminary pooled ranking results

Completed inputs: **79/222** (39 iPTM-miss, 39 iPTM-success, 1 with no acceptable pose). 232 scored interfaces.

For each interface, rank the original 450 poses using shipped iPTM and the negative mean iRMSD of three BioEmu2 replicas. Use average ranks scaled to [0,1], and combine them with score (1−w) × iPTM percentile + w × stability percentile. Both methods share the same 102,257 defined pose-interface rows (2,143 undefined of 104,400). Exact score ties select the earliest original seed/pose order. First acceptable rank is the one-based rank of the first pose with DockQ > 0.23 and is averaged only over interfaces with such a pose. Average the interface metrics per model input, then weight inputs equally.

| BioEmu2 weight | Mean selected DockQ | Fraction >0.23 | Fraction >0.49 | Pooled Spearman | First acceptable rank |
|---:|---:|---:|---:|---:|---:|
| 0.0% | 0.5059 | 62.93% | 55.23% | 0.2407 | 67.84 |
| 2.5% | 0.5060 | 63.25% | 55.86% | 0.2412 | 67.39 |
| 5.0% | 0.5024 | 63.25% | 54.60% | 0.2416 | 66.77 |
| 7.5% | 0.4955 | 61.98% | 53.33% | 0.2421 | 66.02 |
| 10.0% | 0.4947 | 61.98% | 53.33% | 0.2424 | 65.24 |
| 15.0% | 0.4999 | 61.35% | 53.97% | 0.2424 | 63.74 |
| 20.0% | 0.5019 | 61.98% | 53.97% | 0.2416 | 62.10 |
| 25.0% | 0.5016 | 61.98% | 53.97% | 0.2394 | 60.03 |
| 30.0% | 0.5022 | 61.98% | 54.28% | 0.2364 | 58.25 |
| 40.0% | 0.5048 | 63.25% | 54.28% | 0.2260 | 53.72 |
| 50.0% | 0.5003 | 62.62% | 53.65% | 0.2082 | 47.52 |
| 75.0% | 0.5033 | 62.62% | 54.92% | 0.1458 | 36.34 |
| 100.0% | 0.4330 | 52.59% | 48.06% | 0.0891 | 31.58 |

The highest observed mean selected DockQ occurs at 2.5% BioEmu2 weight. This is an exploratory sweep on completed Train inputs; weight selection and evaluation on this subset can overstate improvement.
Leave-one-input-out weight selection by mean top-1 DockQ gives mean selected DockQ 0.4769, paired change -0.0290 (paired input bootstrap 95% interval -0.0587 to -0.0075). The bootstrap resamples fixed out-of-fold results; it does not refit the weight selection inside each resample.

The currently completed inputs are deliberately enriched for shipped iPTM failures and ordered by size. These estimates are preliminary and do not represent the final cohort or held-out performance. All geometry flags are retained. Undefined iRMSD is excluded from both methods rather than treated as a large or small movement. The full-pool shipped baseline is recorded separately in `cohort.json`.

Reproduce using `python preliminary_ranking41.py OUTPUT --cohort COHORT_JSON` with the frozen selection and committed endpoint databases on Alderaan. The cohort records the endpoint database SHA256 for every included input.
