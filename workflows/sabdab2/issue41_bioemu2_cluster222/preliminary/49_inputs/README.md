# Preliminary pooled ranking results

Completed inputs: **49/222** (24 iPTM-miss, 24 iPTM-success, 1 with no acceptable pose). 144 scored interfaces.

For each interface, rank the original 450 poses using shipped iPTM and the negative mean iRMSD of three BioEmu2 replicas. Use average ranks scaled to [0,1], and combine them with score (1−w) × iPTM percentile + w × stability percentile. Both methods share the same 63,562 defined pose-interface rows (1,238 undefined of 64,800). Exact score ties select the earliest original seed/pose order. First acceptable rank is the one-based rank of the first pose with DockQ > 0.23 and is averaged only over interfaces with such a pose. Average the interface metrics per model input, then weight inputs equally.

| BioEmu2 weight | Mean selected DockQ | Fraction >0.23 | Fraction >0.49 | Pooled Spearman | First acceptable rank |
|---:|---:|---:|---:|---:|---:|
| 0.0% | 0.5021 | 63.20% | 54.01% | 0.2383 | 67.04 |
| 2.5% | 0.4995 | 62.18% | 54.01% | 0.2388 | 66.54 |
| 5.0% | 0.4919 | 62.18% | 51.97% | 0.2392 | 65.94 |
| 7.5% | 0.4800 | 60.14% | 49.93% | 0.2398 | 65.27 |
| 10.0% | 0.4795 | 60.14% | 49.93% | 0.2402 | 64.50 |
| 15.0% | 0.4873 | 59.12% | 51.97% | 0.2405 | 63.17 |
| 20.0% | 0.4907 | 60.14% | 51.97% | 0.2402 | 61.88 |
| 25.0% | 0.4904 | 60.14% | 51.97% | 0.2385 | 59.91 |
| 30.0% | 0.4907 | 60.14% | 51.97% | 0.2356 | 57.88 |
| 40.0% | 0.4952 | 62.18% | 51.97% | 0.2256 | 53.50 |
| 50.0% | 0.5059 | 63.20% | 52.99% | 0.2069 | 47.52 |
| 75.0% | 0.5121 | 63.20% | 55.03% | 0.1424 | 34.93 |
| 100.0% | 0.4656 | 55.71% | 50.61% | 0.0859 | 30.80 |

The highest observed mean selected DockQ occurs at 75.0% BioEmu2 weight. This is an exploratory sweep on completed Train inputs; weight selection and evaluation on this subset can overstate improvement.
Leave-one-input-out weight selection by mean top-1 DockQ gives mean selected DockQ 0.5057, paired change +0.0036 (paired input bootstrap 95% interval -0.0247 to +0.0325). The bootstrap resamples fixed out-of-fold results; it does not refit the weight selection inside each resample.

The currently completed inputs are deliberately enriched for shipped iPTM failures and ordered by size. These estimates are preliminary and do not represent the final cohort or held-out performance. All geometry flags are retained. Undefined iRMSD is excluded from both methods rather than treated as a large or small movement. The full-pool shipped baseline is recorded separately in `cohort.json`.

Reproduce using `python preliminary_ranking41.py OUTPUT --cohort COHORT_JSON` with the frozen selection and committed endpoint databases on Alderaan. The cohort records the endpoint database SHA256 for every included input.
