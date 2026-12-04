# When a better pose appears, does DeepRank-Ab pick it?

Starting from the same pose with DockQ below 0.23, we compared two ways to generate 15 candidates on SAbDab2. A pool qualified when it contained at least one pose with DockQ ≥ 0.23. A hit means the candidate with the highest DeepRank-Ab score met that threshold.

| Pools compared | 1 seed × 15 poses | 15 seeds × 1 pose |
| --- | ---: | ---: |
| All qualifying pools | 30.9% | 50.0% |
| Same starting pose, same number of acceptable candidates, similar mean DockQ among acceptable candidates | 31.5% | 31.9% |

The matched comparison included 27,382 paired draws across 299 interfaces. The seed advantage was 0.4 percentage points (95% interval from −3.5 to +4.2, resampling structures). The larger advantage across all qualifying pools is consistent with seed scaling offering DeepRank more acceptable candidates to choose from. The matched result applies to this subset.

![DeepRank-Ab selection success for diffusion and seed scaling](crossings.png)

[Full illustrated report](report.html) · [Matched comparisons and intervals](paired-comparisons.csv) · [Per-interface counts](per-interface.csv) · [All crossing draws](crossing-draws.csv.gz)

## Reproduce the results

From this folder, run the following commands with Python 3.10 or newer, NumPy, pandas and Matplotlib. The included pose scores and graph mapping preserve the cohort used for this analysis. The sampler uses 3,000 paired draws per eligible interface, starting each route from the same candidate.

```sh
python crossings.py
python summarize.py
python overall.py
python other_pose_control.py
python pool_roster.py
python summarize.py --features
python cap_summary.py
python make_report.py
```

The saved intervention scores allow the feature summaries and full report to be rebuilt directly. Rerunning the feature swaps and clash interventions themselves requires the original DeepRank-Ab graph files and inference environment on Alderaan. The scripts for those runs are [contact_test.py](contact_test.py) and [all_contact_clashes.py](all_contact_clashes.py).
