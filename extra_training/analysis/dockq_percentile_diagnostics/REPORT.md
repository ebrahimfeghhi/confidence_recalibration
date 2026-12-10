# DockQ percentile head: diagnostic analysis

CPU-only. Built entirely from saved `scores.csv` prediction files, the master DockQ/ipTM
table, and the full-pool percentile targets. No model forward passes, no GPU use, no
interference with the running job.

Run analysed: full-head DockQ-percentile arm, `dockq-percentile-coverage`, raw-output
percentile MSE at lr 1e-3, 256-token crops. 12 evaluated epochs on train, 13 on validation.

| cohort | complexes | interfaces | poses scored | seeds per interface |
|---|---:|---:|---:|---:|
| train | 365 | 738 | 64,620 | 2.91 |
| validation | 92 | 202 | 83,340 | 14.09 |

Verification before any analysis: 0 duplicate pose keys, 0 rows unmatched to the master
table, DockQ agreeing exactly (max abs diff 0.00e+00), and the reconstructed selection
metrics reproducing the official `checkpoint_report.json` to 4 decimal places on all six
reported quantities.

---

## 1. Executive summary

1. **The validation MSE loses to a constant because of prediction OFFSETS, not bad
   ordering.** Removing per-seed offsets takes validation MSE from 0.0849 to **0.0507**,
   far below the 0.0823 constant-0.5 baseline.

2. **The offsets are per-SEED, not per-interface.** Of the prediction error's variance,
   11.5% sits between interfaces and **28.7% between seeds within an interface**. Interface
   centring reaches only 0.0749; seed centring reaches 0.0507.

3. **Predictions are not over-spread — they are near MSE-optimal scale.** Per-interface
   prediction std is 0.072 against the MSE-optimal `r*sigma_y` of 0.078, a ratio of 0.93.
   Amplitude is not a correctable problem; it is a consequence of the modest correlation.

4. **Per-seed offsets explain most of the generalization gap.** At matched epoch 14 the
   train-validation MSE gap is 0.0188 raw, 0.0177 after interface centring, but only
   **0.0074 after seed centring** — 61% of the gap removed.

5. **Statistically, the only convincing differences versus shipped ipTM are negative.**
   Fraction above DockQ 0.49 at K=1 is **-0.087, 95% CI [-0.149, -0.033]**. Every apparent
   advantage (Spearman, first-acceptable rank, top-50 recall) has a confidence interval
   spanning zero at 92 complexes.

---

## 2. Calibration: why validation MSE is worse than the constant baseline

The exact decomposition (population standard deviations; verified to 4.4e-16) is

    MSE = (mean_p - mean_y)^2  +  (sigma_p - sigma_y)^2  +  2*sigma_p*sigma_y*(1 - r)

Validation, full epoch 14, averaged interfaces-within-complexes then complexes:

| term | value | share |
|---|---:|---:|
| offset | 0.0206 | 22% |
| amplitude | 0.0466 | 50% |
| correlation | 0.0259 | 28% |
| **total** | **0.0931** | |
| constant-0.5 baseline | 0.0823 | |

MSE under successive corrections (validation epoch 14; the last three are target-aware
**oracles**, not deployable performance):

| transform | MSE | deployable? |
|---|---:|---|
| raw predictions | 0.0908 | yes |
| centred at 0.5 | 0.0864 | **yes** |
| per-interface mean removed | 0.0736 | no (oracle) |
| **per-seed mean removed** | **0.0507** | no (oracle) |
| per-interface affine, slope >= 0 | 0.0666 | no (oracle) |
| constant 0.5 | 0.0823 | — |

### Answers

- **How much of validation MSE is incorrect offsets?** 22% sits in the per-interface offset
  term directly, but the full offset story is larger: per-seed centring removes 0.0342 of
  MSE, i.e. 40% of the raw 0.0849 at epoch 16.
- **Are predictions excessively spread out?** No — the opposite, mildly. Per-interface
  std 0.072 vs target std 0.283, which is 0.93x the MSE-optimal scale given r = 0.276.
  The model is shrinking about as much as it should.
- **Would removing interface-specific offsets substantially improve MSE?** Yes, and it is
  the difference between losing and beating the baseline: 0.0908 to 0.0736 against 0.0823.
- **After correcting offsets and amplitudes, how much gap remains?** Interface-level
  corrections leave the gap essentially intact (0.0188 to 0.0177). Seed-level correction
  cuts it to 0.0074.
- **Does this favour mean-centred MSE?** It favours **per-interface** centring specifically,
  and argues against centring any finer. See section 6.

Figures: `figures/a1_mse_decomposition.png`, `figures/a1_corrected_mse.png`,
`figures/a1_distributions.png`, `figures/a1b_error_levels.png`.

---

## 3. Generalization: what explains the train-validation gap

The target is normalised within each interface, so the model cannot gain by learning which
complexes have higher average DockQ — that variance is absent from the label by
construction. The measured gap is therefore not a difficulty-scale artifact.

Prediction-error variance by level (exact nested sums of squares, `SS_iface + SS_seed +
SS_pose = SS_total`):

| split, epoch | between interfaces | between seeds | within seed |
|---|---:|---:|---:|
| train 14 | 18.9% | 18.4% | 62.7% |
| validation 14 | 14.9% | 26.5% | 58.7% |
| validation 16 | 11.5% | 28.7% | 59.9% |

The between-seed share is ~1.5x larger on unseen complexes, and the MSE gap collapses when
that level is removed (0.0188 to 0.0074).

Matched candidate budgets, k seeds x 30 poses, 5 reproducible draws, identical subsets
across checkpoints and scorers:

| split | k | coverage | Spearman tuned/ipTM | selected DockQ tuned/ipTM |
|---|---|---:|---|---|
| train 14 | 1 | 1.00 | 0.233 / 0.098 | 0.457 / 0.441 |
| train 14 | 3 | 0.96 | 0.385 / 0.239 | 0.548 / 0.516 |
| train 14 | all | 1.00 | 0.384 / 0.231 | 0.529 / 0.498 |
| validation 16 | 1 | 1.00 | 0.123 / 0.065 | 0.417 / 0.411 |
| validation 16 | 3 | 0.91 | 0.180 / 0.156 | 0.463 / 0.482 |
| validation 16 | all | 1.00 | 0.205 / 0.197 | 0.477 / 0.511 |

### Answers

- **Does the gap persist at matched budgets?** Yes. At k=3 the Spearman gap is 0.385 vs
  0.180, wider than the unmatched comparison. Budget matching does not explain it.
- **Within-seed, across-seed, or both?** **Within-seed only.** At k=1 the head beats ipTM
  on both splits (0.233 vs 0.098 train; 0.123 vs 0.065 validation). As the pool grows to
  all seeds the advantage evaporates on validation (0.205 vs 0.197) and selected DockQ
  turns negative (0.477 vs 0.511). Per-seed offsets cancel within a seed and corrupt
  comparisons across seeds, which is the mechanism tying this to section 2.
- **Calibration or worse ordering?** Predominantly calibration at the seed level: 61% of
  the MSE gap is removed by seed centring, which touches no ordering within a seed.
- **Does this support stronger regularization?** **Premature.** Classic overfitting would
  show as degraded within-seed ordering on unseen data; instead within-seed ordering still
  beats ipTM on validation, and the loss is concentrated in seed-level offsets. Weight
  decay or dropout do not target that.

Figures: `figures/a2_spearman.png`, `figures/a2_selected.png`.

---

## 4. Selection: where in the ranking the model improves or deteriorates

Validation, full epoch 16, same candidate pool for both scorers:

| K | best DockQ tuned/ipTM | frac >0.23 | frac >0.49 | mean DockQ of top K |
|---|---|---|---|---|
| 1 | 0.477 / 0.511 | 0.639 / 0.678 | 0.509 / 0.596 | 0.477 / 0.511 |
| 3 | 0.515 / 0.533 | 0.688 / 0.707 | 0.550 / 0.596 | 0.474 / 0.512 |
| 5 | 0.532 / 0.546 | 0.705 / 0.712 | 0.582 / 0.609 | 0.481 / 0.514 |
| 10 | 0.554 / 0.566 | 0.732 / 0.717 | 0.593 / 0.641 | 0.483 / 0.517 |
| 20 | 0.579 / 0.578 | 0.761 / 0.717 | 0.620 / 0.645 | 0.485 / 0.514 |
| 50 | 0.617 / 0.608 | 0.817 / 0.768 | 0.661 / 0.665 | 0.477 / 0.499 |

Oracle best DockQ: 0.726.

Paired complex-level bootstrap, 2000 resamples, tuned minus ipTM:

| metric | K=1 | K=10 | K=20 | K=50 |
|---|---|---|---|---|
| best DockQ | -0.034 [-0.072, +0.001] | -0.012 [-0.049, +0.019] | +0.001 [-0.033, +0.032] | +0.009 [-0.023, +0.038] |
| frac >0.23 | -0.038 [-0.091, +0.013] | +0.015 [-0.044, +0.071] | +0.044 [-0.013, +0.100] | +0.049 [-0.011, +0.111] |
| frac >0.49 | **-0.087 [-0.149, -0.033]** | **-0.048 [-0.097, -0.004]** | -0.025 [-0.073, +0.020] | -0.004 [-0.044, +0.034] |

### Answers

- **Does it win at larger K?** Directionally, crossing over near K=20 on best DockQ and
  K=10 on acceptable-pose recall, reaching +0.049 recall at K=50. **No interval excludes
  zero**, so this is suggestive, not established.
- **At what K does it become superior?** K≈20 for best DockQ, K≈10 for >0.23 recall — as
  point estimates only.
- **Is it struggling with excellent vs moderately good poses?** **Yes, and this is the one
  statistically solid finding.** Fraction above DockQ 0.49 at K=1 is -0.087 with CI
  [-0.149, -0.033], and remains significant at K=10. The hypothesis in the brief is
  confirmed: it separates broadly good from broadly bad, and misses the very best.
- **Would a top-weighted objective be better aligned?** It targets the one measured
  deficit, so it is the best-motivated alternative — but see section 6 for why it is not
  my first recommendation.
- **Are the differences statistically convincing?** Only the negative ones. With 92
  complexes the CI half-width on selected DockQ is about +/-0.035, wider than any positive
  effect observed anywhere in this analysis.

Figure: `figures/a3_topk.png`.

---

## 5. Complementarity with shipped ipTM

Both scores converted to within-interface percentile ranks (average ranks, `(r-1)/(n-1)`),
which is invariant to each score's own offset and scale — precisely what section 2 shows
differs between them. `combined = (1-alpha)*ipTM_rank + alpha*tuned_rank`.

Validation, epoch 16:

| alpha | Spearman | selected DockQ | >0.23 | >0.49 |
|---|---:|---:|---:|---:|
| 0.0 (ipTM only) | 0.1966 | 0.5114 | 0.6775 | 0.5960 |
| 0.3 | 0.2173 | 0.5091 | 0.6866 | 0.5761 |
| 0.5 | **0.2234** | 0.5103 | 0.6775 | 0.5761 |
| 0.6 | 0.2208 | **0.5121** | 0.6812 | 0.5851 |
| 1.0 (tuned only) | 0.2049 | 0.4773 | 0.6395 | 0.5091 |

The fine-tuned score **does** add ordering information ipTM lacks: Spearman rises from
0.1966 to 0.2234 at alpha=0.5, beating either score alone. That gain does **not** reach
selection: best selected DockQ is 0.5121 at alpha=0.6 against 0.5114 for ipTM alone, a
difference of +0.0007 and far inside the noise. Fraction above 0.49 never exceeds the
alpha=0 value at any alpha.

Exploratory only; alpha was scanned on validation, so these are not unbiased generalization
estimates.

Figure: `figures/a4_blend.png`.

---

## 6. Recommended next experiment

**Measured, not hypothesised:** the head's error is dominated by a per-seed offset that is
worse on unseen complexes; its within-seed ordering already beats ipTM on validation; its
one significant deficit against ipTM is finding poses above DockQ 0.49.

**Recommendation: per-interface mean-centred MSE, keeping the seed level penalised.**

The reasoning is specific. An interface's overall offset is 11.5% of the error variance and
provably cannot affect any decision we make, because every choice is a comparison within an
interface. The loss currently spends that fraction of its gradient on a quantity with no
downstream use. Centring per interface reclaims it.

Critically, the recommendation stops there. Centring per **seed** — or any correlation loss
computed within a seed — would make the objective blind to the 28.7% of error that is
actively breaking across-seed selection. That is the component the model most needs to fix,
and the full pool it is scored on is an across-seed pool. This is a real risk, because
"use a centred or correlation loss" is the natural reading of the calibration result and it
is the wrong conclusion at the seed level.

**Hypotheses, explicitly flagged as such, in priority order:**

1. Per-interface centred MSE reclaims wasted gradient without harming selection. Cheapest
   to test, directly supported by the decomposition.
2. A top-weighted objective addresses the only measured deficit (>0.49 at low K). Better
   motivated than regularization, but it trades away the broad-ordering ability that is
   currently the model's one validated strength.
3. Stronger regularization is **not** supported. The failure signature is seed-level
   miscalibration, not degraded within-seed ordering, and weight decay does not address it.

**One caveat that may matter more than the choice of loss.** No positive effect anywhere in
this analysis is statistically distinguishable from zero at 92 complexes, while a harmful
effect is. Before another training variant, it is worth asking whether the validation set
can resolve the effect sizes in play — otherwise the next experiment's result will be
equally unreadable.

---

## Reproducing

```
cd extra_training/analysis/dockq_percentile_diagnostics
python a1_calibration.py      # tables/a1_summary.csv, tables/a1_per_interface.csv
python a1b_seed_offsets.py    # tables/a1b_seed_offsets.csv
python a2_budgets.py          # tables/a2_budgets.csv     (~5 min)
python a3_topk.py             # tables/a3_topk.csv, tables/a3_bootstrap.csv
python a4_blend.py            # tables/a4_blend.csv
python figures.py             # figures/*.png
```

`common.py` holds the loader and the join verification. Random seeds are fixed
(`a2_budgets.py` keys its RNG on structure/interface/k/draw only, never on epoch, so
subsets are identical across checkpoints; `a3_topk.py` uses seed 20261208).

### Exclusions and missing data

- `4zto`, `9mx1`, `9q5m` are excluded upstream by the training manifest.
- 5,400 rows in the master table are `no_native_interface` and carry no percentile target;
  they are absent from the scored files and so from every number here.
- Budget coverage is below 1.00 at k=2 and k=3 (0.96 train, 0.91 validation) because some
  interfaces have fewer evaluated seeds; those interfaces are dropped at that budget only,
  and coverage is reported in `tables/a2_budgets.csv`.
- Train evaluation samples 2.91 of the 15 seeds the model trains on; validation samples
  14.09. Cross-split comparisons of pool-size-sensitive metrics (notably first-acceptable
  rank) are therefore not meaningful, which is why section 3 matches budgets explicitly.
