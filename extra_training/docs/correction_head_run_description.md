# Correction head: full run description and concerns

Written 2026-12-02 for external review. **No domain terms** — everything below is stated in the
neutral vocabulary defined in the glossary, so a reviewer needs no field knowledge to check the
reasoning.

## Glossary

| term | what it means |
|---|---|
| **example** | one target. There are 50 in this pilot. |
| **blueprint** | one shared starting context for an example. Produces 15 **candidates**. |
| **candidate** | one 3D output generated from a blueprint. |
| **group** | one of the two labelled parts of a candidate. |
| **group pair** | the specific pair of groups that gets scored. An example can have several. |
| **record** | one candidate scored for one group pair. The unit everything is measured on. |
| **quality** | the reference-based correctness of a record, in [0, 1]. The target. |
| **frozen score** | the existing model's scalar for a record. What we are trying to beat. |
| **table** | the existing model's per-pair output: for each ordered pair of points, a distribution over 64 error bins. The frozen score is computed from it. |
| **point** | one indexed element of a candidate; every group is a set of points. |

## What the existing model does, and why it fails

The table holds, for each ordered pair of points `(i, j)`, a 64-bin distribution over the error it
expects at that pair. The frozen score is built from it in three steps:

1. `s[i,j] = sum_b p[i,j,b] * w(b)`, collapsing each pair's 64 bins to one scalar in [0, 1] with
   a fixed, monotone decreasing weight `w`. `w` depends only on the number of points in the
   scored pair, not on the candidate.
2. row-mean: for each point `i` in one group, average `s[i,j]` over all `j` in the other group.
3. **maximum over rows.** The frozen score is the single best row.

Two consequences matter. First, 64 numbers per pair are collapsed to one and never reappear.
Second, one point decides the final score.

The measured failure is a three-level variance decomposition of the frozen score: **78.8% of its
variance is between examples, 19.7% between blueprints of one example, and 1.4% within a
blueprint.** Selection among candidates reads only that last 1.4%.

And within a blueprint, what the frozen score actually tracks is not quality. Regressing the
frozen score on each, within blueprints: **agreement explains 12.2% of its variance, quality
explains 2.0%** — six times more weight on agreement than on correctness. ("Agreement" is a
candidate's mean similarity to its 14 siblings, computed without any reference.) On the candidate
axis, a perfect selector would gain **+0.1173** mean quality over a random pick; the frozen score
captures **+0.0070 of that, 6%.**

So: the headroom is real and large, and the existing score is reading the wrong thing.

## The model being trained

A small network on top of the frozen model, which stays frozen. Nothing is fine-tuned.

```
per pair, 66 inputs ──► shared MLP ──► 16-vector + 1 importance scalar
                                            │
                      softmax over the pairs of this record, weighted sum
                                            │
                                    16-vector per record
                                            │
            final linear layer, also fed log(number of pairs) and the frozen score
                                            │
                              score = frozen score + correction
```

- **66 inputs per pair**: `s[i,j]` (1), the true 3D distance between the two points divided by 10
  (1), and the 64 bin probabilities (64).
- **9,573 parameters** total.
- **The final layer is zero-initialised**, so before any training the correction is exactly zero
  and the model reproduces the frozen score bit for bit. This is asserted in a test.
- The frozen score enters twice: as an input column to the final layer, and as the additive base.

Why this shape: the pooling is a learned weighted average over pairs, so the model is free to
decide which pairs matter instead of being forced into the existing row-mean-then-maximum. The
distance is the one input that is **not** derivable from the table — it is what the candidate
actually is, rather than what the frozen model believes about it.

## The loss

```
resid    = score - quality                      (one per record)
L_abs    = mean(resid^2)
L_within = mean((resid - group mean of resid)^2)
L        = L_abs + lam * L_within
```

A "group" for the centring is **(blueprint, group pair)** — records from different blueprints, or
from different group pairs of one blueprint, are never centred together.

`L_within` is blind to a group's overall level by construction: add any constant to every
prediction in a group and it does not move (asserted in a test). So it rewards getting the
**differences inside a group** right and ignores any error the whole group shares. That is
exactly the 1.4% the frozen score gets wrong.

`L_abs` stays because `L_within` alone cannot see a group's level at all, and would let scores
drift until they were no longer comparable between groups.

This replaced a pairwise ranking loss, which rewarded only the ordering and carried two constants
nobody had fixed (a quality-gap threshold and a temperature). The ranking loss is still
selectable (`--loss-form rank`) as a comparison arm.

**Three checks, all passing:**

1. Adding a constant to one group's predictions leaves `L_within` bitwise unchanged and moves
   `L_abs`.
2. At equal group sizes, `L_abs == L_within + mean(group-mean resid^2)` to 1e-12.
3. At initialisation `L_abs` equals the frozen score's own squared error exactly.

The loss is computed on the **unclipped** output; scores are clamped to [0, 1] only for reported
metrics. Clipping inside the loss would zero the gradient for exactly those records pushed out of
range that most need pulling back.

## Data

- 50 examples, **750 blueprints**, 1,530 (blueprint x group pair) files, **22,950 records**, 15
  candidates per blueprint. A blueprint carries 2.04 group pairs on average and its 15
  candidates are **shared** across them, so a count quoted per file overstates the independent
  evidence by about 2x. Both counts are printed at every run.
- The tables are cached uncompressed: 64 bins, both pair directions, 186 GB, verified complete
  (22,950 / 22,950 records load, zero failures).
- Distances are cached separately: 1,530 files, 1.5 GB, one direction only (distance is
  symmetric; the loader transposes for the other direction). They are the same distances the
  frozen model computes internally, over the same representative point per element.
- The distance cache is built through the identical code path that built the table cache, so a
  distance and a table are guaranteed to describe the same candidate. The loader additionally
  refuses to proceed unless the candidate ordering and both index arrays match the table file
  exactly — wrong-but-same-shaped distances would otherwise attach silently to the wrong pairs.

**Split: whole examples, 40 train / 10 held out** (seed 0). **600 train / 150 held-out
blueprints** (1,245 / 285 files), 4,275 held-out records. Splitting on group pairs instead would be wrong: most examples carry
several group pairs sharing one context, so the same context would appear on both sides.

## The headline metric

**Selection-gain fraction**, which is what the score is for:

```
gain fraction = sum over groups (quality of the top-scored - group mean quality)
                / sum over groups (best quality in the group - group mean quality)
```

1.0 is a perfect selector, 0.0 is an average pick, negative is worse than average. It is a ratio
of sums rather than a mean of per-group ratios, so a group is weighted by how much quality was
actually available to win in it, and a group with no spread contributes 0 to both sums and drops
out on its own — **no skip threshold needed.**

Mean within-group rank correlation stays as a *secondary* metric at a threshold **fixed at 0.05
before the run**, because the baseline moves 0.044 between thresholds 0.00 and 0.10 — more than
any improvement worth reporting, so choosing it afterwards would let the threshold pick the
result.

**A rescale cannot move any rank metric.** A positive-slope scale and offset is monotone, so
gain fraction, both correlations and selected quality are bitwise identical for the raw and the
rescaled frozen score. That is the point of a rank headline: a head that learned nothing but a
recalibration scores exactly zero on it. A rescale shows up only in the losses, where it is
large — see concern 2.

## Held-out baseline the run has to beat

The frozen score on the 10 held-out examples, and **agreement**, which is the real number to
beat:

| metric | frozen score | agreement |
|---|---|---|
| **selection-gain fraction** | **+0.0912** | **+0.1063** |
| mean within-group rank corr (skip 0.05) | +0.1710 | +0.1573 |

On the **training** examples the ordering inverts hard — gain fraction frozen **+0.0052** against
agreement **+0.1570**, within-group correlation +0.0658 against +0.1877. The 10 held-out examples
are therefore not representative of the 40, which is a concern in its own right (concern 5).

The secondary metric at three thresholds:

| metric | frozen score |
|---|---|
| pooled rank correlation, all 4,275 records | **+0.1499** |
| pooled linear correlation | +0.3291 |
| mean within-blueprint rank correlation, skip spread <= 0.00 | +0.1444 (n=284, 1 skipped) |
| mean within-blueprint rank correlation, skip spread <= 0.05 | **+0.1710** (n=246, 39 skipped) |
| mean within-blueprint rank correlation, skip spread <= 0.10 | +0.1888 (n=227, 58 skipped) |

The skip threshold is **unspecified and it matters** — the baseline moves by 0.044 across the
range, which is larger than any improvement we would call a result. It must be fixed before the
run, not chosen after seeing the outcome.

## Optimisation

| setting | value |
|---|---|
| optimiser | Adam, lr 1e-3, weight decay 1e-4 |
| schedule | 100 warmup steps, then cosine decay to 1e-5 |
| batch | 6 whole blueprints, **at most one per example**, recomposed every epoch |
| base | affine scale+offset of frozen -> quality, fitted on training records only |
| length | up to 20 epochs, ~100 steps per epoch (600 blueprints / 6) |
| gradient clipping | norm 1.0 |
| `lam` | 1.0 for the first run |
| seed | fixed, identical across every compared arm |

**Why one blueprint per example per batch.** A plain independent shuffle repeats an example in
~44% of batches of 8. Two blueprints of one example share a context and most of their geometry,
so their gradients are strongly correlated: the batch costs 8 blueprints of memory and time but
carries nearer 7 blueprints of independent signal. This is a sampler, not a correctness guard —
nothing leaks either way, because two blueprints of one example are different centring groups.

**Measured memory**, full table, 15 candidates, forward and backward:

| batch | ragged (sum of pairs) | padded (current collate) |
|---|---|---|
| 4 | 4.5 GB mean, 11.6 max | 8.6 mean, 18.3 max |
| 8 | 9.0 GB mean, 23.0 max | 20.9 mean, 36.5 max |

Pairs per blueprint, both directions: median 66,335, mean 67,794, max 276,816.

## Validation, every epoch on the 10 held-out examples

- pooled rank correlation over all held-out records
- mean within-blueprint rank correlation, skipping near-constant blueprints, **reporting the
  number skipped**
- held-out `L_abs` and `L_within`, against the training values
- **mean absolute correction.** Near zero means the model learned nothing; past ~0.2 it is
  overriding rather than correcting the frozen score.
- **how many of the 10 held-out examples improved.** With 10 examples, "8 of 10 improved" is
  worth more than a small change in the mean.
- **epoch 0, before any training**: the correction is zero, so both correlations must equal the
  frozen baseline exactly. Any difference is an evaluation bug, not a result.

**Checkpoint**: best held-out within-blueprint correlation among epochs whose pooled correlation
is not below baseline. **Early stop**: no improvement for 5 epochs. **Overfitting signature**:
training `L_within` falling while held-out `L_within` rises.

---

# Concerns

Ordered by how much they could invalidate the result.

### 1. The input may contain the bias we are trying to remove

This is the central scientific risk. The 66 inputs are, apart from the distance, **the frozen
model's own output**. If the frozen model's within-blueprint signal tracks agreement rather than
quality — which is the measured finding, 12.2% against 2.0% — then a model reading that same
output may simply re-learn agreement, more sharply. It would improve every metric here while
being the same mistake with more parameters.

The distance is the only input carrying information the frozen model did not produce. So there is
a real question of whether this architecture can succeed *for the right reason*.

**The diagnostic runs on the final score, not on the correction.** The correction contains the
recalibration, so it correlates with agreement whatever the head learned — regressing it on
agreement answers nothing. Instead: inside each group, residualise **both** the score and the
quality on agreement, then correlate the residuals. What survives is the part of the score's
ranking ability that agreement cannot account for. This is printed every epoch as `partial`, and
is tested both ways — a score that *is* agreement must lose all ranking power under it, and a
perfect score must keep it.

**Two cheap arms make this concrete, and both are now runnable:**

- **agreement baseline** — agreement's own held-out numbers are in the baseline table above
  (+0.1063 gain fraction, +0.1573 within-group). That is the number to beat, not the frozen
  score's.
- **no-distance arm** — the same network with `--inputs s,bins` (65 columns instead of 66). If it
  does equally well, the network is only reprocessing the frozen model's own beliefs and the
  geometry is contributing nothing.

I would not report a positive result without the partial correlation and the no-distance arm.

### 2. `L_abs` will dominate, and it is mostly teaching a global rescale

At step 0 on the full cache:

```
L_abs    0.094000
L_within 0.020973
between  0.073027   (= L_abs - L_within)
```

`L_abs` is 4.5x `L_within`, and 78% of it is the between-group part. `L_abs` = 0.094 is a root
mean squared residual of 0.307, which is enormous relative to the within-blueprint spread we care
about — the frozen score is not on the same scale as quality at all.

So with `lam = 1`, most of the gradient goes into a per-example and per-group level shift, which
is the one thing the correction is explicitly *not* supposed to change. `lam = 1` means the total
is `between + 2 * within`, a modest reweighting; `lam = 3.48` would make the two parts pull
equally at the start.

**This is now handled at the base rather than by tuning `lam`.** A scale and offset fitted on the
training records only is folded into the additive base, so the head starts past the rescale
instead of being able to earn credit for it. Measured, held out:

| | `L_abs` | `L_within` |
|---|---|---|
| raw frozen | 0.096264 | 0.031419 |
| rescaled | 0.077247 | 0.031271 |

A model that learned **nothing but a rescale** posts a **20% cut in `L_abs`** for a 0.5% move in
`L_within`. The report prints all three rows — frozen, rescaled, head — for both the rank metrics
and the losses, so the rescale is visible and subtractable rather than silently credited.

The earlier rule that a mean correction past 0.2 means "overriding" **does not hold** and has been
dropped: the recalibration alone is a shift of roughly 0.3.

I would still run `lam = 1` and `lam = 3.5` as two arms, since the calibrated base changes the
balance but does not remove the question.

### 3. Checkpoint selection on the evaluation set

The checkpoint is chosen on the same 10 held-out examples the final number is reported from, so
that number is optimistic by an unknown amount. Fine for a pilot. For anything reported, 5 of the
40 training examples should be set aside for selection and the 10 left untouched.

### 4. The within-blueprint metric is noisy by construction

Each blueprint's rank correlation is computed from **15 points**, so its standard error is roughly
0.27 under the null. Averaging 246 of them tightens the mean, but single-blueprint movements are
meaningless, and the metric is sensitive to the unspecified skip threshold (see the baseline
table — 0.044 of spread). The per-example "how many of 10 improved" count is the more robust
read, which is why it is logged.

### 5. Ten held-out examples is a small evaluation set

Example-level variance dominates everything here (78.8% of the frozen score's variance). Ten
examples is enough to detect a large effect and not enough to size a small one. A result of
"+0.02 within-blueprint correlation" on this set should not be believed without a second split.

### 6. RESOLVED — it was a mis-assignment, not non-determinism

My earlier explanation was wrong and the reviewer was right to reject it. A difference of median
0.1635 on a 0-to-1 scale is far too large for arithmetic non-determinism. Checking the sharper
hypothesis: **309 of the 397 mismatching records carry the score of a *different group pair* of
the same blueprint.** The csv row was matched to the wrong group pair.

Three follow-ups, all measured:

- **The training base was never affected.** The base is `z["iptm"]`, the score recomputed from the
  cached table; the csv's column only ever fed a diagnostic. So the "use the recomputed score as
  the base" prescription was already satisfied.
- **The quality labels are largely intact but measurably elevated.** For the affected records the
  stored quality equals a sibling group pair's at **6.5%**, against a **1.3%** background rate in
  the same examples. Mostly fine; not clean.
- **`7sk8`, one of the 6 affected examples, is in the held-out set.**

Because the target comes from the same ambiguous merge, those 397 records of 22,950 (1.7%) are
now **dropped by default** (`--drop-frozen-gap 0.01`). The drop is applied before the tables are
sliced — a reshape error caught that immediately when it was not.

### 7. The padded batch layout wastes about 2.3x

The current collate pads every blueprint in a batch to the largest pair count, so one
277k-pair blueprint pads the whole batch. At batch 8 that is 20.9 GB mean instead of 9.0 GB. It
fits, so it is not blocking, but a ragged layout (index-add pooling over a flat pair axis) would
give the same result for under half the memory, which is the difference between batch 8 and batch
16 later.

### 8. Capacity control not yet run

A 9,573-parameter model on 1,245 training blueprints is unlikely to memorise, but "unlikely" is
not a measurement. The control is to shuffle quality labels within each blueprint and confirm the
held-out within-blueprint correlation does **not** improve. If it does, the metric or the split
is leaking and nothing else in the run means anything. This should run before the real arms, not
after.

### 9. The held-out examples are not representative of the training examples

Measured after the fact and worth stating plainly. Selection-gain fraction for the frozen score is
**+0.0052 on train** and **+0.0912 held out**; agreement goes the other way, **+0.1570 on train**
and **+0.1063 held out**. So on the training examples agreement beats the frozen score by 30x, and
on the held-out examples it does not beat it at all.

One random split of 50 examples produced two sets with qualitatively different behaviour. That
means a single held-out number from this split carries much less information than its sample size
suggests, and any conclusion should be checked on a second split before it is believed.

### 10. Two deviations from the specification, both deliberate

- `L_abs` now uses squared error rather than the previous robust loss, because the specification
  defines `L_abs` as the mean squared residual and check 2 only holds for a squared loss. The
  robust form remains available. Squared error on a target massed near 0 with a thin upper tail
  lets a few high-quality records set the gradient for everything, which is worth watching.
- The finite-distance indicator column was dropped, because every cached candidate now has real
  coordinates, making it the constant 1 in every row — a dead column in a 9,573-parameter model.
