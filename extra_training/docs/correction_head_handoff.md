# Correction head — handoff for a new agent

Written 2026-12-02. **The explanation uses no domain terms** — every concept is in the neutral
vocabulary of the glossary, so no field knowledge is needed to reason about this. File names,
directory names and example identifiers are left exactly as they are on disk, because a new agent
needs them to find anything; some of those names do carry field jargon, and that is deliberate.

Two directories, relative to the working tree:

- **`paper_v2/`** — the model (`correction_head.py`), its tests (`test_correction_head.py`), the
  cross-validation driver (`cross_validate.py`) and the label table.
- **`extra_training/`** — the caches under `training/fold/`, run outputs under `training/runs/`,
  helper scripts under `run_logging/` and `shell_scripts/`, and these documents under `docs/`.

Paths written below are relative to whichever of those two contains them.

---

## 1. Glossary — read this first

| term | meaning |
|---|---|
| **example** | one target. 50 cached, **48 used** — two are excluded, see §7b. |
| **blueprint** | one shared starting context for an example. Produces 15 **candidates**. 750 cached, **720 used**. |
| **candidate** | one 3D output generated from a blueprint. |
| **group** | one of the two labelled parts of a candidate. |
| **group pair** | the specific pair of groups that gets scored. An example may have several. |
| **record** | one candidate scored for one group pair. The unit of everything. 22,950 cached, **21,421 used** after both exclusions. |
| **quality** | reference-based correctness of a record, in [0, 1]. The training target. |
| **frozen score** | the existing model's scalar for a record. What we must beat. |
| **table** | the existing model's per-pair output: for each ordered pair of points, a distribution over 64 error bins. The frozen score is computed from it. |
| **point** | one indexed element of a candidate; a group is a set of points. |
| **agreement** | a candidate's mean similarity to its 14 siblings. Uses no reference. The confound. |

**A file is not a blueprint.** One cache file is one `(group pair, blueprint)`. A blueprint carries
**2.04 group pairs on average** and its 15 candidates are **shared** across them. So 1,530 files
are **750 blueprints**, and any n quoted per file overstates the independent evidence by ~2x.
Always quote both. Every run prints both.

**The population actually used is 48 examples / 720 blueprints / 1,440 files / 21,421 records**,
after excluding two examples (§7b) and 397 records (§7a). Every number in §8 is on that
population. Anything quoted on 50 examples or on the wider grid is labelled as such.

---

## 2. The problem

The table holds, per ordered pair of points, a 64-bin distribution over expected error. The frozen
score collapses it in three steps:

1. `s[i,j] = sum_b p[i,j,b] * w(b)` — 64 bins to one scalar, fixed monotone decreasing `w`.
2. row-mean over the other group's points.
3. **maximum over rows.**

64 numbers per pair become one and never reappear; one point decides the score.

**Measured failure.** Variance decomposition of the frozen score: **78.8% between examples, 19.7%
between blueprints of one example, 1.4% within a blueprint.** Selection among candidates reads
only that 1.4%. And within a blueprint the frozen score tracks the wrong thing — **agreement
explains 12.2% of its variance, quality only 2.0%.** On the candidate axis a perfect selector
gains **+0.1173** mean quality over a random pick; the frozen score captures **+0.0070, i.e. 6%.**

So the headroom is large and the existing score reads agreement, not correctness.

---

## 3. The model

`correction_head.py`. The existing model stays **frozen**; nothing is fine-tuned.

```
per pair, 66 inputs ──► shared MLP ──► 16-vector + 1 importance scalar
                                            │
                      softmax over this record's pairs, weighted sum
                                            │
                                    16-vector per record
                                            │
      final linear layer, also fed log(number of pairs) and the calibrated frozen score
                                            │
                       score = calibrated frozen score + correction
```

- **66 inputs**: `s[i,j]` (1), true 3D distance between the two points **divided by 10** (1), 64
  bin probabilities (64).
- **~9,600–10,600 parameters** depending on `--vec-dim`.
- **Final layer zero-initialised**, so an untrained model reproduces the base exactly. Tested.
- **The base is calibrated**, not raw — see §6.

## 4. The loss

```
resid    = score - quality
L_abs    = mean(resid^2)
L_within = mean((resid - group mean of resid)^2)
L        = L_abs + lam * L_within
```

The centring group is **(blueprint, group pair)**. Verified: the group id is the cache-file index,
and two group pairs of one blueprint in one batch get distinct ids.

`L_within` is blind to a group's level by construction — add a constant to every prediction in a
group and it does not move. `L_abs` stays because `L_within` alone would let scores drift until
they stopped being comparable between groups.

An earlier pairwise ranking loss is still selectable (`--loss-form rank`) as a comparison arm; it
was replaced because it rewarded only ordering and carried two unfixed constants.

**Three checks, all passing:** (1) a per-group constant shift leaves `L_within` bitwise unchanged
and moves `L_abs`; (2) at equal group sizes `L_abs == L_within + mean(group-mean resid^2)` to
1e-12; (3) at init `L_abs` equals the base's own squared error exactly.

The loss uses the **unclipped** output; clamping to [0, 1] happens only for reported metrics.

---

## 5. The headline metric

**Selection-gain fraction.** This is the number that decides things:

```
gain fraction = sum over groups (quality of top-scored - group mean quality)
                / sum over groups (best quality in group - group mean quality)
```

1.0 perfect, 0.0 no better than average, negative worse. A **ratio of sums**, not a mean of
ratios, so each group is weighted by how much quality was available to win in it, and a group with
no spread contributes 0 to both sums — **no skip threshold needed**.

Mean within-group rank correlation is **secondary**, at a threshold **fixed at 0.05 before any
run**: the baseline moves 0.044 between thresholds 0.00 and 0.10, more than any result worth
reporting, so picking it afterwards would let the threshold decide the outcome.

**A rescale cannot move any rank metric.** A positive-slope affine map is monotone, so gain
fraction, both correlations and selected quality are *bitwise identical* for the raw and rescaled
frozen score. That is precisely why the headline is a rank metric.

---

## 6. Why the base is calibrated

The frozen score is nowhere near the quality scale (root mean squared residual 0.307). A model
that learns **nothing but a scale and offset** gets, measured on this cache:

| | `L_abs` | `L_within` |
|---|---|---|
| raw frozen | 0.093831 | 0.020552 |
| calibrated | 0.066476 | 0.020101 |

**A 29% cut in `L_abs` for a 2.2% move in `L_within`.** So both losses can fall with no ranking
improvement at all. `--base-calibration affine` (default) folds a least-squares scale+offset,
**fitted on training records only**, into the additive base as checkpoint buffers, so the head
starts past the rescale. `report()` prints frozen / rescaled / head rows for both rank metrics and
losses, so a rescale is visible rather than credited.

An earlier rule that "mean correction past 0.2 means overriding" **does not hold** and was dropped:
the recalibration alone is a shift of roughly 0.3.

**`lam`.** Equal pull between the two loss parts is at **lam 2.31** after calibration (3.57
before). `lam = 1` is therefore somewhat below balance; planned arms are **lam 1** and **lam 4**
for a real contrast, plus **lam 0** as the no-within-term reference.

---

## 7. Data and caches

| what | where | size |
|---|---|---|
| tables, uncompressed 64 bins, both directions | `training/fold/pae_cache_probe50/` | 1,530 files, 186 GB |
| distances, one direction (symmetric) | `training/fold/pae_dist_probe50/` | 1,530 files, 1.5 GB |
| labels: quality, frozen score, agreement | `pose_agreement_free15.csv.gz` | 244,710 rows |
| builder for the distances | `pae_distances.py` | — |

Both caches are verified complete (22,950/22,950 records load, zero failures). The distances are
the **same ones the frozen model computes internally**, over the same representative point per
element, and are built through the identical code path as the tables so a distance and a table
always describe the same candidate. The loader refuses to proceed unless the index arrays match
the table file, and selects candidates **by identity, not position** (filters remove candidates
from one side but not the other).

### Two data defects, both handled

**(a) 397 records of 22,950 (1.7%) had a mis-assigned frozen score.** Not non-determinism — **309
of the 397 carry the score of a *different group pair* of the same blueprint**; the csv row was
matched to the wrong group pair. The training base was never affected (it is the score recomputed
from the cached table, not the csv column). The quality labels are mostly intact but measurably
elevated: for affected records the stored quality equals a sibling group pair's at **6.5%** against
a **1.3%** background. Those 397 are now **dropped by default** (`--drop-frozen-gap 0.01`), applied
*before* the tables are sliced.

**(b) Two examples have a genuinely ambiguous merge key.** The label table is joined on which two
groups a score was computed over, and in these two examples *two different group pairs resolve to
the same joining key*. So a quality label there can be attached to the wrong group pair even where
its score happens to match, which means defect (a)'s drop cannot catch it:

```
6fy3: 6fy3_BC and 6fy3_BF
9o4n: 9o4n_AF and 9o4n_DF
```

All other 98 cached group pairs have a unique key. **Both examples are excluded**
(`--exclude-examples 6fy3,9o4n`, 90 files). **The merge should be fixed at source before the full
cache is built** — this is an open action, not done.

---

## 8. Measured baselines — what has to be beaten

Per-example, all 50 examples, after the 397-record drop. Full table in §11.

| | selection-gain fraction |
|---|---|
| frozen score, all 50 | **+0.029** |
| agreement, all 50 | **+0.152** |
| frozen, unweighted per-example mean | +0.0273 ± 0.0424 |
| agreement, unweighted per-example mean | +0.1197 ± 0.0291 |

**The frozen score's selection gain over all 50 examples is statistically indistinguishable from
zero.** Agreement is five times larger and is clearly above zero. **Agreement is the number to
beat, not the frozen score.**

Per-example spread is enormous — frozen gain ranges from **−0.652 to +0.614** across examples, and
agreement beats frozen in only 28 of 50 (paired Wilcoxon p = 0.076) despite the 5x aggregate gap.

**The denominator is not concentrated:** the top example carries 7.0% of the oracle gain, top 2
13.4%, top 5 26.2%, top 10 40.9%. So the headline is not hostage to one or two examples.

**But a single split is badly misleading.** On an earlier 40/10 split the frozen score scored
**+0.0052 on train and +0.0912 held out**, while agreement went the other way, **+0.1570 train and
+0.1063 held out**. One random split produced two qualitatively different halves. Hence §9.

---

## 9. Plan — in this order

1. **Per-example baseline table.** DONE, §8 and §11. No training needed.
2. **Label-shuffle capacity control.** RUNNING NOW. Quality permuted within each training group;
   held-out labels untouched. **It passes if the held-out rank metrics stay at the frozen
   baseline.** They will *not* go to zero, because the base is still there.
3. **5-fold cross-validation over examples**, replacing a second split. Each of the 50 examples is
   held out exactly once, giving **50 paired per-example comparisons** instead of one draw of 10.
   Every fold trains for the **same fixed number of epochs** so no checkpoint is chosen on the test
   fold. **NOT YET IMPLEMENTED — this is the next code task.**
4. **The arms**, each under 5-fold: main run; **no-distance arm** (`--inputs s,bins`, 65 columns —
   if it does equally well the network is only reprocessing the frozen model's own beliefs);
   **lam 0**; and **lam 4**.

**Never treat a single-split number as a result.**

---

## 10. The central risk, and the diagnostic for it

Apart from the distance, **every input is the frozen model's own output**. If the frozen model's
within-group signal tracks agreement rather than quality — which is the measured finding — a head
reading that output may simply re-learn agreement, more sharply, and improve every metric while
being the same mistake with more parameters.

This split is a **hard test** of exactly that: on training examples agreement has ~30x the frozen
score's gain, so agreement is the easiest thing for the network to learn. **A run landing near
agreement's +0.106 has probably just learned agreement.**

**The diagnostic runs on the final score, not on the correction.** The correction contains the
recalibration, so it correlates with agreement whatever the head learned. Instead: inside each
group, residualise **both** the score and the quality on agreement, then correlate the residuals.
What survives is the ranking ability agreement cannot account for. Printed every epoch as
`partial`; tested both directions (a score that *is* agreement must lose all power under it; a
perfect score must keep it).

**Do not report a positive result without the partial correlation and the no-distance arm.**

---

## 11. Optimisation settings

| setting | value |
|---|---|
| optimiser | Adam, lr 1e-3, weight decay 1e-4 |
| schedule | 100 warmup steps then cosine to 1e-5, **per optimiser step** |
| batch | 6 blueprints, **at most one per example**, recomposed every epoch |
| gradient clipping | norm 1.0 |
| epochs | 20 |
| seed | fixed, identical across compared arms |

**One blueprint per example per batch** because a plain shuffle repeats an example in ~44% of
batches of 8; two blueprints of one example share a context and most of their geometry, so the
batch costs 8 blueprints of memory for nearer 7 of independent signal. It is a sampler, not a
correctness guard — nothing leaks either way.

**Memory, full table, 15 candidates, forward and backward:**

| batch | ragged | padded (current collate) |
|---|---|---|
| 4 | 4.5 GB mean, 11.6 max | 8.6 mean, 18.3 max |
| 8 | 9.0 GB mean, 23.0 max | 20.9 mean, 36.5 max |

Pairs per blueprint, both directions: median 66,335, mean 67,794, max 276,816. The padded collate
pays ~2.3x at batch 8 because one 277k-pair group pads the whole batch; **a ragged layout
(index-add over a flat pair axis) is a known, unimplemented improvement.**

---

## 12. Operational constraints — these are hard rules

- **Card 4 only.** Pose generation (`shell_scripts/pinned_fill.sh A`, `rediffuse_batch.py`) was
  stopped at 816 units to free it, and is **second priority — resume it when this work no longer
  needs the GPU.** `pinned_fill.sh` does not chain on failure, so stopping the python halts
  cleanly without skipping ahead, and `rediffuse_batch` resumes from its own output.
- **pid 2172461 on card 4 is a GPU holder. Do not touch it.**
- **`CUDA_VISIBLE_DEVICES` is empty in this shell** — export `CUDA_VISIBLE_DEVICES=4` and pass
  `--device cuda:0`, or torch reports "No CUDA GPUs are available".
- **Never kill by pattern.** `pkill -f` / `pgrep | xargs kill` match the shell running them and
  have self-killed this session. Terminate exact pids only.
- For foreign processes use `cards_busy.py`, never a `/proc` cmdline scan.
- **Never launch, relaunch, resume or stop a GPU run without asking. Never delete data without
  explicit per-path approval. Never fix anything by hand** — copy an argv from a reference run.
- Disk is a **quota**: 3,072 GiB hard, no grace. Flag at 2,765 GiB. `df` is not the measure.
- Up to 90 cores and 250 GB RAM, and only while MemAvailable stays above 500 GB.

---

## 13. Current state

- **Running:** the label-shuffle control. Its log, its exact argv and its metrics json are all
  kept together in the session scratchpad and under `training/runs/`. 1,155 train files / 570
  blueprints, 285 held-out files / 150 blueprints, 20 epochs.
- **37/37 tests pass** (`test_correction_head.py`).
- All code and documents described here are committed.

### Open actions

1. **Implement 5-fold cross-validation** (§9.3). Next code task.
2. **Fix the merge at source** so the two ambiguous examples are recoverable, before the full cache.
3. **Ragged pooling** to replace the padded collate (§11).
4. Decide `lam` arms once the control reports.

### Companion document

`docs/correction_head_run_description.md` — the full run description with nine numbered concerns,
also domain-term-free. Read it second.
