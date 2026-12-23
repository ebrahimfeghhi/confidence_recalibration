# Correction head — combined brief and results

Written 2026-12-03. This supersedes the 2026-12-02 handoff by folding the measured results into
it.

**Two deliberate restrictions on this document.** It uses **no domain terms** — every concept is
in the neutral vocabulary of the glossary in §1, so no field knowledge is needed to reason about
any of it. It also contains **no repository links and no file or directory paths**: components are
named by what they do. Both restrictions are intentional; exact paths, identifiers and one
withheld citation (§12) can be supplied separately on request.

Where the original handoff's expectations were wrong, this document says so rather than quietly
updating them.

---

## 1. Glossary — read this first

| term | meaning |
|---|---|
| **example** | one problem instance. 50 cached, **48 used** — two are excluded, see §7b. |
| **blueprint** | one shared starting context for an example. Produces 15 **candidates**. 750 cached, **720 used**. |
| **candidate** | one generated output from a blueprint. |
| **group** | one of the two labelled parts of a candidate. |
| **group pair** | the specific pair of groups that gets scored. An example may have several. |
| **record** | one candidate scored for one group pair. The unit of everything. 22,950 cached, **21,421 used**. |
| **quality** | reference-based correctness of a record, in [0, 1]. The training target. |
| **frozen score** | the existing model's scalar for a record. What we must beat. |
| **table** | the existing model's per-pair output: for each ordered pair of points, a distribution over 64 ordered bins of a per-pair auxiliary quantity. The frozen score is computed from it. |
| **point** | one indexed element of a candidate; a group is a set of points. |
| **agreement** | a candidate's mean similarity to its 14 siblings. Uses no reference. The confound, and — as it turns out — the winner. |

**A cache file is not a blueprint.** One file is one `(group pair, blueprint)`. A blueprint carries
**2.04 group pairs on average** and its 15 candidates are **shared** across them. So 1,530 files
are **750 blueprints**, and any n quoted per file overstates the independent evidence by ~2x.
Every run prints both counts.

The population used throughout is **48 examples / 720 blueprints / 1,440 files / 21,421 records**.

---

## 2. The problem

The table holds, per ordered pair of points, a 64-bin distribution over a per-pair auxiliary quantity. The frozen
score collapses it in three steps:

1. `s[i,j] = sum_b p[i,j,b] * w(b)` — 64 bins to one scalar, fixed monotone decreasing `w`.
2. row-mean over the other group's points.
3. **maximum over rows.**

64 numbers per pair become one and never reappear; one point decides the score.

**Measured failure of the frozen score.** Variance decomposition: **78.8% between examples, 19.7%
between blueprints of one example, 1.4% within a blueprint.** Selection among candidates reads
only that 1.4%. And within a blueprint the frozen score tracks the wrong thing — **agreement
explains 12.2% of its variance, quality only 2.0%.** On the candidate axis a perfect selector
gains **+0.1173** mean quality over a random pick; the frozen score captures **+0.0070, i.e. 6%.**

So the headroom is large and the existing score reads agreement, not correctness. **That framing
survived contact with the results. The proposed remedy did not.**

---

## 3. The model

The existing model stays **frozen**; nothing is fine-tuned.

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

- **66 inputs**: `s[i,j]` (1), geometric distance between the two points rescaled by a fixed constant (1), 64 bin
  probabilities (64).
- **~9,600–10,600 parameters**.
- **Final layer zero-initialised**, so an untrained model reproduces the base exactly. Tested.
- **The base is calibrated**, not raw — see §6.

---

## 4. The loss

```
resid    = score - quality
L_abs    = mean(resid^2)
L_within = mean((resid - group mean of resid)^2)
L        = L_abs + lam * L_within
```

The centring group is **(blueprint, group pair)**.

`L_within` is blind to a group's level by construction — add a constant to every prediction in a
group and it does not move. `L_abs` stays because `L_within` alone would let scores drift until
they stopped being comparable between groups.

**Three checks, all passing:** (1) a per-group constant shift leaves `L_within` bitwise unchanged
and moves `L_abs`; (2) at equal group sizes `L_abs == L_within + mean(group-mean resid^2)` to
1e-12; (3) at init `L_abs` equals the base's own squared error exactly.

The loss uses the **unclipped** output; clamping to [0, 1] happens only for reported metrics.

---

## 5. The headline metric

**Selection-gain fraction.**

```
gain fraction = sum over groups (quality of top-scored - group mean quality)
                / sum over groups (best quality in group - group mean quality)
```

1.0 perfect, 0.0 no better than average, negative worse. A **ratio of sums**, not a mean of
ratios, so each group is weighted by how much quality was available to win in it, and a group with
no spread contributes 0 to both sums — **no skip threshold needed**.

Mean within-group rank correlation is **secondary**, at a threshold **fixed at 0.05 before any
run**: the baseline moves 0.044 between thresholds 0.00 and 0.10, more than any result worth
reporting.

**A rescale cannot move any rank metric.** A positive-slope affine map is monotone, so gain
fraction, both correlations and selected quality are *bitwise identical* for the raw and rescaled
frozen score. That is why the headline is a rank metric — and, as §9 shows, it is also why part of
the objective is spending gradient on something the headline cannot see.

**Partial-correlation diagnostic.** Inside each group, residualise **both** score and quality on
agreement, then correlate the residuals. What survives is ranking ability agreement cannot account
for. Agreement's own partial is ~0 by construction and is not evidence of anything.

---

## 6. Why the base is calibrated

The frozen score is nowhere near the quality scale (root mean squared residual 0.307). A model
learning **nothing but a scale and offset** gets:

| | `L_abs` | `L_within` |
|---|---|---|
| raw frozen | 0.093831 | 0.020552 |
| calibrated | 0.066476 | 0.020101 |

**A 29% cut in `L_abs` for a 2.2% move in `L_within`.** Both losses can fall with no ranking
improvement at all. The default folds a least-squares scale+offset, **fitted on training records
only**, into the additive base, so the head starts past the rescale. Every report prints
frozen / rescaled / head rows for both rank metrics and both losses, so a rescale is visible
rather than credited.

Equal pull between the two loss parts is at **lam 2.31** after calibration. Runs to date used
**lam 1**, i.e. below balance — see §11.

---

## 7. Data

| what | size |
|---|---|
| tables, uncompressed, all 64 bins, both directions | 1,530 files, 186 GB |
| distances, one direction (symmetric) | 1,530 files, 1.5 GB |
| labels: quality, frozen score, agreement | 244,710 rows |

Both caches verified complete (22,950/22,950 records load, zero failures). The distances are the
**same ones the frozen model computes internally**, built through the identical code path as the
tables, so a distance and a table always describe the same candidate. The loader refuses to
proceed unless index arrays match the table file, and selects candidates **by identity, not
position**.

### Two data defects, both handled

**(a) 397 of 22,950 records (1.7%) had a mis-assigned frozen score.** Not non-determinism — **309
of the 397 carry the score of a *different group pair* of the same blueprint**; the label row was
matched to the wrong group pair. The training base was never affected (it is recomputed from the
cached table, not read from the label column). Quality labels are mostly intact but measurably
elevated: for affected records the stored quality equals a sibling group pair's at **6.5%** against
a **1.3%** background. Those 397 are **dropped by default**, applied *before* the tables are
sliced.

**(b) Two examples have a genuinely ambiguous merge key** — two different group pairs resolve to
the same joining key, so a quality label there can attach to the wrong group pair even where its
score happens to match, which means (a)'s drop cannot catch it. Call them **EX-A** and **EX-B**.
All other 98 cached group pairs have a unique key. **Both examples are excluded** (90 files).
**The merge should be fixed at source before the full cache is built — still open, still not
done.**

---

## 8. Baselines — what has to be beaten

| | selection-gain fraction |
|---|---|
| frozen score, all 50 | **+0.029** |
| agreement, all 50 | **+0.152** |
| frozen, unweighted per-example mean | +0.0273 ± 0.0424 |
| agreement, unweighted per-example mean | +0.1197 ± 0.0291 |

**The frozen score's selection gain is statistically indistinguishable from zero.** Agreement is
five times larger and clearly above zero. **Agreement is the number to beat, not the frozen
score.**

Per-example spread is enormous — frozen gain ranges from **−0.652 to +0.614**. The oracle
denominator is *not* concentrated: top example 7.0% of total oracle gain, top 2 13.4%, top 5
26.2%, top 10 40.9%, so the headline is not hostage to one or two examples.

**A single split was shown to be misleading.** On an earlier 40/10 split the frozen score scored
**+0.0052 on train and +0.0912 held out**, while agreement went the other way. One random split
produced two qualitatively different halves. Hence five folds.

---

## 9. RESULTS

Five folds over the 48 examples, each example held out exactly once, every fold trained the same
fixed 20 epochs so no checkpoint is chosen on a test fold. Fixed random seed. All five folds completed;
none crashed, none was cut short.

### 9.1 The headline

**The correction head does not improve selection, and the free agreement baseline beats it.**

| selector | pooled gain fraction, 48 examples | pooled partial corr |
|---|---|---|
| **agreement** (free, no reference, no training) | **+0.1521** | — |
| frozen score | +0.0195 | +0.0237 |
| head, no-distance ablation | +0.0195 *(identical to frozen)* | +0.0237 |
| **head, main arm** | **−0.0186** | **−0.0016** |

- head vs agreement: head wins in **18 of 48**, paired Wilcoxon **p = 0.0442**
- head vs frozen: head wins in **25 of 48**, paired Wilcoxon **p = 0.7411**

So the head is significantly worse than a free baseline and indistinguishable from the score it
was built on.

### 9.2 It fails where it matters most

Pooled gain on the ten examples with the **most** oracle headroom: **−0.0983**. On the ten with
the **least**: **+0.1054**. `corr(headroom, gain) = −0.197`. This is also why the pooled figure
(−0.0186) and the unweighted per-example mean (+0.0160) disagree in sign: the pooled ratio weights
each example by the quality actually available to win in it, and the head is worst precisely
there.

### 9.3 The ablation — the sharpest result

Remove the distance input (65 columns instead of 66, same folds, same random seed). The head becomes
**exactly the frozen score**:

| fold | frozen | head, no distance | identical |
|---|---|---|---|
| 0 | +0.0752 | +0.0752 | yes |
| 1 | +0.0028 | +0.0028 | yes |
| 2 | −0.1739 | −0.1739 | yes |
| 3 | +0.0430 | +0.0430 | yes |
| 4 | +0.1343 | +0.1343 | yes |

Every pooled figure matches to four decimals, and "head beats frozen in **0 of 48** examples" with
Wilcoxon `p = nan`, because every per-example difference is **exactly zero**.

**Reading.** Without distance the head learns a **pure per-group shift and nothing else**, and a
per-group shift cannot change any within-group ordering. Therefore `s` and the 64 bins, pooled
over pairs, carry **nothing that reorders candidates within a blueprint.** The only thing that
moves rankings at all is the distance input — and it moves them net harmfully (+0.0195 → −0.0186,
partial +0.0237 → ~0), helping where the frozen score is bad and hurting where it is good. Only
the across-example correlation moves under the ablation, and it moves *down*, i.e. the shift makes
across-example calibration worse while leaving selection untouched.

### 9.4 Per-fold detail, and why one split could never have settled this

| fold | train files / blueprints | held records | frozen | agreement | head | partial head / frozen | base_w |
|---|---|---|---|---|---|---|---|
| 0 | 1,125 / 570 | 4,620 | +0.0752 | **+0.2387** | +0.1586 | +0.0619 / +0.1081 | −0.0172 |
| 1 | 1,155 / 570 | 4,275 | +0.0028 | **+0.0151** | −0.0111 | −0.0227 / −0.0160 | +0.0006 |
| 2 | 1,185 / 570 | 3,825 | −0.1739 | **+0.0465** | −0.0744 | −0.0445 / −0.0846 | +0.0001 |
| 3 | 1,170 / 585 | 4,049 | +0.0430 | **+0.1868** | −0.1241 | −0.0296 / +0.0141 | −0.0420 |
| 4 | 1,125 / 585 | 4,652 | +0.1343 | **+0.2436** | −0.0219 | +0.0084 / +0.0708 | +0.0126 |

**Agreement leads on every one of the five folds**, by +0.018 to +0.265. The frozen score's own
gain runs from −0.1739 to +0.1343 — a range far wider than any effect being tested, which is
exactly why the pooled record-level ratio is the only defensible headline.

`base_w`, the final layer's weight on the calibrated base, stays within ±0.042 of zero on every
fold: the head barely reads its own starting point, consistent with a correction that is mostly a
per-group shift plus within-group noise rather than a reweighting of the base's ordering.

### 9.5 The capacity control — passes, so the negative is real

Quality permuted within each training group; held-out labels untouched.

A **group-constant predictor** has `L_within` exactly equal to the pooled within-group **variance
of quality** — computable in closed form and **unchanged by shuffling quality inside a group**, so
the same floor applies to the control and to a real-label run.

| side | records | groups | floor | control's final |
|---|---|---|---|---|
| training | 17,217 | 1,155 | **0.019956** | **0.02017** (+0.9%) |
| held out | 4,204 | 285 | **0.023135** | 0.023892 (+3.3%) |

Training `L_within` never left the floor across all 20 epochs (0.02007 … 0.02017). **No
memorisation.** And no leak: the head's held-out within-group correlation against true labels went
+0.0059 → **−0.0241** over 20 epochs against a frozen baseline of **+0.0563**, never approaching
it.

**The original pass criterion for this control was wrong**, and that is worth carrying forward: a
held-out correlation near zero is the *expected* outcome with labels permuted inside groups and
says nothing about capacity. The training-loss-against-floor reading is the one that carries the
information.

### 9.6 The finding nobody asked for: the pooling is inert

Effective pair count per record, `1/Σp²`, logged for the first time: **median 67,025–98,000, 5th
percentile 5,112.** The softmax over pairs spreads its weight across tens of thousands of pairs —
the importance mechanism is **not selective at all**, and the architecture's one learned pooling
choice has degenerated to very nearly a uniform average. The head is therefore close to "mean of
66-column pair features plus a per-group shift". **This may be the whole story of the negative
result.**

A side consequence: pair subsampling, previously argued to be unsafe, **is** safe here — bias
scales as `1/(m·ESS/N)` and the ratio estimator is far into its consistent regime. That reopens a
large throughput lever.

### 9.7 THE GAP IN ALL OF THE ABOVE: we never showed the model can fit the training set

This was found on 2026-12-03, after the five folds, and it reframes everything in §9.1–9.4.

Reading each fold's own **training** dump against the group-constant floor:

| fold | training records | floor | head | head − floor |
|---|---|---|---|---|
| 0 | 16,801 | 0.021187 | 0.021196 | **+0.000009** |
| 1 | 17,146 | 0.022784 | 0.022472 | −0.000312 |
| 2 | 17,596 | 0.020914 | 0.020733 | −0.000181 |
| 3 | 17,372 | 0.017905 | 0.018021 | **+0.000116** |
| 4 | 16,769 | 0.020139 | 0.020237 | **+0.000098** |

Mean **−0.000054**, and **worse than the floor in 3 of 5 folds**. After 20 epochs on its own
training records, with real labels, the head is indistinguishable from emitting **one constant per
group** — i.e. zero within-group discriminative fit.

**So §9.1 is an optimisation or representation failure, not a generalisation failure, and the
held-out numbers are uninformative until a deliberate overfit run drives training `L_within`
clearly below the floor.** This is the single most important correction to the earlier plan, which
jumped straight to cross-validated generalisation.

Two contributing factors found while checking this:

- The folds passed **weight decay 1e-4** even though the trainer's default is 0. Not nothing on a
  ~10,600-parameter model.
- At lam 1, `L_abs` is ~3x `L_within` by magnitude (0.0605 vs 0.0201), so most of the gradient
  pulls toward **absolute** quality — which a monotone rescale satisfies and which the rank
  headline is **provably blind to** (§5).

### 9.8 Status of the overfit run

Set up and started: all but one example training (47 of 48 — the splitter floors the held-out
count at one), **weight decay 0.0**, 100 epochs with the cosine horizon pinned to 100, per-epoch
training-side reports added at no extra forward pass, and an option added to train on **every**
example for a follow-up. 1,410 files / 705 blueprints, 235 steps/epoch.

It completed **one epoch** — `L_within` 0.02039 at 104.8 s/epoch, projecting ≈2.9 h for the full
run — and was then **stopped by operator decision** to return the accelerator to a lower-priority
background job. No result. A rerun starts from epoch 0. **This is the next thing to run, and no
further conclusion about the method should be drawn until it has.**

---

## 10. The central risk — restated, and now partly resolved

Apart from the distance, **every input is the frozen model's own output.** The original worry was
that a head reading that output would simply **re-learn agreement**, more sharply, and improve
every metric while being the same mistake with more parameters.

**What actually happened is worse and cleaner:** it did not re-learn agreement, and it did not
learn anything else either. The partial correlation went to ~0 rather than staying high, and the
ablation showed the frozen model's own outputs reorder nothing. The risk was real but the failure
mode was one step earlier than predicted.

**Do not report a positive result without the partial correlation and the no-distance arm.** That
rule stands and has now proved its worth twice.

---

## 11. Open questions, in priority order

1. **Can it fit at all?** Rerun the overfit arm to completion (§9.8). Everything else is
   conditional on this.
2. **lam.** Most of the gradient currently pulls toward a quantity the headline cannot see. Sweep
   it and read penalty against loss rather than deriving a value. There is now a five-fold
   baseline to read a sweep against.
3. **The inert pooling (§9.6).** The one learned pooling choice does no work. Candidate fixes:
   concatenate order statistics (sum, max, mean) alongside the attention output rather than
   relying on attention alone; sharpen or temperature-scale the softmax.
4. **The target.** Selection reads only within-group order, and only 1.4% of score variance lives
   there. Nothing in the current objective concentrates capacity on that 1.4%.
5. **Inputs (§12).** The ablation says the current inputs reorder nothing. This is the strongest
   argument for adding information rather than tuning what is there.
6. **Fix the merge at source** so EX-A and EX-B become usable before the full cache is built.

---

## 12. What a comparable published method does differently

A 2026 peer-reviewed method addressing the **same problem family** — ranking generated candidates
by predicted quality, with the same set-pooling shape — was reviewed for contrast. *Its citation
and name are withheld here only because they would reveal the domain; available on request.*

It is **architecturally very close to this model**: a set network over pairs of points within a
distance cutoff, fed per-pair geometric distance, the per-pair error value, and the frozen model's
scalars. Five things it has that this model does not:

| it has | this model has | why it may matter |
|---|---|---|
| **per-point categorical type embedding** (one-hot, or learned) | nothing | its own ablation: distance + the one-hot type **alone** already beats both baselines it compares against |
| **positional encoding** of the index pair | nothing | tells the network *where* in the index space a pair sits |
| pooling = `[attention ‖ sum ‖ mean ‖ max ‖ set size]` | one attention softmax, **measured inert** (§9.6) | sum and max are exactly the statistics a uniform softmax destroys |
| pooled vector **standardised across the candidates of one example** | nothing | an architectural device aimed straight at the within-blueprint variance that selection reads |
| loss = Huber on logit-transformed quality **+ differentiable soft rank correlation within example, gated by a relevance weight from the within-example label spread + pairwise gap matching** | `L_abs + lam * L_within` | it optimises rank directly, and *down-weights examples with no spread to win* — the loss-side analogue of this project's headline metric |

It also trains on roughly **4,600 examples** against this project's 48, and reports **per-example
rank correlation 0.178 against the frozen baseline's 0.134**.

**The critical reading of that last number.** The published best-in-class buys **+0.044 rank
correlation** on exactly the axis this project cares about, from two orders of magnitude more
training data. Its headline advantage is much larger on *absolute* error (0.175 against 0.289) —
which is the quantity a monotone rescale satisfies and which a rank headline is blind to (§5). So
the achievable prize on the within-example ranking axis appears genuinely small, and should be
weighed before committing to building any of the five items above.

---

## 13. Verification already in place

- **41/41 tests pass.** Coverage includes: zero-init reproduces the base exactly; permutation
  invariance over pairs; padding excluded from pooling; a per-group constant shift leaves
  `L_within` bitwise unchanged; `L_abs` decomposes into within + between at equal group sizes;
  the frozen score recomputed from cached tables matches an independent reference implementation;
  effective pair count agrees across both memory layouts; the diagnostics are read-only (no
  gradient, no parameter movement); checkpoints round-trip the calibration constants; and the
  splitter's floor behaviour is asserted rather than assumed.
- **The fold pipeline validates itself**: it reproduces two independently known baselines to four
  decimals (frozen **+0.0195**, agreement **+0.1521**).
- **The faster memory layout was verified before use**: digit-for-digit agreement with the
  reference run on eight metrics, at 5.7x the speed.
- **A loss reconstruction self-validates**: predicted `L_within` for a no-op model 0.023533 against
  the logged 0.023533, confirming cohort, filters and calibration constants.

### One correction made to this project's own analysis

An earlier reading attributed a `L_within` difference entirely to added noise and called the result
"noise, not flattening". That was one equation with two unknowns. Direct measurement showed the
correction is **anti-correlated with the base** (−0.653, −0.408 at ratio 0.28), so covariance
carries most of the difference. The conclusion was withdrawn. The arithmetic is kept on record
because the trap is easy to re-enter.

---

## 14. Operational constraints — hard rules

- **One designated accelerator only.** A background candidate-generation job is **second
  priority** but is currently running; it does not advance on failure, so stopping its worker halts
  cleanly without skipping ahead, and it resumes from its own output. A long-lived reservation
  process on the same accelerator must not be touched.
- The accelerator is not visible by default in this shell; it must be exported explicitly or the
  framework reports no device available.
- **Never kill by pattern.** Pattern-matching process killers match the shell running them and
  have self-terminated a session. Terminate exact process ids or exact process groups only.
- For processes belonging to others, use the provided inventory helper, never a process-table scan.
- **Never launch, relaunch, resume or stop an accelerator run without asking. Never delete data
  without explicit per-path approval. Never hand-build a launch command line** — copy it from a
  reference run, because hand-retyping produced four failures in twenty minutes once.
- Disk is a **quota**: 3,072 GiB hard, no grace; flag at 2,765 GiB. Free-space tools are not the
  measure.
- Up to 90 cores and 250 GB RAM, and only while system available memory stays above 500 GB.

---

## 15. Current state, 2026-12-03

| | state |
|---|---|
| five folds, main arm | complete, §9.1–9.4 |
| no-distance ablation | complete, §9.3 |
| capacity control | complete and passing, §9.5 |
| **overfit / can-it-fit arm** | **1 epoch done, stopped by operator decision; no result. The next thing to run.** |
| background candidate generation | running, resumed at 4,686 of 6,555 units, zero failures to date |
| accelerator | held by candidate generation plus the reservation process; no training run live |
| code | the two new options are merged into the shared code, tested and ready; weight decay 0.0 saved in the run's recorded command line |
| disk | 520 GiB of quota headroom |

### The one-line summary for a new agent

The frozen score reads similarity-between-siblings rather than correctness, and a free
similarity-based baseline beats both it and the learned head. The learned head is negative on the
headline metric; its ablation proves the frozen model's own outputs reorder nothing within a
blueprint; and the capacity control rules out memorisation and leakage. **But the head also cannot
fit its own training set, so the negative result is not yet attributable to the method rather than
to the optimisation — and closing that gap is the next step, not another generalisation arm.**
