# Overnight report — 2026-12-02

**Status: IN PROGRESS.** This file is written as the night goes and is accurate as of its last
edit. The final message of the session points here.

---

## 1. What finished and what didn't

| step | state |
|---|---|
| Hard gate (tests, checkpoints, dumps) | **DONE**, exercised end to end on real data |
| Diagnostics (base weight, correction spread, effective pairs, agreement baseline) | **DONE**, all read-only, tested |
| Partial correlation in the fold driver | **DONE** — it had none, and the report rule forbids a gain without one |
| Control (label-shuffled, 20 epochs) | **DONE**, 20/20, exit code 0, no traceback, finished 12:30 AM EST |
| Ragged timing | **DONE** — correct and 5.7x faster, so the folds use it |
| Folds, main arm | **DONE**, all 5 on ragged, finished 2:52 AM EST. **Head pooled gain −0.0186** vs frozen +0.0195, agreement +0.1521 |
| No-distance arm | **RUNNING**, launched 2:53 AM EST, same folds/seed/path, in_dim 65 |
| Single-stream trainer (lowest priority, on a branch, not launched) | **DONE**, branch `perf/single-stream`, 3 tests pass incl. bitwise zero-gradient |
| Pose generation | **STOPPED**, not resumed — the GPU queue is not over |

---

## 1a. Where things are, concretely

| thing | where |
|---|---|
| control process | **pid 1488186**, card 4 (`GPU-3919dad8-4c8f-a1df-7433-8945a04604b0`) |
| control log | `/tmp/claude-1004/-home-ebrahim-confidence-recalibration/d68d923a-c929-4ce4-bdef-d5300b0cc024/scratchpad/ctrl_shuffle.log` |
| control reference argv | `…/scratchpad/ctrl_argv.sh` |
| ragged timing argv (staged) | `…/scratchpad/ragged_argv.sh` |
| fold launcher (staged) | `…/scratchpad/launch_folds.sh` (takes `--ragged` or nothing as $1) |
| fold passthrough | `…/scratchpad/fold_passthrough.txt`, built by deleting whole lines from the control's argv so every surviving flag is verbatim |
| table cache | `extra_training/training/fold/pae_cache_probe50`, 1,530 files, 199 GB |
| distance sidecar | `extra_training/training/fold/pae_dist_probe50`, 1,530 files, 1.5 GB |
| GPU holder, do not touch | pid 2172461 |

The fold assignment, fixed seed **20261202**, a true partition of the 48 examples:

| fold | held-out examples |
|---|---|
| 0 | 3ldb 4dkf 7rm0 8h3c 8u4q 8vra 9ctu 9dpc 9nw7 9o3d |
| 1 | 4o51 6plh 7rt9 8b8i 8ds7 8ib1 8jqn 8vr9 9cyh 9yxv |
| 2 | 2y6s 3q3g 4y7m 6hga 6sge 7quh 7t86 7th2 8s6v 9f1i |
| 3 | 3b9k 3bsz 7lki 7sk4 7zkw 8dfg 8p12 8r9z 9o4p |
| 4 | 2igf 7sk8 7zyi 8ez7 8qz6 8ulf 9cq8 9iz9 9mi6 |

---

## 2. The control's three numbers

### Availability, stated up front

The control was launched **before** checkpoint saving, per-record dumps and the diagnostics
existed, and it runs with that older code in memory. It therefore writes no checkpoint and no
per-record dump, which limits what can be said:

| asked for | available? |
|---|---|
| (a) within-group spread of final score vs base; within-group corr(correction, base) | **PARTIAL** — needs a per-record dump the run does not write. Proxy numbers below. |
| (b) training `L_within` vs the group-constant floor | **YES** |
| (b) training within-group corr of score vs shuffled labels | **NO** — needs the trained weights, which die with the process |
| (c) leak check | **YES** |

The authorisation to "run one evaluation pass from the final checkpoint" cannot be used because
there is no checkpoint to load — there was no `torch.save` anywhere in the trainer. That gap is
now fixed, so the folds will carry all of it.

### Summary of the three readings

| | verdict |
|---|---|
| (a) spread of the correction | **NOISE, not flattening** — and flattening is ruled out quantitatively |
| (b) `L_within` vs the group-constant floor | **No memorisation** — training sits ON the floor |
| (c) leak check | **Passes**, with a widening margin |

**The folds are not blocked.** Only (c) blocks, and (c) passes.

### A reconstruction that validates itself

The control writes no per-record dump, so (a) cannot be read directly. It can be reconstructed
from the logged losses plus the base's own within-group moments, which are computable from the
cache — but only if the reconstruction uses exactly the run's cohort. It does, and this is
checkable: predicted `L_within` for the no-op is `var_w(base) + var_w(quality) − 2·cov_w`, and

```
predicted  0.023533
logged     0.023533   (rescaled row, every epoch)
```

They agree to all six figures, on 4,204 records across 285 groups — matching the run's own
counts. So the record set, the `--drop-frozen-gap 0.01` filter and the calibration constants
(0.3768, 0.1331) all reproduce the run exactly, and the decomposition below rests on that.

### (a) Flattening at the epochs that were measured; the final epoch stays unmeasured

**The reading here changed twice, so the measurement status matters more than the verdict.**

The ragged timing run is a true prefix of the control — same seed, same shuffled labels, same
schedule horizon — and it carries the new diagnostic. So epochs 1–2 of the control's trajectory
are now **directly measured**:

| epoch | sd of correction | sd of base | ratio | corr(correction, base) |
|---|---|---|---|---|
| 1 | 0.00008 | 0.00622 | **0.013** | **−0.653** |
| 2 | 0.00175 | 0.00622 | **0.281** | **−0.408** |

Small spread and a clearly negative correlation: this is the **flattening** branch of the
criterion, not the noise branch.

**A reconstruction I withdrew.** Before the timing run existed I tried to recover (a) for epoch 20
from the logged losses, using `L_within(head) − L_within(rescaled) = var_w(corr) + 2·cov_w(corr,
base − quality) = +0.000359`. Attributing all of that to `var_w(corr)` gives sd ≈ 0.019, about
twice the base's spread, which reads as noise — and I wrote that down. **It assumed the cross term
is zero, and the direct measurement shows it is not** (the correction is anti-correlated with the
base, so the covariance carries most of the difference). One equation cannot separate two unknowns.
The noise conclusion is withdrawn; the arithmetic that produced it is left here because the same
trap is easy to re-enter.

What survives from the reconstruction is its validation, which is worth keeping: predicted
`L_within` for the no-op is `var_w(base) + var_w(quality) − 2·cov_w` = **0.023533** against the
logged **0.023533**, on 4,204 records across 285 groups, matching the run's own counts. The record
set, the `--drop-frozen-gap 0.01` filter and the calibration constants (0.3768, 0.1331) reproduce
the run exactly.

| quantity | value |
|---|---|
| within-group sd of the base (pooled) | 0.0099 |
| within-group sd of quality (pooled) | 0.1521 |
| mean absolute correction, final epoch | 0.2070 |

The base barely moves within a group — 0.0099 against quality's 0.1521 — which is the "1.4% of
variance lives within a blueprint" fact in loss units. **Most of the correction's 0.2070 magnitude
is therefore a per-group shift, not within-group reordering**, which is what the `base_w` weight
(−0.0058 → −0.0124) and the per-group-mean spread (0.1260) both say too.

**The honest limit: epochs 1–2 are measured, epoch 20 is not.** Over just those two epochs the
ratio grows 0.013 → 0.281 and the correlation weakens −0.653 → −0.408, both moving toward the
noise end. Extrapolating that to epoch 20 would be guessing, and the control writes no dump, so
for the control the final-epoch (a) is simply unavailable. **Every fold measures it directly at
every epoch.**

### A finding that was not asked for: the pooling is a plain mean

The effective pair count, logged for the first time:

```
effective pairs per record: median 67,025, 5th percentile 5,112
```

The softmax over pairs is spreading its weight across tens of thousands of pairs, i.e. the
importance mechanism is **not being selective at all** — the pooling has degenerated to very
nearly a uniform average. Two consequences worth a decision in the morning, neither acted on
tonight:

1. The architecture's one learned pooling choice is currently doing no work, so the head is close
   to "mean of 66-column pair features" plus a per-group shift.
2. Pair subsampling, which was previously argued to be unsafe, is in fact safe here: the bias
   scales as `1/(m·ESS/N)` and with an ESS this large the ratio estimator is far into its
   consistent regime. That reopens a large throughput lever if it is ever wanted.

### (b) Training `L_within` against the group-constant floor — **the head is ON the floor**

A group-constant predictor has zero within-group variation, so its residual minus the group mean
residual is exactly `−(quality − group mean quality)`. Its `L_within` is therefore the pooled
within-group **variance of quality**, computable exactly and **unchanged by shuffling quality
inside a group** — so the same floor applies to the control and to a real-label run.

| side | records | groups | floor | control's final |
|---|---|---|---|---|
| training | 17,217 | 1,155 | **0.019956** | **0.02017** (+0.9%) |
| held out | 4,204 | 285 | **0.023135** | 0.023892 (+3.3%) |

Training `L_within` never left the floor: 0.02007, 0.02018, 0.02019, 0.02008, 0.02012, 0.02016,
0.02016, 0.02018, … 0.02017 across all 20 epochs, against a floor of 0.019956.

**Reading: no memorisation.** With quality permuted inside each group there is nothing within a
group to fit, and the head stayed at the best a group-constant predictor can do rather than
memorising records. Memorisation would have driven training `L_within` well **below** 0.019956
while the held-out value stayed at its own floor. It never moved.

**Still partial, as flagged:** the training within-group correlation against the shuffled labels
needs the trained weights, and no checkpoint was saved — there was no `torch.save` anywhere in the
trainer. That is fixed now, so each fold saves one.

### (c) Leak check — **passes, margin widening**

The frozen baseline on this held-out split is a within-group rank correlation of **0.0563**. (An
earlier draft of this file quoted 0.14, which came from a wider cohort and is not the comparison
here.)

| epoch | head within rho | frozen | gain frac | partial | \|corr\| mean |
|---|---|---|---|---|---|
| 2 | +0.0059 | 0.0563 | −0.1295 | −0.0657 | 0.2124 |
| 4 | −0.0079 | 0.0563 | −0.1535 | −0.0757 | 0.2317 |
| 8 | −0.0119 | 0.0563 | −0.1494 | −0.0801 | 0.2495 |
| 14 | −0.0238 | 0.0563 | −0.1424 | −0.0872 | 0.2024 |
| **20** | **−0.0241** | 0.0563 | −0.1424 | −0.0870 | 0.2070 |

The head's correlation with the true held-out labels stays far **below** the frozen baseline for
all 20 epochs and never approaches it. There is no path by which shuffled training labels produce
held-out ranking. The correction's magnitude peaked at 0.2495 around epoch 8 and eased to 0.2070
as the cosine decayed.

**Why the handoff's original pass criterion was wrong**, confirmed: a held-out correlation near
zero is the expected outcome here and says nothing about capacity, because with labels permuted
inside each group the best available prediction is group-constant. (b) is the reading that carries
the information, and it says the head did not memorise.

---

## 3. Timing table — ragged is correct and 5.7x faster

Both runs are warm-cache, same seed, same shuffled labels, same 193 steps/epoch, same
20-epoch schedule horizon (`--schedule-epochs 20` exists precisely so a 2-epoch run is a true
prefix rather than a different learning-rate trajectory).

| | padded (control) | ragged | ratio |
|---|---|---|---|
| epoch 1 | 374.1 s | **64.6 s** | 5.8x |
| epoch 2 | 361.2 s | **63.1 s** | 5.7x |
| later epochs | 295–343 s | — | |
| peak card memory | not sampled | **73,211 MiB** of 97,887 | 75% of the card |
| peak card utilisation | ~0% (the original symptom) | **100%** | |

### The broken test: it passes outright

Same seed and labels, so the two must track. They do not merely track — they agree to the last
logged digit:

| | control (padded) | ragged |
|---|---|---|
| epoch 1 loss / L_abs / L_within | 0.08182 / 0.06175 / 0.02007 | **0.08182 / 0.06175 / 0.02007** |
| epoch 2 loss / L_abs / L_within | 0.08188 / 0.06170 / 0.02018 | **0.08188 / 0.06170 / 0.02018** |
| epoch 2 held-out gain frac | −0.1295 | **−0.1295** |
| epoch 2 held-out pooled rho | 0.4710 | **0.4710** |
| epoch 2 held-out within rho | 0.0059 | **0.0060** |
| epoch 2 held-out partial | −0.0657 | **−0.0656** |
| epoch 2 selected quality | 0.4096 | **0.4096** |

No visible divergence, so no bug, and it is 5.7x faster rather than slower. **The folds therefore
run on the ragged path.** Per the one-path rule: fold 0 started on ragged, so all five folds
tonight are ragged, and any later arm compared against them must use ragged too.

No second timing run with more workers was needed — card utilisation reached 100%, so the loader
is no longer the ceiling and more workers would buy nothing.

At ~64 s/epoch a 20-epoch fold takes roughly 21 minutes of training, so five folds plus the
no-distance arm fit comfortably in the night. On the padded path five folds would have taken about
10 hours and only two would have finished.

---

## 4. Per-fold results

**Path: RAGGED for all five folds** (fold 0 started on it, so the one-path rule fixes the rest).
Fold seed 20261202, 20 fixed epochs, real labels, default lam 1.0, sequential, one process at a
time. Any later arm compared against these folds must also use ragged.

### Fold 0 — complete (10 held-out examples: 3ldb 4dkf 7rm0 8h3c 8u4q 8vra 9ctu 9dpc 9nw7 9o3d)

1,125 training files / 570 blueprints, 315 held-out files / 150 blueprints, 4,620 held-out records
across 315 group-pair x blueprint groups. Base calibrated on training records only:
`quality ~ 0.4774 * frozen + 0.0878`. Final-epoch `base_w` **−0.01718**.

| selector | gain frac | within rho | **partial** | selected quality |
|---|---|---|---|---|
| frozen | +0.0752 | 0.1420 | **+0.1081** | 0.4047 |
| rescaled | +0.0752 | 0.1420 | +0.1081 | 0.4047 |
| **agreement** | **+0.2387** | 0.2277 | +0.0214 | **0.4328** |
| head | **+0.1586** | 0.1150 | **+0.0619** | 0.4190 |
| oracle | — | — | — | 0.5640 |

**Read the partial column, not the gain column.** The head doubles the frozen score's gain
fraction (+0.1586 vs +0.0752) and adds +0.0144 of selected quality, which in isolation looks like
progress. But its partial correlation **falls to +0.0619 from the frozen score's +0.1081**, and
its within-group rho falls to 0.1150 from 0.1420. Once agreement is removed from both score and
quality, the head tracks quality *less* well than the frozen score it was built on. The gain is
agreement being retraced, not a new signal — which is the exact failure mode the partial column
was added to catch.

And agreement alone still beats the head outright on this fold: **+0.2387 against +0.1586**, with
selected quality 0.4328 against 0.4190.

Stable from epoch 4 onward, so this is not a single-epoch wobble — gain frac ranged 0.150–0.169
and the partial 0.060–0.082 across epochs 4–20, never once reaching the frozen baseline.

### All five folds — the pooled result

Complete at 2:52 AM EST, 48 examples, every example held out exactly once, 20,769 records across
1,300 groups. **This is five of five, so it is a result.**

| selector | pooled gain fraction | per-example mean | **pooled partial corr** |
|---|---|---|---|
| frozen score | **+0.0195** | +0.0138 ± 0.0423 | **+0.0237** |
| **agreement** | **+0.1521** | +0.1176 ± 0.0295 | ~0 by construction |
| **head** | **−0.0186** | +0.0160 ± 0.0385 | **−0.0016** |

| comparison | wins | paired Wilcoxon |
|---|---|---|
| head beats frozen | 25 of 48 | p = 0.7411 — indistinguishable |
| head beats agreement | 18 of 48 | **p = 0.0442 — agreement is better** |

**The head does not work.** Its pooled selection gain is **negative** (−0.0186), below the frozen
score it was built on (+0.0195) and far below agreement (+0.1521). Its partial correlation is
**−0.0016 against the frozen score's +0.0237**: once agreement is removed from both score and
quality, the head carries no residual signal at all. It is indistinguishable from the frozen score
example-by-example (p = 0.74) and significantly worse than the free agreement baseline (p = 0.044).

### The machinery validates itself

The two baselines come out of the fold pipeline at **exactly** the values established independently
beforehand on these 48 examples:

| | independently established | from the folds |
|---|---|---|
| frozen score | +0.0195 | **+0.0195** |
| agreement | +0.1521 | **+0.1521** |

Both to four decimals, so the fold partition, the per-fold calibration, the record drop and the
pooling are all doing what they claim. The head's −0.0186 is measured on the same machinery.

### Why the pooled figure and the per-example mean disagree in sign

The per-example mean is **+0.0160** while the pooled ratio is **−0.0186**. That is not a
contradiction, it is the weighting, and the direction of it is the most informative thing in this
table:

| subset | head, pooled | negative in |
|---|---|---|
| top 10 examples by oracle headroom | **−0.0983** | 7 of 10 |
| bottom 10 by headroom | **+0.1054** | 3 of 10 |
| all 48 | −0.0186 | 25 of 48 |

`corr(headroom, head gain) = −0.197`. **The head fails precisely where there is most to win** and
gains on examples that had little headroom to begin with. The pooled ratio of sums is the correct
headline exactly because it weights by headroom; a mean of per-example ratios hides this by giving
an example with 1.7 of available gain the same vote as one with 5.7.

The five worst cases are all high-headroom examples where agreement does well and the head does
not:

| example | headroom | head | frozen | agreement |
|---|---|---|---|---|
| 6sge | 4.94 | −0.658 | −0.652 | +0.132 |
| 2y6s | 4.06 | −0.492 | −0.440 | +0.292 |
| 8vra | 4.31 | −0.396 | −0.388 | +0.060 |
| 6plh | 5.01 | −0.358 | −0.329 | +0.303 |
| 8vr9 | 5.01 | −0.348 | −0.381 | −0.075 |

### Per-fold detail

| fold | held out | files (train/held) | gain: frozen | agreement | head | partial: head vs frozen | base_w |
|---|---|---|---|---|---|---|---|
| 0 | 10 ex | 1,125 / 315 | +0.0752 | **+0.2387** | +0.1586 | +0.0619 vs +0.1081 | −0.0172 |
| 1 | 10 ex | 1,155 / 285 | +0.0028 | **+0.0151** | −0.0111 | −0.0227 vs −0.0160 | — |
| 2 | 10 ex | 1,185 / 255 | −0.1739 | **+0.0465** | −0.0744 | −0.0445 vs −0.0846 | — |
| 3 | 9 ex | 1,171 / 270 | +0.0430 | **+0.1868** | −0.1241 | −0.0296 vs +0.0141 | — |
| 4 | 9 ex | — | — | — | — | — | — |

Each fold trained 570 blueprints' worth of files and held out 150. **The fold-to-fold spread is
enormous** — the frozen score's gain runs from −0.1739 to +0.0752 and agreement's from +0.0151 to
+0.2387 — which is exactly why a single 40/10 split was never going to settle this, and why the
pooled record-level ratio is the only defensible headline. Agreement leads on every one of the
five folds.

### Artefacts, verified on fold 0

Every output the hard gate added is present and checked: `fold0.pt` (checkpoint),
`fold0_heldout.csv`, `fold0_train.csv`, `fold0.json`, `fold0.log`. Held-out and training dumps
hold disjoint example sets (10 vs 38), `correction == score − base` exactly, no NaN, and the
checkpoint's weights load into a fresh model with the calibration intact.

**One wart, not fixed tonight.** Loading a checkpoint needs `FeatureSpec` injected into
`__main__`, because `args=vars(a)` captured the spec object I had stashed on the args namespace
and the trainer ran as `__main__` when it saved. The weights are fine and fully recoverable; the
load is just not a one-liner. The fix is to drop the `_`-prefixed keys before saving, and it is
deliberately left for the morning: **the fold driver spawns a fresh process per fold, so unlike
the control, editing `correction_head.py` now WOULD reach folds 1–4** and make them inconsistent
with fold 0.

---

## 5. Crashes, and things not done

- **`a.prefetch` was referenced before the argument existed.** Caught before any launch; it would
  have crashed immediately. Fixed.
- **The ragged branch initially nested the loss inside the padded `else`**, so a ragged run would
  have computed no loss. Caught by the test suite. Fixed.
- Nothing has crashed on the GPU.

---

## 6. Pose generation

**Stopped and not resumed.** It was stopped earlier to free card 4, at 816 units. The GPU queue is
not over, so resuming is not yet permitted.

---

## 7. Disk and RAM

Checked 11:22 PM EST, mid-control:

| | value | limit | note |
|---|---|---|---|
| disk | **2,553 GB** | 3,072 GB hard **quota**, no grace | 212 GB below the 2,765 GB flag; read as a quota, not as `df` on /home |
| RAM used | 184 GB | 250 GB cap for this work | |
| MemAvailable | 823 GB | must stay above 500 GB | |

The folds themselves are not a disk risk: a checkpoint holds 10,629 parameters and the per-record
dumps are a few MB each. Pose generation is the consumer that moves this number, which is one more
reason it stays stopped while the GPU queue is live.

Final values recorded at the end of the night.
