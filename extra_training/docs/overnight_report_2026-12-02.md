# Overnight report — 2026-12-02

**Status: IN PROGRESS.** This file is written as the night goes and is accurate as of its last
edit. The final message of the session points here.

---

## 1. What finished and what didn't

| step | state |
|---|---|
| Hard gate (tests, checkpoints, dumps) | **DONE**, exercised end to end on real data |
| Diagnostics (base weight, correction spread, effective pairs) | **DONE**, all read-only, tested |
| Control (label-shuffled, 20 epochs) | **RUNNING**, 4 of 20 at time of writing |
| Ragged timing | not started — waits for the control to free the card |
| Folds, main arm | not started |
| No-distance arm | not started |
| Single-stream trainer (lowest priority, on a branch, not launched) | not started |
| Pose generation | **STOPPED**, not resumed — the GPU queue is not over |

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

### (b) Training `L_within` against the group-constant floor — **the head is AT the floor**

A group-constant predictor has zero within-group variation, so its residual minus the group mean
residual is exactly `-(quality - group mean quality)`. Its `L_within` is therefore the pooled
within-group **variance of quality**, which is computable exactly and is **unchanged by shuffling
quality inside a group** — so the same floor applies to the control and to a real-label run.

| side | records | groups | floor |
|---|---|---|---|
| training | 17,217 | 1,155 | **0.019956** |
| held out | 4,204 | 285 | **0.023135** |

Observed in the control: training `L_within` **0.02008** at epoch 4 (0.6% *above* the floor), and
held-out `L_within` **0.023685** at epoch 2 (2.4% above its floor).

**Reading: no memorisation.** The head is not beating the floor at all — it is sitting on it. With
quality permuted inside each group there is nothing within a group to fit, and the head has
correctly collapsed to a group-constant prediction rather than memorising records. If it had
memorised, training `L_within` would have fallen well below 0.019956 while the held-out value
stayed at its own floor.

### (c) Leak check — **passes**

Held-out within-group rank correlation, head **0.0059** at epoch 2, against a frozen baseline near
**0.14**. The head's correlation with the true held-out labels is far *below* the frozen baseline,
not above it, so there is no path by which shuffled training labels produce held-out ranking.

Numbers at the final epoch replace these when the run ends.

### (a) Spread of the correction — partial

Without a dump, the within-group spread ratio and corr(correction, base) cannot be computed. The
old report does print the correction's magnitude, which is a weaker proxy. Final-epoch values go
here when the run ends.

**Why the handoff's original pass criterion was wrong**, confirmed: with quality permuted inside
each group, the base's within-group variation is uncorrelated with the target, so the best
prediction *is* flat within a group, and the head can cancel the base's within-group variation
using roughly one weight on the base column. Held-out correlation near zero is the expected
outcome and says nothing about capacity. (b) is what carries the information, and (b) says the
head did not memorise.

---

## 3. Timing table

Not started. The control's padded epochs so far, for the comparison: **374.1, 361.2, 340.9,
399.4 s**.

---

## 4. Per-fold results

Not started.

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

Recorded at the end of the night.
