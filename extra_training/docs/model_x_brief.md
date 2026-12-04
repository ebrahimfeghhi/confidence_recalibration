# Standing brief for Model X

A self-contained statement of the problem, what is established, and what is open. Written in
neutral vocabulary throughout: no domain terms appear anywhere in this file.

**Maintenance rule.** This file is cumulative. When Model X loses context, hand it this file whole.
New results are appended to the dated log at the bottom; the body above is edited only when a
finding in it is superseded, and a superseded line is struck rather than deleted so the history
stays readable.

---

## 1. Vocabulary

| Term | Means |
|---|---|
| **example** | one problem instance, the unit a result generalises across |
| **part** | one component of an example; an example has several |
| **pair** | the two parts an example is scored on; exactly one pair per example is the one being measured |
| **position** | one element of a part's ordered sequence |
| **blueprint** | one generation run for an example, identified by (example, blueprint id) |
| **candidate** | one generated answer. A blueprint produces 15; the 15 are **siblings** |
| **quality** | the true measure of a candidate, in [0, 1]. The target |
| **base score** | the model's own built-in confidence number for a candidate. The incumbent selector |
| **second score** | a separately trained ranker's number for a candidate |
| **raw table** | the model's per-position-pair output distribution the base score is read from |
| **oracle** | picking the highest-quality candidate in the pool. The ceiling |

A **budget** of N means N blueprints per example. The free budget is 50; every proposal has to beat
it at equal or lower compute.

## 2. The goal

At equal or less compute than the free 50-blueprint budget, raise quality on **held-out examples**.
Role division: Model X is critical, the owner supplies ideas.

## 3. Where the variance sits — the finding that motivates everything current

Exact nested sums-of-squares split over the full label table (244,710 candidates). The identity
holds for any group sizes and is asserted in code, so the shares cannot be an estimator artefact.

| Level | Quality | Base score |
|---|---|---|
| Between examples | 71.14% | 79.25% |
| Between blueprints of one example | 21.09% | 19.30% |
| **Among siblings of one blueprint** | **7.76%** | **1.45%** |

Of the variance remaining *inside* one example, at the median example:

| | Quality | Base score |
|---|---|---|
| Share among siblings of one blueprint | **61.10%** | **4.37%** |

**Read:** at the median example, most of the quality variation that is left after you fix the
example sits among siblings — and the base score barely varies there at all. The incumbent selector
is close to blind exactly where the remaining signal is. That gap is the opening.

## 4. What the current selector can and cannot do

Share of the oracle gain captured, full pool (all blueprints x all 15 candidates), leave-one-out
over a 5-feature linear fit:

| Feature set | Share of oracle gain |
|---|---|
| All 5 | 61.3% |
| Drop base score | 61.4% (free — the base score contributes nothing on top of the rest) |
| Drop blueprint-mean agreement | 61.0% |
| Drop blueprint-mean base score | 59.5% |
| **Drop second score** | **58.9%** |
| Drop agreement | 58.0% |
| Base score alone | 60.1% |

Two things to notice. Dropping the base score is **free**, so it is fully redundant given the
others. And dropping the second score lands **below** the base score alone, i.e. the remaining
features are then worse than the incumbent on its own. On the stricter "fraction of candidates
above the acceptability threshold" metric, dropping the second score is the largest single loss:
58.2% -> 51.3%.

## 5. The separately trained ranker — a real generalisation result, but not a sibling one

A standalone 5.2M-parameter set-input ranker, trained on 10 candidates drawn from a 50-candidate
pool, held out **by example** (146 held out / 341 training, zero overlap verified).

| Epoch | Held-out soft rank correlation |
|---|---|
| 1 | +0.5911 |
| 25 | +0.7329 |
| 220 | +0.7717 |
| **513 (peak)** | **+0.8141** |
| 3051 | +0.7555 |

But top-1 selection was **flat at ~0.41 throughout** (best 0.4266 at epoch 7) against base score
0.4252 and oracle 0.4933. **So the pool-wide ordering improved a lot while the thing that decides
the answer did not move.** Caveat on the generalisation: 104 of the 146 held-out examples share a
similarity cluster with a training example, so the split is clean by example but not by cluster.

## 6. A label defect that is live and partially unfixed

Quality was measured on **whichever pair of parts scored best**, not on the pair the features were
built on. Rescored against the correct pair: **1,220 of 4,950 rows (24.6%) were on a wrong pair,
median inflation +0.5445**, and the old value was the higher one in 1,219 of those 1,220.

Three distinct causes:
1. **A duplicated part** — the example contains two parts that are chemically identical (identity
   1.000), so "which pair" is genuinely ambiguous to any single-row-per-example table. 4 examples.
2. **A short fragment matching inside a long part** — a 6-position part matching a stretch of a
   113-position part at 0.90 identity. 1 example.
3. **No defect** — 2 examples have genuinely distinct parts and are clean (0 of 1,800 rows affected).

**Status: diagnosed, not repaired.** Only the affected examples' rows were rescored and nothing was
written back; the selector code still carries two exclusion lists working around it.

## 7. The crop rule, and the leak in it

A crop restricts an example to a subset of positions before scoring. Current rule:
- an anchor position is eligible only if within 15 distance units of a position on the *other*
  member of a **scored** pair;
- each anchor takes the 256 nearest positions of the whole example;
- crops are **enumerated**, not sampled (median 108 per example);
- a crop is kept if its quality regret is within 0.05 of uncropped, escalating the position budget
  256 -> 384 -> 512 -> 768 -> 1250 until at least 40 crops pass;
- the crop in use rotates per pass.

**The leak:** both the eligibility test and the 256-nearest selection read the **true answer's**
coordinates. Inherited from upstream, where it is harmless because the crop is only a training-time
augmentation; it becomes a leak the moment a crop is used at scoring time. The regret filter also
consults quality, which the owner has judged acceptable.

**Why cropping matters at all:** the base score's forgiveness radius is computed from the position
count *after* the mask, so cropping changes the score through two channels at once — a smaller
radius pushes it down, a changed averaging set pushes it up — and the net is not predictable from
the formula. Measured radius shifts on four examples ranged from -1.8% to -17.7%, so a crop does
**not** apply a constant offset and can reorder examples. See `base_score_definition.md` for the
five-step derivation.

## 8. The experiment now in flight: can the scoring stage learn to rank siblings?

Deliberately an overfit test first — if it cannot fit 20 blueprints it will never generalise.

- 20 blueprints: ~10 small examples, 2 blueprints each, chosen for the widest sibling quality
  spread. All 15 candidates.
- Uncropped inputs. Generation stage frozen, blueprints read from cache. The whole scoring stage
  trains.
- Loss: **within-blueprint only** — (score - quality), centred within each blueprint, squared.
- Forgiveness radius from the **full** position count.
- Gate before launch: the starting score must equal the stored frozen score, and one pass must be
  timed.
- Then per pass: sibling rank correlation (with its starting value beside it), selection gain among
  siblings, training loss.
- **Control: quality shuffled within each blueprint.** If real labels fit clearly better than
  shuffled, the scorer is reading the candidates; if both fit alike, it is only memorising.

### The cleanliness gate every blueprint must pass
1. the one-row-per-example pair table and the per-candidate records name the **same pair**,
2. that pair is the **same for all 15 candidates**,
3. quality was measured on **that same pair**.

Any blueprint failing one of these is **refused**, not patched.

### Why that gate exists — measured, not hypothetical
Native contact counts in the true answer, for the pair each source names, across 20 blueprints:
- **18 of 20**: the two sources agree, 102-479 contacts. Clean.
- **2 of 20**: the single-row table names a pair with **19** and **9** contacts while the
  per-candidate records name one with **406** and **359**.

And the per-candidate answer is itself unstable on those two: it differs between the two blueprints
of one example, and in one case **between candidates of a single blueprint** — in a record that
predates this work, so it is independent evidence. Consequence if ignored: the loss would be
anchored to a near-zero-contact pair while the quality value describes the real one. Those two
examples are being **replaced**, not repaired; geometry-based pair selection is deferred.

## 9. Open items

**Blocking the training run** (all found by audit, none yet fixed):
- the trainer compares candidate ids to `0..14`, but the ids are `0-4` plus `100-109`, so all 20
  blueprints are rejected. This is the first thing a launch hits.
- one example's directory lookup does not search the second root, so it cannot resolve.
- the auxiliary label cache holds only candidates 0-4 and is missing one example entirely.
- a required preflight file does not exist for this set.
- the cache's copied fingerprint names the 5-candidate version, so a two-root resolution hard-stops.

**Unfixed elsewhere:** the label defect of section 6; two scripts still pass a deleted flag; a
hardcoded empty crop mode would hard-stop a shipped-head pass given a crop; a confidence-interval
estimate over the 851 examples for the selector margin; a handoff document still asserting a
disproven story.

**Measured but unreported:** a fold-wide count of how many examples have the two pair sources
disagreeing, or a pair that changes between candidates. Requested, CPU-only, report-only.

## 10. Standing constraints

One device only (card 4). Nothing is launched, relaunched, resumed or stopped without the owner's
word. No data is ever deleted without explicit per-path approval. No normalisation, clamp or
epsilon is added to the objective that the owner did not specify. Components with exactly zero
gradient are never trained. Storage is a hard quota with no grace. Analyses are proposed and waited
on, not run unasked.

---

## Dated log

### 2026-12-04
- Fixed a path bug: a multi-root cache lookup was gluing the subdirectory onto the whole
  comma-separated root list, so a set present under both roots reported every unit missing. Now
  resolved per root through the single shared resolver; the project's own two-root selftest passes
  with 0 failures, and the workaround symlinks are gone.
- Recovered the missing per-candidate pair records for candidates 100-109 across 20 blueprints: 200
  written, resolution now 300 of 300. On the 8 examples with all-distinct parts the recovered
  records agree with the single-row table **240 of 240**, which is the check that makes the
  recovery trustworthy; all disagreement is confined to the 2 examples of section 8.
- Replacements picked for those 2 examples by the same criteria (smallest third by position count,
  then widest sibling spread), pending the cleanliness gate.
