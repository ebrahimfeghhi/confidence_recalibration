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
1. **A duplicated part** — the example contains two parts that are identical in composition (identity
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
estimate over the 1,088 scored pairs for the selector margin (851 was a count of PAIRS in an earlier selector cut, never of examples; the set-wide sweep's 906 is examples carrying candidate directories, out of 936 in the two pools); a handoff document still asserting a
disproven story.

**Measured but unreported:** a set-wide count of how many examples have the two pair sources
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

### 2026-12-04 (later) — the data stage is closed; the pair rule is now code

**ONE RULE FOR WHICH TWO PARTS A CANDIDATE IS SCORED ON.** For every candidate, the pair comes from
that candidate's **own record**, and both the features and the quality label are read on that same
pair. One function resolves it (the one the score side already used), it is now called by the label
side too, and a candidate whose record cannot be resolved is a hard stop rather than a dropped row.

This replaces "look the example up in a one-row-per-example table". That table cannot express a
pair that differs between an example's blueprints, or between candidates of one blueprint, and both
occur: measured over the whole set, **96 of 906 examples** disagree with it and **65** have a pair
that changes between candidates of a single blueprint (1,551 blueprints in total). Where two parts
are identical in composition there is no fact for a table to be right about -- swap their names and the
example is unchanged -- so the requirement is **consistency, not identification**.

**Applied to the two flagged examples, it barely moves the numbers, which is the reassuring
outcome.** Rescoring all 150 (candidate, pair) rows of their four blueprints: max |difference|
**0.0120**, median **0.0000**, 3 rows changed by more than 0.01, mean quality **0.7622 -> 0.7618**.
The old labels mostly already sat on the contacting pair; nothing had guaranteed it. The pair now
used is explicit, and it does vary exactly as predicted -- one example's two blueprints use opposite
assignments for the same pair name, and one blueprint uses two different pairs across its own
candidates.

**Data stage, verified rather than recalled:** 300 quality labels over 20 blueprints and 10
examples, all 15 candidates each; caches present 20/20 on both halves, every one reporting depth 15;
records resolve **300/300**; all four derived inputs present; two alignment markers, `ok=True`, 0
mismatches, both certifying the 15-candidate cache, together covering 20 of 20 and left unmerged.
Record recovery for the two flagged examples was extended to all their blueprints (450 candidates,
0 unresolved) rather than narrowing the pass -- no data dropped.

**Engineering repairs since the last entry.**
- ~~the trainer compares candidate ids to `0..14`~~ **FIXED.** The trainer now takes the evaluator's
  `--sample-ids`, parsed by the same function. The old check rejected **20 of 20** groups; the new
  one rejects **0 of 20**, and still refuses a dropped candidate and a relabelled one.
- ~~a required preflight file does not exist for this set~~ **FIXED.** The preflight gained
  `--cache-suffix`, its trunk path is resolved per root through the one resolver, and the flag is
  forwarded to its shards -- the parent's hand-built argv was dropping it. The marker records which
  cache it certified, so it cannot be mistaken for a 5-candidate one. 0 mismatches.
- the cache's copied fingerprint makes a two-root resolution hard-stop: **DORMANT, NOT FIXED, and
  it stays on the open list.** The comparison only runs when a unit resolves to two trunks, and 0
  of 20 currently do because the workaround symlinks are gone -- so nothing triggers it today. The
  stale value is still on disk, `fingerprint15` is still read by nothing, and anything that
  reintroduces a second candidate for a unit brings the hard stop straight back.
- ~~the auxiliary label cache holds only candidates 0-4 and is missing one example~~ **DISSOLVED.**
  A quality-target option was added to the existing mean-centred squared regression, so that cache
  is no longer read on this path. **No new arithmetic**: the loss function takes its target as a
  plain per-candidate dict and never asks what the number means, so the option selects which dict is
  built and changes nothing else. Checks: it is not a no-op (loss 0.2003 vs 0.0933 on identical
  scores, gradient cosine +0.571, both gradient sets summing to exactly zero as the form requires),
  it reproduces itself exactly on the same target, and short coverage refuses rather than centring
  on a subset.
- **A defect found and fixed in the above, worth recording.** Which candidate's score pairs with
  which candidate's label had become a property of the **loss form**: one form translated pose
  position to candidate id, another did not, because with 5 candidates the two numbers coincide.
  With 15 they do not (ids are 0-4 and 100-109). That translation now lives in **one function above
  all forms**; a form chooses which table to read and never how to key it.

**Still open.** The dry run of the trainer's loading path has not been completed, so "20 of 20
blueprints accepted" is not yet demonstrated; the rescored labels are not yet merged into the
training inputs; and the starting-score check against the stored frozen score has not been run.
Two of those three are CPU-only.

### 2026-12-04 (third entry) — the pair rule applied to the whole set, and a stored-number defect that outranks it

**The owner reports two details of an existing published system of this kind.** It already trains
with **8 candidates per blueprint**, and it **masks the blueprint representation entirely on 20% of
steps**.

Both bear directly on section 8, and the second is the more interesting. Training the scoring stage
on several candidates of one blueprint is therefore established practice, not a novel construction,
so the open question is not whether it can be done but whether the sibling signal survives the
stage's own architecture. The masking detail speaks to exactly the failure this section has been
measuring. The diagnosis so far is that the candidate signal is swamped at the injection: present
at the injection's input (median sibling share 0.783) and nearly gone immediately after it (0.047),
with the injection adding a small quantity on top of a large candidate-independent blueprint. Fully
masking the blueprint on a fifth of steps makes the candidate the **only** available signal on
those steps, which forces the stage to read the injection rather than ignore it. That is a
published, already-validated answer to the scale problem the gain test in this entry is probing by
brute force -- and it is a training-time intervention, so it does not help a frozen-weight pass,
but it is the natural thing to adopt if the scoring stage is trained at all. **It should be
evaluated against, or combined with, the gain approach rather than treated as unrelated.**

**The pair rule, scaled from 4 blueprints to the whole set.** Under the resolver, **20,991 rows**
across **61 examples** change -- 8.57% of the 244,800-row table behind the two main figures, from
15,750 candidates resolved, 13,725 of them ambiguous and 6,913 flipped.

**An error of mine, recorded because it nearly became a result.** Two opposite naming conventions
coexist in this project. In the ceiling calculation the *model* pair is pinned by a static table,
so a swap moves the identity of what is measured and the example must be renamed. In the main table
the *truth* pair **is** the row's identity and it is the *model* pair that must move. I carried the
first convention into the second. It produced a confident finding -- "4,143 rows, 71%, land on a
non-contacting truth pair" -- which is **withdrawn in full as an artefact of my own mapping**. The
invariant is now asserted in code: a row's truth pair is fixed, only the model pair moves, and a
resolved name equal to the original pair is a hard stop. Evidence the corrected direction is right:
the original pair is present in **1,112 of 1,112** existing scorer runs, with sensible quality.
Rescored under the correct invariant, **19,890 of 20,991** rows now carry a quality value, against
1,712 before.

**Quality and the base score behave differently under this repair, and conflating them was the
error above.** Quality depends on both the truth pair and the model pair, so it must be rescored.
The base score depends **only on the model pair** -- it is read off the model's own pair
representation and knows nothing about the truth -- so where the corrected model pair already
carries a stored number anywhere in that candidate, reusing it is valid. Split: **17,832 rows
reusable, 3,159 needing a fresh pass** over 2,804 candidates. Keying that lookup required a
different rule per candidate batch: candidates 0-4 were evaluated through the external scorer's own
per-candidate mapping, while candidates 100-109 have no such record at all and can only have come
through the static table. One rule for both would have mis-keyed 14,001 of the 20,991.

**THE FINDING THAT MATTERS MOST TODAY, and it is not about the pair rule.** Stored base scores are
**not commensurate with a fresh recomputation, and the split is perfectly clean by candidate
batch**:

| candidate batch | fresh pass vs stored |
|---|---|
| 100-109 | matches to **2e-7 to 5e-7** |
| 0-4 | misses by **1e-3 to 1e-2** |

Measured twice independently: 40 of 40 and 30 of 30 on the later batch matched; 9 of 40 and then
15 of 15 of the early batch failed. For the failures I dumped the **entire** pair-score matrix and
**no entry anywhere in it matched the stored number**, so this is not a pair-keying error -- those
stored values came from a different computation. The likely cause is provenance: candidates 0-4
carry numbers from the original generation run, while 100-109 were scored later by the same
scoring-stage-only path now in use. Consequence: **all** candidates 0-4 in the table are being
recomputed rather than trusted, which is a third of every blueprint's siblings. I first attributed
this to duplicated-part examples; that was **wrong**, caused by a broken detection rule (every
record in the screen is a non-empty object, so a plain truth test marked all 542 as duplicated).
Read correctly, 70 of 542 carry duplicates and the discrepancy is independent of them.

**A part-complement audit over all 542 examples, using the external scorer's own equivalence
groups.** 1,620 parts checked. 24 truth parts are absent from the scorer's own assignment, 20 of
them used by a scored pair. **But those 20 are two different situations, and only one is a defect:**

| case | examples | meaning |
|---|---|---|
| unmatched part **alone** in its equivalence group | **1** | the component is **absent from the generated answer** -- nothing valid to score |
| unmatched part **shares** its group with an assigned part | 19 | the truth has **more copies** than the answer; scoring against either copy is valid |

So exactly **one** example is defective. Its 225 rows were produced by forcing an assignment the
scorer rejects -- it refused all 1,101 of that example's changed rows outright -- and are removed as
never validly scored, with the reason recorded. Its five other pairs are kept but flagged: the
generated answer appears to carry a further copy of another component where the missing one should
be, so those pairs were generated for a slightly different problem instance than the truth
describes. One further example is kept and flagged **unjudged** because the scorer crashes on it
internally; that is a scorer defect, not an answer about its parts, and it must not pass as clean.

**A reference-file question, raised and closed.** 187 of 542 examples were scored against truth
files under a directory tree that **no longer exists**, so they cannot be hashed against the current
ones. They are nonetheless verifiable: every scorer record preserves the truth's own equivalence
groups and part set from the run that produced it. Across **all 29,750 records** of those 187 -- not
a sample -- the recorded decomposition **agrees** with what today's files produce, on both the
groups and the part set. Two files agreeing on both cannot disagree about anything the table uses
them for. Also checked: the scored-pair names and the scorer's truth files use the **same naming
scheme**, 0 discrepancies over 542, which an earlier worry of mine had wrongly doubted (my own
reader was using a different naming convention, not the files).

**Section 8's layer question, now answered at the level of the weights.** The injection maps each
distance bin to a vector. Measured on the shipped weights, no passes required:

| | median cosine |
|---|---|
| **adjacent bins** (n=38) | **+0.9054** |
| non-adjacent pairs (n=703) | -0.0012 |

Neighbouring bins point almost the same direction while unrelated bins are orthogonal, and a
one-bin move covers only **0.457** of a bin vector's own norm against 1.414 for orthogonal. So the
binning does smooth nearby candidates together, as the owner predicted. **But the same weights show
something that may matter more, and I have not verified it**: the one-hot term's bin vectors have
median norm **0.0493**, while the raw-distance term contributes **4.19 per unit distance** -- so a
2-unit sibling difference injects ~8.4 through the raw term against ~0.05 from the entire one-hot
column. If that holds, the bin smoothing is real but largely irrelevant, and the operative fact is
that the raw term is **rank one**: all of its candidate dependence lies in **one direction out of
256**, with the other 255 carrying the candidate-independent blueprint. That would explain the
93.9% loss at this layer better than smoothing does. **This is flagged, not concluded** -- a 170x
imbalance between two terms of one sum is odd enough to want checked against the pair
representation's actual scale before it is relied on.

**A gain test on the injection, in flight.** Scale the injection's output by g before it is added to
the blueprint's pair representation, shipped weights, no gradients, scoring stage only, and ask
whether the existing blocks can then use the candidate signal. Two gates were specified. **The g=0
gate passes exactly**: with the injection zeroed, all 15 siblings of a blueprint receive
**identical** scores, max spread **0.000000**. That establishes something the whole section assumed
-- the candidate reaches the score **only** through this one injection -- and it is now measured
rather than assumed. The **g=1 gate fails**, but only on candidates 0-4 and by exactly the margin of
the provenance defect above, while the later batch passes at 5e-7; so the gain path is sound and the
stored numbers are not. g=1 is therefore computed rather than taken from the table.

**A cost fact worth having before anyone designs the next pass.** This is forward passes only, yet
the cost is **quadratic in position count** -- fitted exponent **2.05** on measured points (250
positions at 1.40 s/blueprint, 1,079 at ~28 s). The scoring stage builds a full
positions-by-positions table per candidate, so both time and memory scale that way; an unchunked
15-candidate call reached 40 GB. Over the 50 examples of this analysis the **five largest are 38% of
all the work**. Two practical consequences: chunk the candidates per call (2 per call holds the
footprint to 2.7 GB and is verified to leave the numbers unchanged), and never estimate a sweep from
its smallest example -- I projected 25 minutes from the cheapest of 50 and the true figure was 113.

**Still open.** The two main figures are held until the recomputation of candidates 0-4 completes --
they must not be regenerated on the stored numbers. The rank-one observation is unverified. The
full-set label caches are building, 8,130 blueprints, which is the input the section 8 experiment
needs at full scale.

### 2026-12-04 (fourth entry) — the published system read directly, and a question for Model X

The owner supplied a published paper describing a system of this kind. It was read rather than
recalled, and **both details the owner reported are confirmed, with a third that changes how they
should be interpreted.** Quotations below are from its scoring-stage section, with domain words
replaced by this file's vocabulary.

**1. It drops the blueprint pair state during training, for exactly the reason section 8 has been
measuring.** Their own words:

> "The pair state `z_ij` is **dropped 20% of the time during training** to encourage the model to
> **rely more on `x_pred`** rather than learned features in `z_ij` **which are agnostic to the
> final predicted coordinates**."

So the failure mode this project has been quantifying -- the blueprint representation is
candidate-agnostic, and the stage leans on it instead of on the candidate's geometry -- is
identified in that paper as a design problem and countered architecturally. That is prior art for
the **mechanism**, and it is motivated in nearly the same language as our diagnosis.

**2. It trained the scoring stage on 8 candidates per example, and reports NO BENEFIT.** Their own
words:

> "In the **experimental models**, **8 mini-rollout samples per target** are used for scoring-stage
> training, increasing the effective batch size to 2048. **We observed no benefit of increased
> [candidates], so the final training recipe uses one [candidate].**"

**This second clause is the most consequential sentence either of us has read this week.** Training
the scoring stage on several candidates of one blueprint is not an untried idea -- it was tried, by
a group with the architecture already designed to attend to the candidate, and it **did not work**,
so they reverted to one candidate per example. The technique is published; the result is a
**negative and unexplained** one.

**3. They select by base score at scale, in our setting.** Their inference-time scaling draws 5
candidates per blueprint across **1024 blueprints**, ranks by base score, and scores the top
prediction per example -- including for the example class this project targets. So their scaling
curves are the incumbent our proposal is measured against, and base-score selection across
siblings is explicitly their selection rule too.

**4. Checked, not assumed: our stage has no equivalent countermeasure.** Our scoring stage applies
**no dropout to the blueprint pair state**, and its internal dropout parameter defaults to **0.0**.
The published system weakens the blueprint on a fifth of training steps; ours never does. So our
measured 93.9% loss of candidate signal at the injection describes a stage with **no** such
countermeasure, and it cannot be assumed to transfer to theirs unchanged. That asymmetry cuts both
ways and is the first thing to resolve: it may mean our diagnosis is of a weaker architecture, or
it may mean their countermeasure is insufficient -- which their own negative result would support.

---

## State of the evidence, consolidated

**The candidate pathway is singular, and measured.** With the injection's output zeroed, all 15
siblings of a blueprint receive **identical** scores -- max spread **0.000000**. The candidate
reaches the base score through exactly one injection and nothing else.

**The signal is present before that layer and gone after it.** Median sibling share, 50 examples,
9 capture points:

| capture point | median sibling share |
|---|---|
| blueprint pair state, before injection | 0.000 |
| injection input, raw distance | 0.695 |
| injection input, binned | **0.783** |
| immediately after injection | **0.047** |
| later blocks | 0.046 - 0.094 |
| base score itself | 0.028 |
| quality (the target) | 0.438 |

**93.9% of the candidate signal is lost at the injection layer.** The binned input scores *higher*
than the raw one on 41 of 50 examples, so binning is not destroying it; the layer after is. The
base score sits at the post-injection level, quality an order of magnitude above it.

**Why the layer loses it -- two candidate mechanisms, one verified, one flagged.** Verified from the
weights alone: adjacent distance bins map to near-collinear vectors (median cosine **+0.9054**,
against **-0.0012** for non-adjacent), and a one-bin move covers only **0.457** of a bin vector's
norm. Flagged and NOT verified: the one-hot term's vectors have median norm **0.0493** while the
raw-distance term contributes **4.19 per unit distance**, a ~170x imbalance implying the injection
is effectively **rank one** -- all candidate dependence in one direction out of 256. If true, that
explains the loss better than bin smoothing does, and it predicts that a gain alone will not help.

**The gain test, in flight.** Scaling the injection by g in {0, 1, 2, 5}, frozen weights, forward
passes only, 45 examples x 5 blueprints. Reports: rank correlation of base score against quality
across siblings, quality of the selected sibling against the oracle, and the sibling share per gain.
Cost is quadratic in position count (fitted exponent **2.05**).

**The main table is repaired but held.** 20,991 rows changed under the pair rule across 61 examples
(8.57%); 19,890 rescored successfully; 225 rows removed as never validly scored, with reason; one
example flagged unjudged. The two headline figures are **held** pending recomputation of candidates
0-4, whose stored base scores are not commensurate with a fresh pass (1e-3 to 1e-2, against 5e-7 for
candidates 100-109). Full-set caches are building, 8,130 blueprints.

---

## QUESTION FOR MODEL X

**The goal is a submission to a top-tier venue with a deadline about six weeks out (mid-to-late
January 2027). What should be done, and in what order?**

The specific tensions the owner wants judged:

1. **Is the contribution still a contribution?** The technique (multi-candidate scoring-stage
   training) is published and reported as **no benefit**; the countermeasure (weakening the
   blueprint during training) is published with our diagnosis as its stated motivation. What remains
   is the mechanistic account of *why* it fails and a fix. Is "we explain a published negative
   result and then overcome it" enough, and what would it have to show to be enough?

2. **Which single experiment is worth the remaining time?** Candidates: (a) the gain sweep now
   running, frozen weights, cheap, tests whether scale alone suffices; (b) adopting their
   blueprint-dropout and retraining the stage, expensive, but tests the published countermeasure on
   our architecture; (c) training the stage on 15 candidates per blueprint with our
   candidate-ranking objective, which is the original plan and the thing their negative result
   speaks to; (d) verifying the rank-one claim first, since if the injection really is rank one then
   (a) is predicted to fail and (b) and (c) are better motivated.

3. **How much does the architecture asymmetry matter?** Our stage has no blueprint dropout and
   theirs does. Does the diagnosis need to be reproduced on an architecture with the countermeasure
   present for the result to stand, or is "the countermeasure is insufficient, as its own authors'
   negative result shows" a fair reading?

4. **What is the minimum credible claim?** If the remaining six weeks support only one result, which
   of these is the most defensible paper: the measurement (where the candidate signal dies, with the
   zeroing and share evidence), the negative explanation (why multi-candidate training does not
   help), or the intervention (a selector that beats the free 50-blueprint budget at equal compute)?

The owner's standing constraint applies to any answer: at equal or less compute than the free
50-blueprint budget, on held-out examples.
