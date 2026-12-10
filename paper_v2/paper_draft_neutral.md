# The base score follows the blueprint, not the candidate

**Sibling diversity produces better candidates than blueprint diversity converts, and the base score captures almost
none of it.**

## Summary

Running a generator many times produces two different kinds of diversity: new frozen bodies (blueprints), and new generation draws from one frozen body (candidates of a blueprint). Both produce better candidates. Only
one of them reaches the user, because selection is done with the base score, and that score is a property of the
blueprint rather than of the candidate.

On a single controlled cohort of 1,088 examples at 15 blueprints x 15 candidates each:

- Scaling **blueprints** from 1 to 15 raises the best available candidate's mean quality by **+0.2217**, and base-score-based
  selection realises **+0.1174** of that — just over half.
- Scaling **candidates within one blueprint** from 1 to 15 raises the best available candidate by **+0.1173** — comparable
  headroom — but selection on the base score realises **+0.0070**, which is 6% of it.
- Inside one blueprint, quality explains **2.0%** of the base score's variance while candidate-to-candidate agreement
  explains **14.8%**. The base score tracks typicality, not correctness.
- Transplanting a candidate into another blueprint's frozen body moves its score to the host's level
  (Spearman **+0.998**). The blueprint effect is **+0.52** against a candidate effect of **+0.13**.

The sampling budget already in use therefore contains a large unclaimed gain, and the obstacle is
the selector, not the generator.

## 1. The cohort

One cohort is used for every figure, which the previous version of this work did not do: its eight
figures rested on seven different cohorts (1,087, 892, 244, 713, 673 examples) because each was
built from whatever had been scored that week.

| | rows | examples | examples |
|---|---|---|---|
| free axis | 244,800 | 1,088 (947 train, 141 held out) | 542 |

Exactly 15 blueprints x 15 candidates per example, with no example over or under. A blueprint is kept only if
all 15 of its candidates carry both a quality and a base score; an example only if 15 such blueprints survive; and
an example with more blueprints is cut to its fifteen **lowest blueprint ids**, because any rule that reads
a score would select on the very quantity being measured. The candidates are samples 0–4 from the
original inference run plus 100–109 from two regeneration batches — fifteen candidates per blueprint sharing
that blueprint's frozen body, each with its own generation noise.

Of the 244,800 rows, 244,710 carry both quantities and enter the variance decomposition.

## 2. Both axes of diversity work; only one survives selection

![Figure 1](figures_neutral/figure1_neutral.png)

**Figure 1.** Scaling curves on the two axes, sharing a y axis down each column. **A**, blueprint
scaling at one candidate per blueprint: the frozen body changes down the pool, one generation draw each. **B**, candidate
scaling inside one blueprint: the frozen body is fixed and only the generation noise changes.

The best available rises on both axes, so both kinds of diversity genuinely produce better candidates. The base score
follows on A and does not on B:

| | best available at N=1 | best available at N=15 | best-available gain | base-score-selected gain | converted |
|---|---|---|---|---|---|
| Blueprints | 0.4252 | 0.6469 | **+0.2217** | **+0.1174** | 53% |
| Candidates of one blueprint | 0.4247 | 0.5420 | **+0.1173** | **+0.0070** | **6%** |

The same pattern holds on the thresholded metrics. At quality >= 0.49 the blueprint axis gives the best-available
+0.2426 and the selector +0.1556 (64%); the candidate axis gives the best-available +0.1123 and the selector
+0.0063 (5.6%).

The gap between the two blue curves at N=15 is the subject of this paper. Note that the candidate axis
is free in a sense the blueprint axis is not: fifteen candidates of one blueprint share one frozen body forward pass, so
the +0.1173 of headroom in panel B costs a fraction of the +0.2217 in panel A.

Where that headroom sits is visible in the variance decomposition:

| Level | quality | base score |
|---|---|---|
| Between examples | 71.14% | 79.25% |
| Between blueprints of one example | 21.09% | 19.30% |
| Among candidates of one blueprint | **7.76%** | **1.45%** |

And per example, of the variance left inside one example, the share lying among candidates of one
blueprint is **61.10%** for quality against **4.37%** for base score at the median. The quantity being selected
on is nearly flat exactly where the quality varies most.

## 3. What base score is actually responding to

![Figure 2](figures_neutral/figure2_neutral.png)

**Figure 2.** **A** sweeps candidate-to-candidate agreement inside four quality bands, so the vertical gap
between lines is what quality buys and the slope along a line is what typicality buys. **B** gives
the share of the base score's variance each predictor accounts for, at three progressively narrower levels.

Neither panel is sufficient alone — A could show a strong agreement effect over a negligible slice
of the base score's variance, and B could show a large R2 for an unreadable relationship. Together:

| Level | quality | agreement | both |
|---|---|---|---|
| All candidates | 0.623 | 0.646 | 0.746 |
| Same example | 0.371 | 0.487 | 0.579 |
| **Same blueprint** | **0.020** | **0.148** | 0.153 |

Pooled over everything the two predictors look interchangeable. Narrow to one blueprint — the regime
sibling selection operates in — and quality's explanatory power collapses to 2.0% while agreement
retains 14.8%, seven times as much. Within a blueprint, base score is substantially a measure of how typical
a candidate is of its siblings, and only marginally a measure of whether it is right.

This is a sufficient explanation for Figure 1B. A selector that reads typicality cannot rank
siblings by correctness, because in a set of fifteen draws from one frozen body the modal candidate is not
reliably the best one.

## 4. The base score is a property of the blueprint

![Figure 3](figures_neutral/figure3_neutral.png)

**Figure 3.** Every selected candidate scored under its own blueprint's frozen body and under a better blueprint's
frozen body. One case per example, 64 examples, 284 forward passes. **A**, the four scores. **B**,
score against cross-blueprint agreement with the host. **C**, score against the host blueprint's own mean.

The step between blueprints is **+0.52**; the step between a good candidate and its bad sibling inside either
blueprint is **+0.13**. Medians are 0.24 and 0.20 under the candidate's own blueprint, 0.80 and 0.67 under the
better blueprint — so moving a candidate to a better frozen body raises its score roughly four times as much as
being a good candidate rather than a bad one does.

Panel B rules out the benign reading. Every bad sibling is genuinely mismatched with its host: all
64 fall below 0.11 cross-blueprint agreement, against 0.28 to 0.95 for the good candidates. Yet **39 of the
64** still clear a base score of 0.49 under the host. Not fitting the host costs a candidate almost nothing.

Panel C states it positively: a transplanted candidate lands at its host's level, Spearman **+0.998**
for good candidates and **+0.937** for bad siblings. The host's average base score predicts a transplant's
score almost perfectly, whatever was transplanted.

So the base score is close to a property of the frozen body it is computed under. That is consistent with its
construction — it is a pooled summary of the raw table, and the raw table is a frozen body
output refined by the candidate rather than determined by it.

## 5. What follows

The result is a target, not a method. If sibling ordering could be recovered even partially, the
gain is the +0.1173 of panel B, available at the cost of generation draws rather than frozen body passes.
Three consequences shape how that should be attempted:

1. **The ceiling is not the reduction.** A score computed from the *true* raw table orders
   siblings at rank correlation ~0.86 against quality, where the predicted score manages
   ~0.37 (measured on 20 blueprints, 300 candidates). The pooling to a single number is not what destroys
   the sibling signal, so a better readout of the existing table is a live route.
2. **The selector must be trained inside the blueprint.** A loss that is free to move an example's
   whole score will spend its capacity on the 79% of variance sitting between examples. A
   within-blueprint, mean-centred objective removes that degree of freedom by construction.
3. **Typicality is a confound, not a feature.** Any method that improves the base score's calibration without
   decoupling it from agreement will inherit Figure 2's result.

## 6. Limitations

**A label defect affects a minority of examples and is not yet repaired.** Where an example
contains two interchangeable copies of the same part, the stored true answer fixes those
copies in one arrangement and does not vary it per candidate, so some candidates are measured against the
wrong copy. The per-candidate records resolve this correctly and the copy-assignment step is
supcandidated to apply it, but on the affected units it returns the copies in stored order and raises
no error. An audit puts the exposure at roughly 1,100 of 18,400 (example, blueprint, candidate) checks
across 52 of 368 examples; two were examined directly and both were wrong. Figure 3's case
selection rejects these per record — seven of its 71 candidate cases were dropped, six of them for
exactly this reason — so Figure 3 is clean. Figures 1 and 2 rest on the full cohort and are not
individually screened.

**The candidate-to-candidate agreement measure and base score are not independent by construction.** Both are
computed from the same candidate set, so Figure 2's decomposition describes association, not mechanism.

**The held-out split is 141 examples.** A power analysis on this pool puts the resolvable effect
at about |0.012| on mean selected quality, which is larger than most of the differences a trained
selector has so far produced; conclusions about *methods* therefore need a larger evaluation pool
than conclusions about the *phenomenon* reported here.

**One cohort, one generator.** Everything here is measured on a single predictor's outputs. Whether
The base score's blueprint-dependence is a property of this architecture or of the quantity itself is untested.

## Methods

Figures are reproduced by `the three figure scripts`; the cohort is rebuilt by
`the cohort builder`; the decomposition by `the decomposition script` and the R2
table by `the variance-share script`. The nested sum-of-squares identity underlying Section 2's
decomposition is asserted rather than assumed, so the three shares cannot be an artefact of an
estimator. Scaling curves are drawn without replacement from each example's fifteen, with
confidence intervals over draws.
