# ipTM follows the seed, not the pose

**Sibling diversity produces better poses than seed diversity converts, and ipTM captures almost
none of it.**

## Summary

Running a structure predictor many times produces two different kinds of diversity: new trunks
(seeds), and new diffusion draws from one trunk (poses of a seed). Both produce better poses. Only
one of them reaches the user, because selection is done with ipTM, and ipTM is a property of the
seed rather than of the pose.

On a single controlled cohort of 1,088 antibody–antigen interfaces at 15 seeds x 15 poses each:

- Scaling **seeds** from 1 to 15 raises the oracle's mean DockQ by **+0.2217**, and ipTM-based
  selection realises **+0.1174** of that — just over half.
- Scaling **poses within one seed** from 1 to 15 raises the oracle by **+0.1173** — comparable
  headroom — but ipTM-based selection realises **+0.0070**, which is 6% of it.
- Inside one seed, DockQ explains **2.0%** of ipTM's variance while pose-to-pose agreement
  explains **14.8%**. ipTM is tracking typicality, not correctness.
- Transplanting a pose into another seed's trunk moves its ipTM to the host's level
  (Spearman **+0.998**). The seed effect is **+0.52** against a pose effect of **+0.13**.

The sampling budget already in use therefore contains a large unclaimed gain, and the obstacle is
the selector, not the generator.

## 1. The cohort

One cohort is used for every figure, which the previous version of this work did not do: its eight
figures rested on seven different cohorts (1,087, 892, 244, 713, 673 interfaces) because each was
built from whatever had been scored that week.

| | rows | interfaces | structures |
|---|---|---|---|
| free axis | 244,800 | 1,088 (947 train, 141 held out) | 542 |

Exactly 15 seeds x 15 poses per interface, with no interface over or under. A seed is kept only if
all 15 of its poses carry both a DockQ and an ipTM; an interface only if 15 such seeds survive; and
an interface with more seeds is cut to its fifteen **lowest seed ids**, because any rule that reads
a score would select on the very quantity being measured. The poses are samples 0–4 from the
original inference run plus 100–109 from two rediffusion batches — fifteen poses per seed sharing
that seed's trunk, each with its own diffusion noise.

Of the 244,800 rows, 244,710 carry both quantities and enter the variance decomposition.

## 2. Both axes of diversity work; only one survives selection

![Figure 1](figure1.png)

**Figure 1.** Scaling curves on the two axes, sharing a y axis down each column. **A**, seed
scaling at one pose per seed: the trunk changes down the pool, one diffusion draw each. **B**, pose
scaling inside one seed: the trunk is fixed and only the diffusion noise changes.

The oracle rises on both axes, so both kinds of diversity genuinely produce better poses. ipTM
follows on A and does not on B:

| | oracle at N=1 | oracle at N=15 | oracle gain | ipTM-selected gain | converted |
|---|---|---|---|---|---|
| Seeds | 0.4252 | 0.6469 | **+0.2217** | **+0.1174** | 53% |
| Poses of one seed | 0.4247 | 0.5420 | **+0.1173** | **+0.0070** | **6%** |

The same pattern holds on the thresholded metrics. At DockQ >= 0.49 the seed axis gives the oracle
+0.2426 and the selector +0.1556 (64%); the pose axis gives the oracle +0.1123 and the selector
+0.0063 (5.6%).

The gap between the two blue curves at N=15 is the subject of this paper. Note that the pose axis
is free in a sense the seed axis is not: fifteen poses of one seed share one trunk forward pass, so
the +0.1173 of headroom in panel B costs a fraction of the +0.2217 in panel A.

Where that headroom sits is visible in the variance decomposition:

| Level | DockQ | ipTM |
|---|---|---|
| Between interfaces | 71.14% | 79.25% |
| Between seeds of one interface | 21.09% | 19.30% |
| Among poses of one seed | **7.76%** | **1.45%** |

And per interface, of the variance left inside one interface, the share lying among poses of one
seed is **61.10%** for DockQ against **4.37%** for ipTM at the median. The quantity being selected
on is nearly flat exactly where the quality varies most.

## 3. What ipTM is actually responding to

![Figure 2](figure2.png)

**Figure 2.** **A** sweeps pose-to-pose agreement inside four DockQ bands, so the vertical gap
between lines is what DockQ buys and the slope along a line is what typicality buys. **B** gives
the share of ipTM's variance each predictor accounts for, at three progressively narrower levels.

Neither panel is sufficient alone — A could show a strong agreement effect over a negligible slice
of ipTM's variance, and B could show a large R2 for an unreadable relationship. Together:

| Level | DockQ | agreement | both |
|---|---|---|---|
| All poses | 0.623 | 0.646 | 0.746 |
| Same interface | 0.371 | 0.487 | 0.579 |
| **Same seed** | **0.020** | **0.148** | 0.153 |

Pooled over everything the two predictors look interchangeable. Narrow to one seed — the regime
sibling selection operates in — and DockQ's explanatory power collapses to 2.0% while agreement
retains 14.8%, seven times as much. Within a seed, ipTM is substantially a measure of how typical
a pose is of its siblings, and only marginally a measure of whether it is right.

This is a sufficient explanation for Figure 1B. A selector that reads typicality cannot rank
siblings by correctness, because in a set of fifteen draws from one trunk the modal pose is not
reliably the best one.

## 4. ipTM is a property of the seed

![Figure 3](figure3.png)

**Figure 3.** Every selected pose scored under its own seed's trunk and under a better seed's
trunk. One case per interface, 64 interfaces, 284 forward passes. **A**, the four scores. **B**,
score against cross-seed agreement with the host. **C**, score against the host seed's own mean.

The step between seeds is **+0.52**; the step between a good pose and its bad sibling inside either
seed is **+0.13**. Medians are 0.24 and 0.20 under the pose's own seed, 0.80 and 0.67 under the
better seed — so moving a pose to a better trunk raises its score roughly four times as much as
being a good pose rather than a bad one does.

Panel B rules out the benign reading. Every bad sibling is genuinely mismatched with its host: all
64 fall below 0.11 cross-seed agreement, against 0.28 to 0.95 for the good poses. Yet **39 of the
64** still clear ipTM 0.49 under the host. Not fitting the host costs a pose almost nothing.

Panel C states it positively: a transplanted pose lands at its host's level, Spearman **+0.998**
for good poses and **+0.937** for bad siblings. The host's average ipTM predicts a transplant's
ipTM almost perfectly, whatever was transplanted.

So ipTM is close to a property of the trunk it is computed under. That is consistent with its
construction — it is a pooled summary of the predicted error table, and the error table is a trunk
output refined by the pose rather than determined by it.

## 5. What follows

The result is a target, not a method. If sibling ordering could be recovered even partially, the
gain is the +0.1173 of panel B, available at the cost of diffusion draws rather than trunk passes.
Three consequences shape how that should be attempted:

1. **The ceiling is not the reduction.** A score computed from the *true* error table orders
   siblings at rank correlation ~0.86 against quality, where the current predicted score manages
   ~0.37 (measured on 20 seeds, 300 poses). The pooling to a single number is not what destroys
   the sibling signal, so a better readout of the existing table is a live route.
2. **The selector must be trained inside the seed.** A loss that is free to move an interface's
   whole score will spend its capacity on the 79% of variance sitting between interfaces. A
   within-seed, mean-centred objective removes that degree of freedom by construction.
3. **Typicality is a confound, not a feature.** Any method that improves ipTM's calibration without
   decoupling it from agreement will inherit Figure 2's result.

## 6. Limitations

**A label defect affects a minority of interfaces and is not yet repaired.** Where an interface
contains two chemically identical copies of the same chain, the stored ground truth fixes those
copies in one arrangement and does not vary it per pose, so some poses are measured against the
wrong copy. The per-pose records resolve this correctly and the symmetry-permutation step is
supposed to apply it, but on the affected units it returns the copies in deposit order and raises
no error. An audit puts the exposure at roughly 1,100 of 18,400 (interface, seed, pose) checks
across 52 of 368 structures; two were examined directly and both were wrong. Figure 3's case
selection rejects these per record — seven of its 71 candidate cases were dropped, six of them for
exactly this reason — so Figure 3 is clean. Figures 1 and 2 rest on the full cohort and are not
individually screened.

**The pose-to-pose agreement measure and ipTM are not independent by construction.** Both are
computed from the same pose set, so Figure 2's decomposition describes association, not mechanism.

**The held-out split is 141 interfaces.** A power analysis on this pool puts the resolvable effect
at about |0.012| on mean selected DockQ, which is larger than most of the differences a trained
selector has so far produced; conclusions about *methods* therefore need a larger evaluation pool
than conclusions about the *phenomenon* reported here.

**One cohort, one generator.** Everything here is measured on a single predictor's outputs. Whether
ipTM's seed-dependence is a property of this architecture or of the quantity itself is untested.

## Methods

Figures are reproduced by `figure1.py`, `figure2.py` and `figure3.py`; the cohort is rebuilt by
`build_controlled_grid.py`; the decomposition by `quality_variance_decomposition.py` and the R2
table by `iptm_variance_explained.py`. The nested sum-of-squares identity underlying Section 2's
decomposition is asserted rather than assumed, so the three shares cannot be an artefact of an
estimator. Scaling curves are drawn without replacement from each interface's fifteen, with
confidence intervals over draws.
