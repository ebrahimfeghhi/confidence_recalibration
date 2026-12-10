# 2. Results

## 2.1 Setup

Protenix generates a structure in two stages. A trunk computes a conditioning representation from
the input and a random seed, and a diffusion module then samples poses conditioned on that trunk.
Diversity can therefore be added in two ways: by running new seeds, each requiring a trunk pass at
`N_cycle=10`, or by drawing more poses from one seed, which requires only diffusion sampling.

To compare the two, we built a controlled cohort of 1,088 antibody–antigen interfaces from 542
structures, each with exactly 15 seeds and 15 poses per seed (244,800 poses). For every pose we
computed DockQ against the experimental structure and the model's ipTM for the same interface.
Where more than 15 seeds were available we kept the 15 lowest seed ids, so that cohort membership
does not depend on any score. All analyses below use this cohort.

## 2.2 Pose diversity produces better poses, but ipTM does not select them

We first asked how much each source of diversity improves the best available pose, and how much of
that improvement survives selection by ipTM. For pool sizes N from 1 to 15 we compared the oracle,
defined as the highest-DockQ pose in the pool, with the pose that has the highest ipTM. Pools were
built either from N seeds at one pose each (Figure 1A) or from N poses of a single seed
(Figure 1B).

![Figure 1](figure1.png)

**Figure 1.** Scaling curves on the two axes of diversity, sharing a y axis down each column.
**A**, seed scaling at one pose per seed. **B**, pose scaling within one seed.

Both axes improve the oracle. Scaling from 1 to 15 seeds raised the oracle's mean DockQ from 0.425
to 0.647 (+0.222). Scaling from 1 to 15 poses within one seed raised it from 0.425 to 0.542
(+0.117), about half the gain of the seed axis. Because the 15 poses share a single trunk pass,
this gain comes at a fraction of the compute of the seed axis.

Selection by ipTM captured the gain on only one axis. On the seed axis, the ipTM-selected pose
improved by +0.117, or 53% of the oracle gain. On the pose axis it improved by +0.007, or 6%. The
same pattern held for the fraction of interfaces with a medium-quality pose or better
(DockQ >= 0.49): ipTM converted 64% of the oracle gain on the seed axis (+0.156 of +0.243) and
5.6% on the pose axis (+0.006 of +0.112).

A nested variance decomposition locates the gap. Across the 244,710 poses with both scores, 7.76%
of the variance in DockQ lay among poses of the same seed, compared with 1.45% of the variance in
ipTM. Considering only the variance within an interface, the share lying among poses of one seed
was 61.1% for DockQ and 4.4% for ipTM at the median interface. ipTM is thus nearly constant across
the poses of a seed, where most of the remaining variation in quality is found.

## 2.3 Within a seed, ipTM tracks agreement among poses, not correctness

We next asked what ipTM responds to within a seed. For each pose we computed its agreement with
its siblings, defined as its mean pairwise DockQ against the other 14 poses of the same seed. This
measure uses no reference structure.

![Figure 2](figure2.png)

**Figure 2.** **A**, ipTM against sibling agreement within four DockQ bands. **B**, the share of
ipTM's variance explained by DockQ and by agreement at three levels.

ipTM increased with agreement at every level of quality (Figure 2A). Within each of four DockQ
bands, from incorrect (< 0.23) to high (>= 0.80), poses that agreed more with their siblings
received higher ipTM. In the incorrect band — poses that are wrong by any measure — mean ipTM rose
from 0.232 at the lowest agreement bin to 0.713 at the highest, a range of 0.481 spanned entirely
by poses whose DockQ is below the acceptable threshold.

We then compared how much of ipTM's variance is explained by DockQ and by agreement at three
levels (Figure 2B). Each predictor was fit with the same natural cubic spline, and the
within-interface and within-seed values were computed after removing group means.

| Level | DockQ | Agreement | Both |
|---|---|---|---|
| All poses | 0.623 | 0.646 | 0.746 |
| Same interface | 0.371 | 0.487 | 0.579 |
| Same seed | 0.020 | 0.148 | 0.153 |

Across all poses the two predictors explained similar amounts. Within a seed, DockQ explained 2.0%
of ipTM's variance and agreement explained 14.8%, about seven times as much. Adding DockQ to
agreement raised the explained variance by only 0.5 percentage points. Among sibling poses, ipTM
therefore reflects how typical a pose is of its seed far more than whether it is correct. Because
agreement and ipTM are both computed from the same set of poses, this analysis establishes
association only; the next experiment tests the dependence on the trunk directly.

## 2.4 Transplanting a pose into another seed's trunk moves its ipTM to that seed's level

If ipTM is determined mainly by the trunk, then scoring a fixed pose under a different seed's trunk
should change its ipTM. Cases were selected inside a single interface and chain pair, using only
DockQ and agreement and never ipTM. A **source** seed was required to have low internal agreement
(mean sibling agreement < 0.23) while containing both a good pose (DockQ > 0.49) and a bad one
(DockQ <= 0.23); its highest-DockQ pose is the good pose and its lowest-DockQ pose the bad sibling.
A **host** seed of the same interface was required to have high internal agreement (> 0.49) and
high mean quality (> 0.49). Both thresholds are the CAPRI ladder. The bad sibling is the control
for the host simply being a stronger seed, since a lift the host gives every pose alike cancels in
the good-minus-bad difference.

Each of the two poses was scored under its own trunk and under the host's, giving four scores per
case. Of 71 selected cases, 7 were dropped because the stored DockQ had been measured on a
different chain pair than the model inputs describe, leaving **64 cases and 256 forward passes**
plotted out of 284 run.

![Figure 3](figure3.png)

**Figure 3.** **A**, the four scores. **B**, ipTM against cross-seed agreement with the host.
**C**, ipTM against the host seed's own mean ipTM.

The trunk determined the score far more than the pose did. Under their own trunk, the median ipTM
was 0.239 for good poses and 0.198 for bad siblings. Under the host trunk it was 0.800 and 0.670.
Changing the trunk thus raised the median ipTM by 0.561 and 0.472 respectively, whereas the
difference between a good pose and its bad sibling was 0.041 under their own trunk and 0.130 under
the host. The figure annotates the seed effect as the gap between the two pairs of medians
(+0.517) and the pose effect as the good-minus-bad difference under the host (+0.130).

This increase did not require the pose to be compatible with the host (Figure 3B). All 64 bad
siblings had low agreement with the host seed's poses (below 0.11, against 0.28 to 0.95 for the
good poses), yet 39 of them (61%) received an ipTM above 0.49 under the host trunk.

The transplanted score was predicted almost exactly by the host (Figure 3C). The rank correlation
between a transplanted pose's ipTM and the host seed's mean ipTM was 0.998 for good poses and 0.937
for bad siblings. Taken together, these results show that ipTM is determined largely by the trunk
under which a pose is scored, which explains why it cannot rank the poses of a single seed.

## 2.5 Limitations of these analyses

Agreement and ipTM are computed from the same set of poses, so Section 2.3 establishes association
rather than mechanism; Section 2.4 is the test of the causal claim.

A label defect affects a minority of the cohort and is not yet repaired. Where an interface
contains two chemically identical copies of the same chain, the stored ground truth fixes those
copies in one arrangement and does not vary it per pose, so some poses are compared against the
wrong copy. The per-pose records resolve this correctly and the symmetry-permutation step is
intended to apply it, but on the affected units it returns the copies in deposit order and raises
no error. An audit puts the exposure at roughly 1,100 of 18,400 (interface, seed, pose) checks
across 52 of 368 structures. Section 2.4 screens for this per case, which is what the 7 dropped
cases are; Figures 1 and 2 rest on the full cohort and are not individually screened.

The held-out split is 141 interfaces. A power analysis on this pool puts the resolvable difference
at about 0.012 in mean selected DockQ, so conclusions about the phenomenon reported here are better
supported than conclusions about any particular method for exploiting it.

<!--
OPEN PLACEHOLDER, deliberately not filled:
  The pose-to-seed compute ratio in 2.2. The structural claim is safe -- 15 poses of a seed share
  one trunk pass at N_cycle=10, so the pose axis adds only diffusion sampling -- but no measured
  trunk-second against diffusion-second split exists in the repository, so a percentage would be
  invented. It needs one timing run to state.
-->
