# Why ipTM cannot pick the better pose inside one seed

**Question.** When ipTM fails to select the better of 15 poses drawn from a single trunk, is that
(a) a trunk/pose mismatch specific to ipTM — it is scoring the trunk and the pose is barely
consulted — or (b) poses from one seed being genuinely harder to tell apart, for any scorer?

**Answer: both, in separable and measured amounts.** About four fifths of the deficit is shared
with scorers that have no trunk at all, so it is a property of the pose axis. The remaining fifth
is ipTM-specific, and it does not live in ipTM's ranking — which degrades by about as much as
DeepRank-Ab's — but in its **top pick**. ipTM's expected loss against a random draw rises 4.5x
when the pool comes from one seed instead of fifteen; DeepRank-Ab's rises 1.5x.

DeepRank-Ab is the instrument that makes this separable. It never sees the Protenix trunk, so any
within-seed deficit it shares cannot be a trunk/pose mismatch, and any deficit ipTM has on top of
it cannot be a property of the poses.

---

## 1. The decisive measurement

On 892 interfaces from 489 structures, each contributing a 15x15 grid of seeds x poses, both
selectors pick from a pool of 15 built two ways: **across seeds** (one pose per seed, 15 seeds)
and **within a seed** (15 poses, one trunk). The baseline is the pool mean, which is what a random
pick returns in expectation, so "given back" below is how much of the available headroom the
selector throws away relative to picking blind.

| selector | pool | headroom captured | given back | loses to random on |
|---|---|---|---|---|
| ipTM | across seeds | 48.0% | 15.6% | 36.5% of interfaces |
| **ipTM** | **within a seed** | **4.2%** | **70.7%** | **47.4% of interfaces** |
| DeepRank-Ab | across seeds | 36.7% | 26.9% | 37.1% of interfaces |
| **DeepRank-Ab** | **within a seed** | **9.8%** | **39.2%** | **41.1% of interfaces** |

Two things in this table do not point the same way, and the disagreement is the finding.

**Both selectors collapse within a seed.** Neither captures much: 4.2% and 9.8% against 48.0% and
36.7%. A trunk-free scorer loses three quarters of its selection power on this axis. Whatever
makes within-seed pools hard is therefore mostly not about having a trunk.

**But ipTM collapses further, and in a specific place.** DeepRank-Ab retains 26.7% of its
across-axis capture when moved inside a seed (9.8/36.7); ipTM retains 8.8% (4.2/48.0). ipTM's
give-back rises 4.5x (15.6% -> 70.7%) where DeepRank-Ab's rises 1.5x (26.9% -> 39.2%). Inside a
seed ipTM is *worse than random* on 47.4% of interfaces — not merely uninformative but mildly
anti-informative.

This is where the four fifths comes from. A trunk-free scorer loses 1 - 0.267 = 73.3% of its
selection power on the within-seed axis, and that loss cannot be a trunk/pose mismatch. ipTM loses
1 - 0.088 = 91.2%. The shared part is therefore 0.733 / 0.912 = **80% of ipTM's within-seed
deficit**, leaving 20% that DeepRank-Ab does not share and that no property of the poses can
explain.

### The split is in the argmax, not the ranking

Now compare the same two selectors on **rank correlation** against true DockQ instead of on their
pick. On the matched cohort and matched contrast — the pinned-noise trunk arm, 244 interfaces / 169
structures:

| selector | across trunks | within a trunk | retained |
|---|---|---|---|
| ipTM | rho +0.286 | rho +0.094 | 0.33 |
| DeepRank-Ab | rho +0.215 | rho +0.099 | 0.46 |

ipTM does degrade somewhat more here, by a factor of 1.4. On the much larger free grid the two are
indistinguishable (ipTM retains 0.286, DeepRank-Ab 0.284 — a factor of 1.0), and on the 350
interfaces of the physics cohort ipTM is 1.2x worse. Across cohorts, then, ipTM's *ordering*
degrades between 1.0x and 1.4x more than a trunk-free scorer's. Its *pick* degrades 3.0x more
(retention 8.8% vs 26.7%; give-back rise 4.5x vs 1.5x).

That difference between 1.0-1.6x and 3.0x is the ipTM-specific component, and it tells us where it
lives. Selection reads only the argmax. The pose ipTM likes *most* inside a seed is systematically
not the better pose, while the rest of its ordering carries about as much residual signal as anyone
else's. This reconciles the only two numbers in this investigation that appeared to contradict each
other, and it is why Figure 5's two panels look more alike than the capture fractions do: Figure 5
plots selected gain, but a selector can lose its top pick without losing its ordering.

For reference on the same axis, a ridge model on Rosetta/AFilter physics retains 0.29 and a boosted
model 0.38 — the same band as the two neural scorers.

---

## 2. Four explanations that are ruled out

**Less headroom inside a seed.** No. With diffusion noise pinned so the two arms can be compared
at equal pool size, the within-seed oracle gain is +0.124 against the trunk axis's +0.182 — 68% as
much room. Figure 5 compares the arms *at matched oracle gain* precisely so this cannot be the
story: at equal headroom ipTM takes +0.081 from the trunk axis and +0.010 from the pose axis, a gap
of +0.071 mean DockQ, +7.2 points acceptable, +8.3 points medium. DeepRank-Ab's gap at matched
headroom is +0.044, +4.3 points and +4.8 points — smaller on all three, but in the same direction.

**A harder pool shape.** No, if anything the opposite. Over 528 interfaces the within-trunk pool's
best-minus-second margin is slightly *wider* (0.0445 vs 0.0420 across seeds), so the top pose is no
harder to separate from the runner-up, and 7.4 of its 15 poses sit within 0.05 of the best against
7.0 across — a flatter top, which makes a mistake cost less rather than more.

**Interface heterogeneity** — the two kinds of headroom living on different interfaces, so that
averaging a well-selected minority with a headroom-free majority manufactures the picture. No, and
this is a **retraction**: I reported earlier this week that seed gain and within-seed pose gain
were anticorrelated across the 946-interface free grid (r = -0.265, 21 interfaces gaining on both).
Measured on that same cohort and that same contrast the correlation is **+0.522 raw, +0.519 with
the one-candidate baseline partialled out, and 906 of 946 interfaces gain more than 0.01 on both
axes**, positive inside all four baseline quartiles. Restricting that free-grid measurement to the
interfaces pinned generation has reached gives +0.496, and running it on the pinned arms themselves
gives +0.516 raw and +0.418 partialled, again positive in all four quartiles. The cohort is
therefore not the explanation; the earlier number was simply wrong.

The quartile test is the decisive one. Split interfaces by their own diffusion headroom and look at
the top quartile, where there is by construction plenty to capture: those 61 interfaces carry trunk
oracle gain 0.289 and diffusion oracle gain 0.249 — the same interfaces, near-identical headroom on
the two arms — and the selectors still split the way the aggregate does.

| top-quartile capture | trunk arm | diffusion arm |
|---|---|---|
| ipTM | 65.8% | 7.5% |
| DeepRank-Ab | 53.5% | 17.4% |

There is no well-selected subset hiding inside the average. The failure is per interface.

**The poses differ only in fine placement, below any scorer's resolution.** No. Median within-trunk
antigen displacement is **7.51 A** against 14.01 A across seeds (medians of per-interface medians,
751 interfaces) — half the movement, not a wiggle. The within-seed DockQ spread is 0.44 of the
across-seed spread (mean pool sd 0.0722 vs 0.1642, 946 interfaces) while rank correlation falls by
3.5x, so the signal shrinks far faster than the thing being measured.

The sharpest form of this is the physics probe, because it is scorer-independent. **Compared at the
same DockQ difference**, Rosetta/AFilter feature vectors move within a trunk at 90-98% of their
across-trunk distance in every DockQ-gap bin, and the median per-feature ratio is **0.94** (IQR
0.90-0.96). The differences are plainly visible to a featuriser. They are simply not predictive
there: **zero of 43 features** clear |rho| = 0.15 within a seed, the largest being `nres_int` at
0.063, and `Ab_fa_rep` correlates -0.012 within vs -0.161 across. Models trained on those features
degrade like the neural scorers do -- ridge +0.066 within vs +0.226 across (3.4x), boosting +0.099
vs +0.259 (2.6x) -- so this is not a featurisation failure that a better scorer would fix.

---

## 3. What the shared component is, and what ipTM adds to it

The shared component is real and large. A scorer-independent probe built from Rosetta physics, with
no access to the trunk and no learned Protenix prior, loses the same 2.6-3.4x. Poses from one trunk
differ by 7.5 A at the antigen and by 0.44 of the across-seed DockQ spread, yet every read-out
tried — ipTM, DeepRank-Ab, ridge on physics, boosting on physics — keeps only a quarter to a half
of its ranking power on that axis. This is the honest form of answer (b): within-seed
discrimination is intrinsically hard, and no scorer in hand solves it.

ipTM's extra fifth sits exactly where the trunk-agreement mechanism predicts. Poses are ranked by
agreement with their own seed's trunk (mean antibody-antigen distogram loss); at a fixed DockQ
percentile, ten points more trunk agreement buys 3.7 points of ipTM percentile, and adding
agreement to DockQ raises explained variance from 6.6% to 19.9%. Within one seed the trunk is
constant, so trunk agreement is the *only* axis along which the 15 poses can differ in ipTM's eye —
and the pose that agrees most with the trunk is not the pose closest to truth. Going from one to ten
poses per seed raises oracle DockQ from 0.651 to 0.725 while the winning pose's trunk-agreement
percentile *falls* from 54.8 to 51.7. ipTM's argmax chases agreement; the oracle's argmax moves away
from it. That is why the damage is in the top pick rather than spread through the ranking.

`iptm_blind` makes the limiting case concrete: it reads only the trunk and is therefore *exactly*
constant across all 15 poses of a seed (0.000000 in all eight DockQ bins). ipTM is not that — pose
ablation costs it 0.540 -> 0.489 on the seed axis, so pose information does reach it — but inside
one seed its sensitivity to a DockQ difference is 0.13-0.22 of its across-seed sensitivity, where
DeepRank-Ab's is 0.59-0.86.

---

## 4. The one read-out that does not degrade

Per-residue deviation of a pose from its own trunk's 15-pose consensus (`ag_dev_q75`, the 75th
percentile of per-residue antigen deviation) correlates with DockQ at **-0.190 within a trunk vs
-0.194 across** — ratio **0.98**, on 751 interfaces from 406 structures. It is the only read-out
measured that keeps its full power inside a seed, and there it beats every trained scorer
(in-cohort references: ipTM +0.071 within / +0.247 across; DeepRank-Ab +0.052 / +0.184).

It is ensemble-relative: computing it needs the other 14 poses of the same trunk, so it is not a
standalone single-pose score. It is perfectly legitimate at selection time, which is when a pool
exists. Richer spatial detail does not help beyond this — a 49-number per-residue vector ties its
own strictly-nested 4-number summary (+0.1367 vs +0.1373) — so the quantity to use is the summary,
not a learned per-residue map.

---

## 5. Caveats

Generation of the pinned-noise set is still running (4,881 of 7,309 train units as of 7:02 AM), and
units are processed in size order, so the pinned cohort is currently the smaller end of the set.
Every pinned-cohort number above — Figure 5, the rank correlations, the pinned seed-scaling curve —
will shift as larger structures land. The four refreshes run so far have left every sign and every
ordering unchanged while the cohort grew from 157 to 244 interfaces: over that growth ipTM's
matched-oracle gap moved 0.0707 -> 0.0711 and its rank-correlation retention 0.30 -> 0.33. The 892- and
946-interface numbers — the decisive table in section 1, the heterogeneity retraction, the spread
and displacement measurements — come from the completed free grid and will not move.

Capture fractions are ratios of sums, not means of per-interface ratios; per-interface ratios have
near-zero denominators and are unbounded.

## Scripts

| claim | script |
|---|---|
| section 1 table | `paper_figures/within_seed_anti_selection.py` |
| rank correlations, matched contrast | `paper_figures/rank_correlation_by_axis.py` |
| matched-oracle-gain comparison (Figure 5) | `paper_figures/trunk_vs_diffusion_selectability.py` |
| pool shape | `paper_figures/pool_shape_within_vs_across_trunk.py` |
| heterogeneity retraction | `paper_figures/heterogeneity_free_grid_check.py` |
| heterogeneity quartile test | `paper_figures/interface_heterogeneity_selector_gap.py` |
| score sensitivity at matched DockQ (Figure 6) | `paper_figures/score_sensitivity_within_vs_across_seed.py` |
| physics features | `paper_figures/afilter_within_trunk_resolution.py` |
| spatial read-outs | `paper_figures/spatial_resolution_within_vs_across_seed.py` |
| pinned seed scaling | `paper_figures/figure2_pinned_noise.py` |
