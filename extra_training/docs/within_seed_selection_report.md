# Why ipTM cannot pick the better pose inside one seed

**Question.** When ipTM fails to select the better of 15 poses drawn from a single trunk, is that
(a) a trunk/pose mismatch specific to ipTM — it is scoring the trunk and the pose is barely
consulted — or (b) poses from one seed being genuinely harder to tell apart, for any scorer?

**Answer: (a), and the earlier version of this report was wrong about how much of it was (b).**
It concluded that about four fifths of the deficit was shared with trunk-free scorers and so was
a property of the pose axis. That split came from comparing a 15-pose within-seed pool against a
15-seed across-seed pool without matching how much headroom each offered. Match the headroom per
interface and ipTM's within-seed capture is zero or negative wherever there is less than 0.15 of
headroom, while DeepRank-Ab's stays positive at every level of headroom. The shared component is
small, what is left is ipTM-specific, and the mechanism is now identified.

DeepRank-Ab is still the instrument that makes this separable: it never sees the Protenix trunk,
so any deficit it shares cannot be a trunk/pose mismatch, and any deficit ipTM has on top of it
cannot be a property of the poses.

---

## 1. The decisive measurement: same pool size, same headroom

Both arms are pools of 15 candidates on the same interface.

    trunk arm      15 seeds at ONE pinned pose index -> the diffusion noise is identical across it
    diffusion arm  15 poses within ONE seed          -> the trunk is identical across it

Capture is a ratio of sums, (selected − pool mean) / (oracle − pool mean), over interfaces. The
pool mean is the baseline because it is what a random pick returns in expectation, so a negative
capture is a selector doing worse than choosing blind. Per-arm numbers are in
`paper_figures/matched_pool_capture.csv`.

Unmatched, on all 705 interfaces (385 structures) carrying both arms for both selectors, the two
arms do not offer the same room: mean oracle gain 0.197 on the trunk arm against 0.125 on the
diffusion arm. Read that way ipTM goes 61.2% -> 4.1% and DeepRank-Ab 43.2% -> 9.9%, so
DeepRank-Ab looks like it shares most of the collapse. That is what the earlier version of this
report rested on — 4.2% against 9.8% on 892 free-grid interfaces, retention ratios 8.8% and
26.7%, an 80/20 split. It is not decisive, because a selector ranks widely-spaced candidates more
easily and the diffusion arm's candidates are not widely spaced.

Now keep only the interfaces where both arms happen to offer the **same** oracle gain, to within
a tolerance, and at least 0.10 of it. It is a filter on two numbers; nothing is weighted or
fitted.

| tolerance | n | ipTM trunk -> diffusion | ratio | DeepRank-Ab trunk -> diffusion | ratio |
|---|---|---|---|---|---|
| 0.02 | 50 | 30.2% -> **4.5%** | 0.15 | 18.2% -> **18.2%** | 1.00 |
| 0.03 | 73 | 32.3% -> **4.0%** | 0.12 | 18.7% -> **12.8%** | 0.69 |
| 0.05 | 104 | 36.3% -> **8.0%** | 0.22 | 13.7% -> **9.6%** | 0.70 |

DeepRank-Ab's ratio runs 0.69-1.00 across the sweep; ipTM's runs 0.12-0.22. Read those as bands,
not point estimates — n is 50 to 104 and the individual ratios are not stable (see Caveats). The
separation between the bands is the result. On the same pools, with the same headroom, a
trunk-free scorer keeps most of its selection power and ipTM keeps a fifth.

Dropping the 0.10 floor and banding the 248 matched interfaces by headroom is the more robust
form of the same test: no floor decides it in advance, and it is the form that survives a
held-out check.

| mean oracle gain | n | ipTM trunk -> diffusion | DeepRank-Ab trunk -> diffusion |
|---|---|---|---|
| 0.00-0.05 | 87 | 26.6% -> **+0.4%** | 8.0% -> **+7.8%** |
| 0.05-0.10 | 78 | 20.5% -> **−3.3%** | 4.8% -> **+11.6%** |
| 0.10-0.15 | 46 | 32.9% -> **−1.9%** | 34.1% -> **+15.7%** |
| 0.15+ | 37 | 32.9% -> **+9.0%** | 10.8% -> **+11.5%** |

ipTM's diffusion capture is at or below zero in the three bands under 0.15 (+0.4%, −3.3%, −1.9%)
and 9.0% above it. DeepRank-Ab's is positive in all four, between 7.8% and 15.7%, with no trend
in headroom and no band anywhere near zero. A trunk-free scorer converts within-seed headroom
wherever there is headroom to convert. ipTM does not convert it anywhere.

### Why Figure 3B looked different

Figure 3B is the strongest-looking evidence for (b) in the manuscript: adding poses at 15 fixed
seeds raises oracle DockQ 0.675 -> 0.755 while DeepRank-Ab's pick *falls*, 0.534 -> 0.527. That
is a pool-size artifact, not a statement about diffusion diversity.

Count the candidates. Going from 1 seed to 15 adds 14 candidates and +0.216 of oracle DockQ,
0.0154 per candidate. Going from 15x1 to 15x15 adds 210 candidates and +0.080, 0.00038 per
candidate. Each added seed-pose is worth **41x** more oracle gain than each added diffusion-pose;
the second pool is 15x larger for 0.37x the gain. A noisy selector gains from each added
candidate and is also fooled by each, so a pool enlarged on those terms can easily show no
improvement at all — for any selector, on any axis, whatever the candidates are. Figure 3B
measures the price of 210 extra chances to be wrong, not whether poses within a seed are
distinguishable.

### The split is in the argmax, not the ranking

On rank correlation against true DockQ, measured on the matched contrast — the pinned-noise trunk
arm, 244 interfaces from 169 structures as of this morning — the two selectors are much closer
than their picks are.

| selector | across trunks | within a trunk | retained |
|---|---|---|---|
| ipTM | rho +0.286 | rho +0.094 | 0.33 |
| DeepRank-Ab | rho +0.215 | rho +0.099 | 0.46 |

ipTM degrades more, by a factor of 1.4. On the much larger free grid the two are
indistinguishable (0.286 against 0.283) and on the physics cohort ipTM is 1.2x worse; a ridge
model on Rosetta physics retains 0.29 and a boosted model 0.38, the same band. So ipTM's
*ordering* degrades 1.0-1.4x more than a trunk-free scorer's, while its *pick* degrades far more.
Selection reads only the argmax. The pose ipTM likes most inside a seed is systematically not the
better pose, while the rest of its ordering carries about as much residual signal as anyone
else's — which is also why Figure 5's two panels look more alike than the capture fractions do.

---

## 2. Four competing explanations, and what survives of each

**Less headroom inside a seed.** Not ruled out — half true, and section 1 handles it. With the
noise pinned so the arms are compared at equal pool size, the within-seed oracle gain is +0.125
against the trunk axis's +0.204, 61% as much room. Figure 5
(`paper_figures/trunk_vs_diffusion_selectability.png`, 646 interfaces from 355 structures)
therefore plots selected gain against oracle gain rather than against pool size: at the diffusion
arm's endpoint ipTM takes +0.080 from the trunk axis and +0.006 from the pose axis, a gap of
+0.074 mean DockQ, +8.4 points acceptable, +8.6 points medium. DeepRank-Ab's gaps are +0.047,
+5.5 and +5.2. Section 1 shows that what remains of DeepRank-Ab's gap is headroom this
curve-level matching does not remove, and that ipTM's survives matching per interface.

**A harder pool shape.** No, if anything the opposite. Over 528 interfaces the within-trunk
pool's best-minus-second margin is slightly *wider* (0.0445 against 0.0420 across seeds), and 7.4
of its 15 poses sit within 0.05 of the best against 7.0 across — a flatter top, which makes a
mistake cost less rather than more.

**Interface heterogeneity** — the two kinds of headroom living on different interfaces, so that
averaging a well-selected minority with a headroom-free majority manufactures the picture. No,
and this is a **retraction**: I reported earlier this week that seed gain and within-seed pose
gain were anticorrelated across the 946-interface free grid (r = −0.265). On that same cohort and
contrast the correlation is **+0.522 raw, +0.519 with the one-candidate baseline partialled out,
and 906 of 946 interfaces gain more than 0.01 on both axes**, positive inside all four baseline
quartiles; on the pinned arms, +0.516 and +0.418. The earlier number was simply wrong.

The quartile test (`paper_figures/interface_heterogeneity_selector_gap_quartiles.png`) reads the
top quartile of diffusion headroom, where there is by construction plenty to capture. Those
interfaces carry trunk oracle gain 0.289 and diffusion 0.249, and ipTM captures 65.8% against
7.5% where DeepRank-Ab captures 53.5% against 17.4% (on the current 705-interface cohort, 62.6%
against 5.7% and 43.5% against 11.8%). Note what this does *not* do: a quartile matches the two
arms on average, not interface by interface, which is why DeepRank-Ab still drops here and does
not in section 1. It rules out a well-selected subset hiding inside the average; section 1 is
what rules out headroom.

**The poses differ only in fine placement, below any scorer's resolution.** No. Median
within-trunk antigen displacement is **7.51 A** against 14.01 A across seeds (medians of
per-interface medians, 751 interfaces) — half the movement, not a wiggle. The within-seed DockQ
spread is 0.44 of the across-seed spread (946 interfaces) while rank correlation falls by 3.5x,
so the signal shrinks far faster than the thing being measured.

The sharpest form of this is the physics probe, because it is scorer-independent. **Compared at
the same DockQ difference**, Rosetta/AFilter feature vectors move within a trunk at 90-98% of
their across-trunk distance in every DockQ-gap bin, median per-feature ratio **0.94**. The
differences are plainly visible to a featuriser; they are simply not predictive there. **Zero of
43 features** clear |rho| = 0.15 within a seed, the largest being `nres_int` at 0.063, and models
trained on them degrade like the neural scorers — ridge 3.4x, boosting 2.6x.

Two measurements since have sharpened this. `paper_figures/feature_signal_by_axis.png` runs all
47 Rosetta descriptors on 713 interfaces with the arms separated: five clear |rho| >= 0.15 on the
trunk axis (`sc_value` +0.212, `Ag_fa_rep` −0.182, `dG_separated` −0.180, `Ab_fa_rep` −0.177,
`total_score` −0.155) and **zero** clear it on the noise axis, mean |rho| falling 0.059 -> 0.019.
`paper_figures/physics_selectors_panel.png` runs those five as Figure-5-style selectors on 673
interfaces from 369 structures: each reproduces the gap on its own, at +0.042 to +0.058,
bracketing DeepRank-Ab's +0.047 and below ipTM's +0.074. Five untrained physical quantities with
nothing fitted behave like DeepRank-Ab, not like ipTM.

---

## 3. Mechanism: the pose pathway spends itself telling seeds apart

Poses are ranked by agreement with their own seed's trunk (mean antibody-antigen distogram loss).
At a fixed DockQ percentile, ten points more trunk agreement buys 3.7 points of ipTM percentile,
and adding agreement to DockQ raises explained variance from 6.6% to 19.9%. Within one seed the
trunk is constant, so trunk agreement is the only axis along which the 15 poses can differ in
ipTM's eye — and the pose that agrees most with the trunk is not the pose closest to truth. Going
from one to ten poses per seed raises oracle DockQ from 0.651 to 0.725 while the winning pose's
trunk-agreement percentile *falls* from 54.8 to 51.7.

`iptm_blind` is the limiting case: it reads only the trunk and is exactly constant across all 15
poses of a seed (0.000000 in all eight DockQ bins). ipTM is not that — pose ablation costs it
0.540 -> 0.489 on the seed axis, so pose information does reach it — but inside one seed its
sensitivity to a DockQ difference is 0.13-0.22 of its across-seed sensitivity, where
DeepRank-Ab's is 0.59-0.86.

**The worked case.** `paper_figures/two_seeds_iptm.png` puts both seeds of 3efd_BC on one axis.
Pose-blind ipTM — the trunk alone — separates seeds 500002 and 500000 by **0.017** (0.405 against
0.388). Full ipTM separates them by **0.201** (0.507 against 0.306), twelve times as much, so the
pose pathway is strong. Yet the within-seed ipTM ranges are **0.014** for 500002 and **0.032**
for 500000, on a seed whose 15 poses span 0.823 in true DockQ. Nearly all of a strong pathway's
output goes into telling the two seeds apart and almost none into telling poses apart.

`paper_figures/cross_trunk_panel.png` tests that by scoring one seed's poses against the other
seed's trunk. That is a legitimate forward pass, not a hack: the pose reaches ConfidenceHead only
through `cdist` on the coordinates, while `s_trunk` and `z_trunk` arrive separately and are per
seed, so the two can be crossed with nothing else changing. The diagonal is the control and
reproduces the stored ipTM to 0.00005.

On its own trunk, seed 500000's poses give Spearman +0.65 and ipTM picks DockQ 0.490 with a 0.856
sitting in the pool. The identical coordinates on seed 500002's trunk span **0.144** instead of
0.032, give Spearman **+0.85**, and ipTM picks the **oracle** pose, 0.856. The reverse pairing
gives −0.81. The poses are not indistinguishable and the head is not incapable of ranking them.
Whether it can read a pose depends on which trunk it is read against.

### The obvious fix fails

If a foreign trunk can make a pose readable, score every pose against every trunk and aggregate.
It does not work. On `extra_training/training/fold/cross_trunk_9ejz.csv` — 15 trunks x 30 poses
on each of two interfaces, 900 rows — take 9ejz_AB and the poses of seed 500006, the seed that
holds the oracle pose at DockQ 0.846. Against its own trunk ipTM ranks them at **+0.868**. Average
its score over all 15 trunks and the ranking inverts to **−0.225**; average over the 14 foreign
trunks and it is **−0.471**.

The reason is in the interface, not the method. Fourteen of that interface's 15 seeds top out
below DockQ 0.5, thirteen below 0.49. Agreeing with the trunk ensemble is therefore positive
evidence that a pose is *bad*, because the ensemble is almost entirely made of bad seeds. Any fix
built on agreement with other trunks inherits the failure it is meant to fix.

One nuance from the same interface: within seed 500006 ipTM ranks its own poses at +0.868, so it
is not blind there. The catastrophe on 9ejz_AB — the global ipTM pick lands at DockQ 0.008 when
0.846 was available in the grid — is a **cross-seed** miscalibration, not a within-seed one.

---

## 4. The one read-out that does not degrade

Per-residue deviation of a pose from its own trunk's 15-pose consensus (`ag_dev_q75`, the 75th
percentile of per-residue antigen deviation) correlates with DockQ at **−0.190 within a trunk
against −0.194 across** — ratio **0.98**, on 751 interfaces from 406 structures. It is the only
read-out measured that keeps its full power inside a seed, and there it beats every trained
scorer (in-cohort references: ipTM +0.071 within / +0.247 across; DeepRank-Ab +0.052 / +0.184).

It is ensemble-relative: computing it needs the other 14 poses of the same trunk, so it is not a
standalone single-pose score, but it is legitimate at selection time, when a pool exists. Richer
spatial detail does not help beyond it — a 49-number per-residue vector ties its own
strictly-nested 4-number summary (+0.1367 against +0.1373) — so the quantity to use is the
summary, not a learned per-residue map.

---

## 5. Caveats

Generation of the pinned-noise set is still running (800 of 856 structures, about two hours left
as of 7:54 PM EST) and units are processed in size order, so the pinned cohort is still weighted
towards the smaller end. Every pinned-cohort number above will shift as the last large structures
land: section 1's two tables, Figure 5's gaps, the rank correlations, the quartile test, the
pinned seed-scaling curve. Refreshes so far have left every sign and every ordering unchanged
while the pinned cohort grew from 157 interfaces to 646-705.

The matched cohorts in section 1 are small and are a *selected* subset: 50 to 104 interfaces of
705, chosen because their two arms happen to offer equal headroom. That selection does more than
equalise headroom — it picks interfaces whose trunk arm is unusually tight, which is why both
selectors' trunk-arm capture there (14-36%) is far below their capture on the full cohort (61%
and 43%). Absolute levels in those tables do not generalise; what carries weight is diffusion
against trunk within a row, and DeepRank-Ab against ipTM within a column.

The matched filter also conditions on *noisy* oracle estimates, and the same pools then supply
the capture. Per-interface standard error on the mean oracle gain is about 0.014 on the trunk arm
(5 pools) and 0.021 on the diffusion arm (15), both comparable to the tolerance, so the filter
preferentially keeps interfaces whose trunk gain drew low and whose diffusion gain drew high.
Matching on half of each interface's pools and measuring capture on the held-out half is the
check for this. **The strata table survives it**: ipTM's held-out diffusion capture is −4.1%,
−2.6%, −3.1% in the three bands under 0.15 and +23.6% above it, DeepRank-Ab's is +9.6%, +9.1%,
+5.8%, +12.2% — same signs, same split. **The tolerance sweep does not survive it cleanly**: at
tol 0.03 the held-out ratios are 0.40 for both selectors, and the held-out halves are themselves
unmatched in the opposite direction (oracle gain 0.161 trunk against 0.175 diffusion). So the
0.69-1.00 and 0.12-0.22 bands should be read as indicative, and the banded table as the result.
A clean version needs the matching and the measurement taken from independent pools that are
still matched, which the current pinned set is too small to supply; this is the first thing to
redo when generation finishes.

Capture fractions are ratios of sums, not means of per-interface ratios; per-interface ratios
have near-zero denominators and are unbounded.

The cross-trunk mechanism rests on two interfaces, 3efd_BC and 9ejz_AB, chosen because they are
extreme. They show that the pathway exists and that the obvious fix fails on a real case. They do
not establish a rate. The 892- and 946-interface free-grid numbers will not move, and no
conclusion here now rests on them.

## Scripts

| claim | script |
|---|---|
| matched pool size and matched headroom (section 1) | `paper_figures/matched_pool_capture.py` |
| held-out check on that filter (Caveats) | `paper_figures/matched_pool_capture.py --holdout` |
| unmatched capture, free grid (superseded) | `paper_figures/within_seed_anti_selection.py` |
| Figure 3B candidate counts | `paper_figures/figure2.py` |
| rank correlations, matched contrast | `paper_figures/rank_correlation_by_axis.py` |
| matched-oracle-gain comparison (Figure 5) | `paper_figures/trunk_vs_diffusion_selectability.py` |
| pool shape | `paper_figures/pool_shape_within_vs_across_trunk.py` |
| heterogeneity retraction | `paper_figures/heterogeneity_free_grid_check.py` |
| heterogeneity quartile test | `paper_figures/interface_heterogeneity_selector_gap.py` |
| score sensitivity at matched DockQ (Figure 6) | `paper_figures/score_sensitivity_within_vs_across_seed.py` |
| physics features, within vs across | `paper_figures/afilter_within_trunk_resolution.py` |
| physics features by axis (Figure 7) | `paper_figures/feature_signal_by_axis.py` |
| physics descriptors as selectors (Figure 8) | `paper_figures/physics_selectors_panel.py` |
| oracle pose physics at matched headroom | `paper_figures/matched_headroom_winners.py` |
| spatial read-outs | `paper_figures/spatial_resolution_within_vs_across_seed.py` |
| pinned seed scaling | `paper_figures/figure2_pinned_noise.py` |
| two seeds on one axis | `paper_figures/two_seeds_iptm.py` |
| cross-trunk 2x2 | `paper_figures/cross_trunk_panel.py` |
| cross-trunk forward passes | `extra_training/run_logging/cross_trunk_iptm.py` |
