# paper_v2

Everything the rewritten paper is built from, on **one cohort**. The previous manuscript's eight
figures sat on seven different cohorts — 1,087, 892, 244, 713, 673 — because each was built from
whatever was scored that week. Nothing here reads anything outside this folder except the pose
files themselves.

## The cohort

| file | rows | interfaces | structures |
|---|---|---|---|
| `controlled_grid_15x15_free15.csv.gz` | 244,800 | 1,088 (947 train, 141 val83) | 542 |
| `controlled_grid_15x15_pinned.csv.gz` | 63,000 | 280 (train only, still filling) | 160 |

Exactly 15 seeds × 15 poses per interface, no interface over or under. A seed is kept only if all
15 of its poses carry both a DockQ and an ipTM; an interface only if 15 such seeds survive; and an
interface with more seeds is cut to its fifteen **lowest seed ids**, because any rule reading a
score would select on the quantity being measured.

The free axis is samples 0–4 (the original inference run) and 100–109 (two rediffusion batches) —
fifteen poses per seed sharing that seed's trunk, each with its own diffusion noise. The pinned
axis is 200–214, where pose *i* carries identical noise across a structure's seeds.

Each row carries DockQ, ipTM, DeepRank-Ab, 47 AFilter/Rosetta descriptors, and where the pose
actually is on disk (`pose_path` plus `pose_row`, since samples 0–4 are cifs under a per-run
hashed directory while 100+ are rows inside a `free_<seed>.npz` coords array).

**Coverage**: DeepRank 97.8% train / 99.9% val83, AFilter 99.5% / 100%. The gaps are poses where
the antibody forms no interface with that antigen copy — 3,803 rows whose **maximum** DockQ is
0.475, none at 0.49 or better — so they can safely be ranked last.

`build_controlled_grid.py` rebuilds either grid. Its hard part is that AFilter and DeepRank key on
the antigen's **model** chain while interface names carry **reference** chains, and DockQ remaps to
whichever antigen copy fits each pose; the antigen is therefore resolved per pose in four tiers,
recorded in `antigen_source`.

## Figures

`figure1_controlled.py` draws both diversity axes against both selectors, one selector per figure:

```
python -I figure1_controlled.py --axis {seeds,poses} --selector {iptm,deeprank}
```

| mean DockQ, 1 → 15 | interfaces | oracle | selector | converted |
|---|---|---|---|---|
| seeds × ipTM | 1,088 | +0.2217 | +0.1174 | 53% |
| seeds × DeepRank | 927 | +0.2154 | +0.0703 | 33% |
| poses × ipTM | 1,088 | +0.1173 | +0.0070 | **6%** |
| poses × DeepRank | 927 | +0.1153 | +0.0107 | **9%** |

Each of 1,000 draws makes **every random choice once per structure**, so a complex's two interfaces
come from the same prediction; drawing them independently let one interface use seed 3 while the
other used seed 11 and reported a band about 30% too narrow. Draws are nested — the pool at N
contains the pool at N−1 — and the band is the middle 95% of the draws, not their standard error,
which would be σ/√1000 and would thin as more draws were run.

## Figures in the paper

Three, all ipTM, and each is the MULTI-PANEL file, not its component panels. The single-panel
renders stay in this folder because `figure1_controlled.py` writes them, but the manuscript takes
`figure1.png` and `figure2.png`. The DeepRank-Ab variants are kept here and are not used in the
manuscript for now — DeepRank is a separate model and does not speak to why the confidence head
fails.

| file | script | what it shows |
|---|---|---|
| `figure1.png` | [figure1.py](../workflows/paper/figure1.py) | A seed scaling at one pose per seed, B pose scaling within one seed |
| `figure2.png` | [figure2.py](../workflows/paper/figure2.py) | A ipTM against agreement within quality bands, B the variance share |
| `figure3.png` | [figure3.py](../workflows/paper/figure3.py) | the same pose scored under its own low-agreement blueprint and under a better one, against its bad sibling |

Figures 1 and 2 are two-panel; figure 3 is a single panel. `figure1_controlled_seeds_iptm.png` and
`figure1_controlled_poses_iptm.png` are figure 1's panels rendered separately and are not
themselves manuscript figures.

### Figure 3: re-scoring poses under a different seed

**Caption.** *Figure 3. Re-scoring poses under a different seed.* For 64 targets, the
highest-DockQ pose (DockQ > 0.49) and the lowest-DockQ pose (DockQ ≤ 0.23) of the same
low-agreement seed (mean pose agreement < 0.23) were re-scored under a better seed of the same
target and interface (mean agreement > 0.49, mean DockQ > 0.49). Agreement is a pose's mean
pose-to-pose DockQ with its own 14 siblings, both directions averaged; cross-seed agreement is
that same quantity measured against the other seed's 15 poses. Both poses were also re-scored
under their own seed as a control, reproducing the stored ipTM to a median 2.6 × 10⁻⁵ over 142
rows. **(A)** ipTM of each pose under its own seed and under the better seed. Dots are targets;
bars are medians. Arrows mark the difference between seeds (mean of the two medians) and the
difference between poses under the better seed. **(B)** ipTM under the better seed against
cross-seed agreement with it. **(C)** ipTM of each transplanted pose against the mean ipTM the
better seed assigns to its own 15 poses; the dashed line marks equality and ρ is Spearman's rank
correlation. Seven further cases were excluded because their DockQ had been measured on a
different model chain pair than their features describe.

**Text.** High-agreement poses receive high ipTM, and two mechanisms could account for this. The
score could measure consistency between a pose and its seed, in which case confidence is high only
when the two agree. Alternatively, the score could be read largely from the seed, so that seeds
which generate high-agreement poses confer high confidence on whatever pose they are given. To
distinguish these, we took 64 targets in which a low-agreement seed had produced both a good pose
and a bad sibling, and re-scored both poses under a high-agreement, high-DockQ seed of the same
target (Fig. 3).

Changing the seed raised ipTM for both poses — the good pose from a median 0.24 to 0.80 and the
bad sibling from 0.20 to 0.67, rising in 64 and 62 of the 64 targets respectively — a step of
0.52 taken as the mean of the two medians, whereas the good pose outscored its bad sibling under
the better seed by only 0.13 (Fig. 3A). The rise in the bad siblings' scores is not explained by
any resemblance to the new seed: all 64 were clear mismatches (cross-seed agreement ≤ 0.11,
against ≥ 0.28 for every good pose), yet 39 scored above 0.5, and their scores were unrelated to
cross-seed agreement (ρ = 0.13, p = 0.30; Fig. 3B). What did predict ipTM was the host seed's own
level. Good poses scored almost exactly what the host assigns to its own poses (ρ > 0.99; median
absolute difference 0.002, median signed difference −0.0001), and bad siblings scored below that
level (ρ = 0.94; median absolute difference 0.10), exceeding it in only 2 of 64 targets and then
by at most 0.005 (Fig. 3C).

ipTM is therefore determined mainly by the seed. The pose contributes a smaller, one-directional
adjustment: a bad pose lowers the score below the seed's level, but a good pose does not raise it.
This accounts for both failure modes of the score, since a correct pose from a low-agreement seed
is capped at that seed's low level, while an incorrect pose paired with a confident seed still
scores high. Because the cases were chosen to contrast low- and high-agreement seeds, the effect
sizes describe that contrast and should not be read as typical of arbitrary seed pairs.

That the good poses match the host so tightly is not an artefact of the transplant. The host's own
15 poses sit a median 0.0008 from their own mean ipTM — tighter than the transplanted good pose's
0.0017 — because a high-agreement seed scores nearly everything it is given at one level. And the
coordinates fed under the host were never the host's own: the nearest host pose is 8.2 Å RMSD away
in the closest of the 64 cases, 24.3 Å at the median, and none is identical.

### ipTM against pose agreement, within quality bands

**Quality separates ipTM only when the pose also agrees with its siblings.** At agreement 0.05 all
four bands sit at ipTM 0.23–0.26 — ipTM is about 0.25 regardless of whether the pose is correct.
The bands then fan apart: the High-minus-Incorrect gap runs 0.03, 0.05, 0.15, 0.21 and then holds
near 0.28 from agreement 0.45 through 0.85, narrowing to 0.17 in the thinnest bin. Across the
plotted range at agreement 0.95 the bands reach 0.71 to 0.88. The ordering is the expected one
throughout, High on top; what happens at the left edge is convergence, not inversion.

Stated on cells that rest on real numbers of targets: **an incorrect pose at agreement 0.85 scores
0.574 (90 structures), above a high-quality pose at agreement 0.15, which scores 0.339 (42
structures).** The more extreme version of that comparison — High at agreement 0.05 against
Incorrect at 0.95 — uses the two thinnest cells in the figure, 36 and 29 structures, and the
Incorrect line's last point jumps from 0.574 to 0.713, so it should not carry the claim.

**What "agreement" means here matters for the reading.** The staircase in `iptm_vs_agreement.py`
shows only 28% of the agreement coefficient surviving a per-seed intercept, so most of what this
figure displays is seed-level: a pose's agreement largely reflects how tight its whole seed is,
and these lines are mostly separating tight seeds from scattered ones rather than ranking poses
inside a seed. The pose-level share is the +0.1313 rung, which explains about 12% of the
within-seed ipTM variation against the pose's own DockQ's 2%.

### What explains ipTM, and at which level

Nine R² values, three predictor sets by three levels, both predictors given the same natural cubic
spline so neither has more flexibility:

| | DockQ | Agreement | Both |
|---|---|---|---|
| All poses | 0.623 | 0.646 | 0.746 |
| Same target | 0.371 | 0.487 | 0.579 |
| Same seed | **0.020** | **0.148** | 0.153 |

The three groups are shares of different totals: **78.8%** of ipTM's variance lies between targets,
**19.7%** between seeds of one target, and only **1.4%** within a seed.

**Across all poses the two predictors are tied** — 0.623 against 0.646 is too small a gap to call.
Inside one target agreement pulls ahead, 0.371 against 0.487. Inside one seed DockQ collapses to
0.020 while agreement holds 0.148.

**Within a seed, DockQ adds almost nothing (0.004) once agreement is known — but agreement itself
explains only 15%, so most within-seed ipTM variation is explained by neither.**

That DockQ figure is not an artefact of quality being constant inside a seed. The median
within-seed interquartile range is **0.030 for DockQ**, against 0.065 for agreement and **0.0061
for ipTM** — so a seed's poses differ in true quality by about five times ipTM's own typical
spread, and ipTM does not respond to it. Agreement does vary more than DockQ within a seed (0.065
against 0.030, a factor of 2.2), which is worth stating, but the R² gap is a factor of 7.5, so it
is not simply a difference in available spread.

## Pose-to-pose matrices

`pose_pair_matrices.py` writes one npz per (split, interface, seed): **15 × 15 matrices of DockQ,
fnat, iRMSD and LRMSD** between every pair of that seed's poses, plus the pose ids, the chain pair
each pose was compared at, and the poses' true DockQ.

```
python -I pose_pair_matrices.py --jobs 40 --device cpu
```

This measures how much the 15 poses of one seed disagree **with each other**, which never touches
the reference structure and so is independent of true DockQ by construction — while being on the
same scale as the target, and needing no choice of which atoms to measure.

**Mixed-antigen units are safe.** 1,407 of the 16,320 units have poses resolving to more than one
antigen chain (147 interfaces, 50 structures), because DockQ lays the model over whichever copy
fits each pose. On 1,401 of them the differing chains are exact copies of one molecule — identical
sequence, residue numbering, composition and atom count, verified atom-wise on one unit per
structure — so the per-pose chain pair never changes which complex is being compared. The only
genuine mismatch is `8fja`, where chain C is a 277-residue MHC heavy chain and chain D the
10-residue bound peptide; those are the 6 units `load_poses` rejects, and 16,314 of 16,320 matrices
are written. The atom-count guard was not merely necessary here but sufficient: every unit it
passed is also sequence-clean.

The matrices are **directional and stored that way**: fnat divides by the reference's contact count
and iRMSD's interface comes from the reference, so `M[i,j] ≠ M[j,i]`. Symmetrising here would
discard the one diagnostic that separates "these poses genuinely differ" from "the chain mapping is
wrong".

**It does not need the GPU.** `dockq_torch.py` was written for N ≈ 5,000 poses, where batching onto
a card turns ~100 core-hours into minutes. At N = 15 the matmuls are trivial and the cost is gemmi
parsing: measured 0.272 s materialising the cifs and 0.371 s for load plus the whole matrix, per
unit, on CPU. That is 2.9 h single-threaded and about four minutes at `--jobs 40` for all 16,320
units of the free axis. `--device cuda` still works and remains right for a large pool.

## Provenance

`dockq_torch.py` came from `archive/diffusion_commit_clean_v2/`, extended here to return fnat,
iRMSD and LRMSD alongside DockQ — they are each already computed as a full N × N tensor on the way
to DockQ, so returning them is a copy off the device, not a second pass. It is an exact
reproduction of DockQ 2.1.3, not an approximation, and was validated against OST's DockQ when
written. [pose_pair_matrices.py](pose_pair_matrices.py) builds the matrices for this cohort. The original driver is preserved at `f9c84551:paper_v2/pose_to_pose_dockq_ORIGINAL.py`.
