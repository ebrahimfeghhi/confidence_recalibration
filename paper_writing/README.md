# Sampling and selection of antibody–antigen docking poses

[Download the Word manuscript](manuscript.docx)

Protenix frequently sampled an acceptable antibody–antigen pose that its confidence score failed to select. On SAbDab2, an acceptable pose was available for 92.3% of interfaces, while the pose with the highest chain-pair ipTM was acceptable for 68.9%. The same gap appeared on PXMeter (81.5% versus 51.6%) and FoldBench (91.2% versus 73.7%).

![Oracle and ipTM-selected docking quality across three datasets](figures/figure-1.png)

Figure 1. Quality of the best available pose and the ipTM-selected pose. Each interface contributes equally. Bars show mean DockQ and the fraction of interfaces reaching acceptable (DockQ ≥ 0.23) or medium (DockQ ≥ 0.49) quality. Candidate pools contained five original poses per seed, with 15 seeds for SAbDab2 and 100 for PXMeter and FoldBench. Both selectors saw the same poses in each draw. Error bars show 95% intervals from 5,000 bootstrap resamples of structures.

## Additional diffusion samples improve the best available pose

With one pose per seed, increasing from one to 15 seeds raised mean oracle DockQ from 0.421 to 0.649 and ipTM-selected DockQ from 0.421 to 0.540. At 15 seeds, expanding from one to 15 poses per seed raised oracle DockQ by 0.085 but selected DockQ by only 0.007. The fraction of interfaces reaching medium quality rose by 10.2 percentage points for the oracle and 0.8 points for the ipTM pick. [Abramson et al. (2024)](https://doi.org/10.1038/s41586-024-07487-w) reported no significant change in top-ranked antibody–antigen accuracy when AlphaFold 3 used five diffusion samples per seed instead of one. That comparison left open whether additional samples produced better poses. In Protenix, they did, but ipTM captured little of the improvement.

![Oracle and ipTM-selected docking quality as the number of seeds increases](figures/figure-2.png)

Figure 2. Seed scaling with one or 15 poses per seed on 1,087 SAbDab2 interfaces from 542 structures. For each interface, the oracle picks the pose with the highest true DockQ (gray), and Protenix picks the pose with the highest chain-pair ipTM (blue). Each of 300 paired draws uses the same seeds for both pools. Dashed lines use one randomly chosen original pose per seed, and solid lines use all 15 poses. Shading spans the middle 95% of draws. Brackets show the gain from adding poses at 15 seeds.

## Why does ipTM miss better diffusion samples?

Does ipTM miss better diffusion samples because it relies on the trunk shared by poses from one seed, or because their structural differences are hard to judge? Both could contribute. Removing pose-distance inputs lowered mean selected DockQ from 0.540 to 0.489 when ipTM chose among 15 seeds with one pose each (Figure 3A). Pose information therefore helps ipTM choose among seeds.

To examine the second possibility, we used DeepRank-Ab, which scores the predicted structure without access to the Protenix trunk (Figure 3B). With one pose per seed, increasing from one to 15 seeds raised mean selected DockQ from 0.459 to 0.534. At 15 fixed seeds, adding poses raised oracle DockQ from 0.675 to 0.755, while DeepRank’s pick fell from 0.534 to 0.527. This suggests that even a structure-based method struggles to recognize improvements among diffusion samples from the same seeds.

![Seed and diffusion scaling with the Protenix pose-input ablation and DeepRank-Ab](figures/figure-3.png)

**Figure 3.** **A.** Standard ipTM and ipTM without pose-distance inputs rank identical candidates on 1,087 SAbDab2 interfaces. **B.** DeepRank-Ab selection on 892 interfaces. The upper row varies the number of seeds with one pose per seed. The lower row adds poses at fixed seed counts and shows the change from one pose per seed. Each curve averages 300 paired draws. Shading, where shown, spans the middle 95% of draws.

## Confidence tracks agreement with the trunk

At 15 seeds, expanding from one to ten poses per seed raised mean oracle DockQ from 0.651 to 0.725, while the winning pose’s mean trunk-agreement percentile fell from 54.8 to 51.7 (Figure 4A). With one pose per seed, increasing from three to 15 seeds raised both measures (0.539 to 0.651 and 53.8 to 54.8).

At the same DockQ percentile, poses ranking ten points higher in trunk agreement averaged 3.7 points higher in predicted ipTM percentile (Figure 4B). This association could help explain why ipTM overlooks some of the better diffusion samples.

![Oracle pose quality, trunk agreement and ipTM percentile](figures/figure-4.png)

**Figure 4.** **A.** Panel A compares one and ten poses per seed over 300 paired draws. For each interface and draw, the left plot shows the highest DockQ and the right plot shows that pose’s agreement with its own seed’s trunk. Agreement ranks poses within each interface by mean antibody–antigen distogram loss, with lower loss receiving a higher percentile. Shading spans the middle 95% of draws. **B.** A linear regression predicts ipTM percentile from DockQ and agreement percentiles, with equal weight per interface. Dots show the predicted change for a ten-point increase in one predictor at a fixed value of the other. Bars show 95% confidence intervals clustered by structure. Adding agreement to DockQ raised the explained variance from 6.6% to 19.9%.

## Selection fails within a trunk, not across trunks

A seed moves the trunk and the diffusion noise together, so the curves above cannot say which of the two the gain from added seeds comes from. We re-ran diffusion on the same cached trunks with the diffusion seed held fixed, so that a given pose index carries identical initial noise, churn noise and augmentation at every seed. Scaling seeds along a pinned index then varies the trunk alone. On 259 SAbDab2 interfaces from 150 structures, pinning left most of the gain intact: oracle DockQ rose 0.180 from one to 15 seeds against 0.217 with the noise free, so the trunk alone accounted for 83% of it. Releasing the noise added 0.034 to the oracle but 0.001 to the ipTM pick.

That comparison still leaves a simpler explanation open, because the two sources do not offer equal headroom and a selector ranks widely spaced candidates more easily. To remove it we swept each source separately from one to 15 candidates and plotted selected gain against oracle gain rather than against pool size, which compares the two at equal headroom everywhere (Figure 5). Diffusion diversity offered an oracle gain of 0.127, 70% of the 0.180 available from trunk diversity, so its headroom was not the limitation. ipTM converted 0.003 of it. At the same oracle gain, trunk diversity yielded 0.075, a difference of 0.072 mean DockQ, 6.4 percentage points at acceptable quality and 9.4 at medium. The diffusion curve is flat from the first added candidate rather than falling away as the pool grows, so ipTM is not degrading as diffusion diversity accumulates; it extracts almost none of it at any pool size, while taking roughly 60% of what trunk diversity offers.

![What ipTM takes from each kind of diversity, at matched oracle gain](figures/figure-5.png)

**Figure 5.** Selected gain against oracle gain on 259 SAbDab2 interfaces from 150 structures, each curve sweeping its candidate pool from one to 15. Trunk diversity varies seeds at a single pinned pose index, so the diffusion noise is identical across seeds; diffusion diversity varies poses within one seed, so the trunk is identical across poses. Both are measured against a one-candidate baseline, and 300 draws are averaged at each pool size. Bands span the five pinned pose indices and the 15 seeds respectively. The dotted diagonal is perfect selection and the bracket is the extra DockQ that trunk diversity yields at the oracle gain the diffusion arm reaches.

**Sampling.** Figure 4 uses the earlier ten-pose cohort of 1,080 SAbDab2 interfaces. Figure 2 uses the expanded 15-pose cohort of 1,087. Panel A draws up to 15 seeds per interface. Panel B uses all 183,150 pose–interface observations (939 training interfaces with 15 seeds and 141 validation interfaces with 30 seeds, ten poses per seed). Figure 1 uses 1,087 SAbDab2 interfaces and five original poses per seed. Figure 5 uses the pinned-noise cohort of 259 interfaces, the structures regenerated so far, each with 15 seeds carrying five pinned poses and all 15 original and regenerated poses.
