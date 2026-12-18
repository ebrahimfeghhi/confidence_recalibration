# Diffusion sampling and antibody–antigen pose selection

How much of the gain from additional diffusion samples can a ranker recover while keeping the trunk fixed?

## Sampling and selection

- [Smorodina et al. · Structural Plausibility Without Binding Specificity (bioRxiv, 2026)](https://www.biorxiv.org/content/10.64898/2026.03.02.709004v1.full.pdf#page=9) — With one fixed AF3 seed, 53 of 106 nanobody–antigen systems reached DockQ ≥ 0.23 on the first draw and 22 more did so among 50 draws, giving **50.0% → 70.8%** oracle success (Fig. 3B and Methods). Figure 5F tracks the running best DockQ within each seed, whereas Fig. 5B changes the seed with sampling depth.
- [Abramson et al. · Accurate structure prediction of biomolecular interactions with AlphaFold 3](https://www.nature.com/articles/s41586-024-07487-w#Fig5) — The text accompanying Fig. 5a reports little change in confidence-ranked antibody performance with one versus five diffusion samples per seed. This comparison leaves open how much the best available pose improved.
- [Benchmarking all-atom biomolecular structure prediction with FoldBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC12800276/) — Supplementary Fig. 5B compares multiple diffusion draws from one backbone representation with rerunning the whole model under different seeds. The authors report a higher oracle for independent runs but little difference under confidence ranking.
- [Clifford et al. · Pocket restraints guided by B-cell epitope prediction improve Chai-1 antibody–antigen structure modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC13393073/) — Figure 1a compares the highest-confidence pose with the best DockQ among five poses across 1,628 antibody–antigen complexes. The AF3 predictions share a single trunk, giving a fixed-budget comparison.
- [Jing et al. · Promera (bioRxiv, 2026)](https://www.biorxiv.org/content/10.64898/2026.06.07.729267v1.full.pdf#page=18) — Figure 11 separates ipTM–DockQ correlation within a seed from correlation between seed averages. For Protenix-v1 on antibodies, Pearson correlation was 0.08 within seeds and 0.23 across seeds.

## Pose diversity and shortlists for molecular dynamics

- [Raouraoua et al. · MassiveFold at CAPRI Round 55 (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC13648903/) — The authors grouped AF2 predictions into five clusters by TM-score relative to the highest-confidence prediction and kept the most confident pose in each cluster. Across three antibody–antigen targets, best-of-five DockQ was generally similar to the AF2 baseline (Fig. 1). This comparison did not isolate the effect of diversity against the five highest-confidence poses from the same pool.
- [Scafuri et al. · Enhanced Molecular Dynamics Method to Efficiently Increase the Discrimination Capability of Computational Protein–Protein Docking (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8582249/) — The authors used scaled molecular dynamics to rerank cluster representatives. All eight systems already had a near-native representative among the 20 highest-ranked clusters. This selection criterion limits what the study can tell us about how often a shortlist captures a near-native pose.
- [Costa et al. · Overcoming structural complexity in Galectin-3BP through an integrative computational antibody design workflow (2026)](https://doi.org/10.1016/j.compbiomed.2026.111550) — The authors selected candidates using several combinations of REF15 and ΔHADDOCK scores before heated molecular dynamics (§§2.5–2.6). This single-antigen study diversified candidates through scoring criteria and did not benchmark structural clustering at a fixed budget of five poses.

**Open question.** For the same pool of Protenix v2 predictions, how often does a structurally diverse shortlist of five contain an acceptable, medium or high-quality pose compared with the top five by ipTM? Report success across all targets separately from recovery among targets where the full pool contains a qualifying pose.

## Reranking baselines

- [ABAG-Rank](https://pmc.ncbi.nlm.nih.gov/articles/PMC13588714/) — Uses pooled inter-chain PAE and Cα distance statistics across 50 AF3 poses per complex, generated with 10 seeds and five diffusion samples per seed.
- [AbPoolRank · Breadth over Depth](https://pmc.ncbi.nlm.nih.gov/articles/PMC13803532/) — Uses geometric consensus, epitope agreement and support balanced across different predictors. Its grouping variable is the predictor that generated each pose.
- [DeepRank-Ab](https://doi.org/10.1038/s42003-026-10408-4) — Predicts interface quality from the 3D contact graph of an individual pose. It can score a pose even if no other seed sampled anything similar.
- [mAbClust (2026 preprint)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12803113/) — Groups spatially similar AF3 predictions and uses median interface ipTM to rank clusters (Fig. 4). This is a precedent for sharing confidence across poses, with limited applicability to isolated predictions.
- [AutoHMD](https://doi.org/10.1093/bioinformatics/btag757) — Heated molecular dynamics distinguished high-quality from incorrect antibody poses more reliably than it distinguished high from medium quality (§§3.4–3.5). The Boltz-2 evaluation covered 12 poses across nine antigens, leaving selection from a single trunk’s shortlist untested.

## Shared transformations across residue pairs

- [ConforNets · Latents-Based Conformational Control in OpenFold3 (2026 preprint)](https://arxiv.org/abs/2604.18559) — Section 3.2 applies the same learned affine transformation to every residue pair before the Pairformer. The authors showed transfer of conformational changes within protein families (§5), leaving open whether this constraint reduces memorization in antibody pose ranking.
