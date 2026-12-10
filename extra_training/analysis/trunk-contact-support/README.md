# Trunk support for the contacts in a predicted pose

The [matched 10.125 Å Cβ analysis](cb-10.125/README.md) uses the same representative-atom distance cutoff for the predicted pose and the trunk.

The [DeepRank graph contact analysis](deeprank-contacts/README.md) uses the pose contacts requested for both cohorts. The earlier representative-atom analysis is preserved below.

For each pose, we identify all residue pairs on the scored antibody chain and antigen chain whose representative atoms are at most 5.125 Å apart. For each such pair we sum the trunk distogram probabilities of all distance bins ending at or below 5.125 Å. The pose score is the arithmetic mean of those probabilities. For protein residues the representative atom is Cβ, or Cα for glycine. A pose with no qualifying contacts has an undefined score and a contact count of zero.

![Per-pose contact support for the two cohorts](contact-support.png)

| Quantity | Diverse DockQ | All 15 poses at DockQ ≥ 0.80 |
| --- | ---: | ---: |
| Poses with one or more qualifying contacts | 121/150 | 118/150 |
| Seeds with a defined median | 10/10 | 8/10 |
| Median of the within-seed median support | 0.042 | 0.634 |
| Median within-seed Spearman correlation of support with shipped chain-pair ipTM | +0.40 | −0.29 |

These are descriptive summaries of the selected seeds. Within each seed, medians and correlations use poses with a defined score. Each eligible seed contributes once to the group summary. Contact counts are especially important here. For example, the 3b9k_AD pose with DockQ 0.973 has zero qualifying representative-atom contacts. The pose with DockQ 0.934 has one, with predicted probability 0.00475.

## Cohort and files

[The frozen roster](poses.csv) identifies every pose, split, interface, seed, and model chain pair used for both this comparison and the earlier all-pair analysis. It includes ground-truth DockQ and shipped ipTM. Samples 0–4 are the originals and samples 100–109 are the two regenerated batches. The decoder scores the physical chain pair listed for each pose, including copy assignments that change between poses.

The diverse cohort comprises the widest within-seed DockQ ranges from distinct structures after requiring at least two regenerated poses below 0.23 and at least one at or above 0.80. The control cohort comprises ten different structures with all 15 DockQs at or above 0.80, matched to the first cohort on split and number of cross-chain token pairs. The roster fixes the comparison independently of the contact-support result.

[Per-pose results](scores.csv) include the contact count, contact support, and original unweighted all-pair distogram loss for all 300 poses. [Per-seed results](seed-summary.csv) give coverage, median support, and the correlation with ipTM. Empty support values denote zero contacts.

## Reproduction

Run from this directory in the repository. Raw cached trunks, generated coordinates, original pose CIFs, and the shipped Protenix-v2 checkpoint are required to recompute the scores. The commands below use the data layout on Alderaan. The scripts also work with another copy of the same inputs by changing the paths.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ebrahim/Protenix/.venv/bin/python score.py \
  --data-root /home/ebrahim/confidence_recalibration/extra_training \
  --checkpoint /home/ebrahim/checkpoint/protenix-v2.pt
python plot.py
```

The scorer uses the existing phase-J cache and CIF helpers, NumPy, SciPy, pandas, Gemmi, and PyTorch. It reads the released distogram weights directly from the checkpoint and applies the linear head in both residue orders before the softmax. The 64 bins have 63 boundaries from 2.3125 to 21.6875 Å. The first ten bins contribute to this score. Original poses are matched to cached coordinates by representative-atom identity, and regenerated batches are checked against the trunk's atom-to-token and chain arrays. Plotting from the committed CSV requires only NumPy, SciPy, pandas, and Matplotlib. Recomputing the previous all-pair loss with these same poses and chain assignments agreed with the earlier results to within 1e-12 for every row.
