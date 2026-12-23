# Trunk agreement with contacts from the saved DeepRank-Ab graphs

For each predicted pose, take the cross-chain atom edges stored in its DeepRank graph and keep the antibody chain and antigen chain specified for that benchmark interface. Count each residue pair once. For each pair, read the probability that Protenix assigns to its representative atoms lying within 5.125 Å. Average these probabilities to score the pose. DeepRank checks atom contacts within 5 Å. Protenix predicts Cβ distances (Cα for glycine), so a side-chain contact can receive a small probability even in an accurate pose.

![Trunk support for the two DockQ cohorts](contact-support.png)

| Cohort | Poses with a contact on the named interface | Median of the ten seed medians |
| --- | ---: | ---: |
| Diverse DockQ | 144/150 | 0.0096 |
| All 15 DockQs ≥ 0.80 | 150/150 | 0.0784 |

Every one of the 300 poses has a stored DeepRank graph. All 15 poses of 8fja_AE have 7–10 unique contacting residue pairs on the named interface. Six poses of 5xcv_BC have no stored contact on the named antibody chain, although their whole-antibody graphs have 48–55 unique cross-chain residue pairs. We leave their support undefined and retain all six rows in the CSV.

[Per-pose results](scores.csv) include named-interface and whole-antibody contact counts. [Pair-level results](residue-pairs.csv.gz) give the trunk probability, zero-based trunk token indices, and undirected atom-edge count for each contacting residue pair. [Per-seed results](seed-summary.csv) include coverage, median support, and within-seed Spearman correlation with ipTM. The [frozen roster](../poses.csv) lists the interface, physical chains, and seed for each pose. The previous [representative-atom contact results](../README.md) are also available.

## Reproduce

Run from this directory in the repository. The first command needs NumPy and h5py. The second uses the [original distogram decoder](../score.py) and Protenix environment. To regenerate just the figure, run the last command on the committed scores.

```sh
root=/home/ebrahim/confidence_recalibration/extra_training
graphs=$(mktemp)
"$root/training/runs/deeprank_ab_cpu/.venv/bin/python" extract.py \
  --data-root "$root" --output "$graphs"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ebrahim/Protenix/.venv/bin/python score_graphs.py \
  --data-root "$root" --checkpoint /home/ebrahim/checkpoint/protenix-v2.pt --graphs "$graphs"
python ../plot.py --deeprank-contacts
```

The extractor checks the stored edge types, distances, and reverse edges. The scorer reverses DeepRank’s heavy-then-light chain renumbering, verifies residue names, and checks each stored residue pair against the pose coordinates (5.02 Å tolerance threshold for the coordinate check). Membership comes exclusively from the saved graph. The decoder sums the first ten bins of the symmetrized trunk distogram. The plot uses the same vertical scale in both panels, and the ring marks the highest raw ipTM in each seed.
