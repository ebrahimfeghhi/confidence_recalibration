# Trunk support for residue pairs within 10.125 Å

For each pose, collect every residue pair on its named antibody–antigen interface with Cβ-to-Cβ distance ≤ 10.125 Å, using Cα for glycine. For each pair, sum the probability in the first 26 bins of its seed’s frozen distogram and take the arithmetic mean across those pairs. Both the contact definition and the probability use the same distance cutoff. A higher value means the trunk placed more probability on the observed pairs being within that distance. The score considers only pairs that came within the cutoff in that pose. An empty contact set leaves the score undefined.

![Trunk support across the same 20 seeds](contact-support.png)

The [frozen roster](../poses.csv) contains 15 poses for each of the 10 diverse-DockQ and 10 all-high-DockQ seeds. Each dot is one pose. Its color gives experimental DockQ and the ring identifies the highest ipTM in that seed. The [pose table](scores.csv) includes the contact counts, support, DockQ and ipTM. The [seed table](seed-summary.csv) gives median support and the within-seed Spearman correlation with ipTM.

## Reproduce

Run from the parent directory, which contains the shared scorer and plot scripts.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ebrahim/Protenix/.venv/bin/python score.py --cutoff 10.125 \
  --data-root /home/ebrahim/confidence_recalibration/extra_training \
  --checkpoint /home/ebrahim/checkpoint/protenix-v2.pt
python plot.py --cb-10
```
