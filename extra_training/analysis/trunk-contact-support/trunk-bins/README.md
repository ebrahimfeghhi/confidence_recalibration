# Which distances does each trunk favor?

The [figure](trunk-bins.png) compares the same 20 frozen trunks used for the [10.125 Å pose analysis](../cb-10.125/README.md). The left panel gives the probability-weighted distance-bin index averaged over every residue pair across the named antibody and antigen chains. Bins run from 1 to 64 with bin 64 covering all distances above 21.6875 Å. The right panel gives the largest probability of a Cβ distance ≤ 10.125 Å among those pairs (Cα for glycine). Both summaries use only the trunk.

[Per-trunk results](trunks.csv) include the last-bin probability and the mean of the ten strongest contact probabilities. The [per-bin table](bins.csv) gives the full averaged distribution. The [strongest-pair table](top-pairs.csv) identifies each of the ten strongest physical residue pairs and records whether it was close in each pose and whether its antigen residue contacted any residue on the named antibody chain. Token indices are zero-based. For 2vyr_BG the named interface is assigned to two different physical antigen copies across the 15 poses. We count both physical chain-pair grids once in the trunk summary. An empty hit field means that pose was assigned to the other copy. In each pose the script verifies that the average of its contact probabilities reproduces the previous 10.125 Å result.

Across these ten diverse-DockQ seeds the median expected bin was 63.43, versus 63.39 for the all-high-DockQ seeds. Median probability in the last bin was about 96% in both groups. The median strongest individual contact probability was 36% and 98%, respectively. Eight diverse trunks assigned at most 49% to any individual contact. A diffuse set of weak pair predictions can still localize an antigen region.

Run from this directory on Alderaan using the shared pose roster, cached trunk files and released checkpoint.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/ebrahim/Protenix/.venv/bin/python summarize.py \
  --data-root /home/ebrahim/confidence_recalibration/extra_training \
  --checkpoint /home/ebrahim/checkpoint/protenix-v2.pt
python plot_bins.py
```
