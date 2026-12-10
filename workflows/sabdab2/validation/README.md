# Validation split

[build.py](build.py) reproduces the draft holdout from the published Oxford train groupings, keeping shared PDBs and identical model inputs together. It checks for overlap with the official test partition. The [draft PDB list](val-pdbs.txt) holds out 502 reference examples and leaves 3,663 in training before optional native-contact filtering. [summary.json](summary.json) records the counts and source fingerprints.

```bash
python3 workflows/sabdab2/validation/build.py /path/to/SAbDab2_v0.3.0 /path/to/draft-output
```
