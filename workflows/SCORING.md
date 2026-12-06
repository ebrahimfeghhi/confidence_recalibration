# Scoring and verification

A score row identifies a structure, seed, sample ID, and native reference interface. OpenStructure maps that reference interface to the two chains in the predicted pose. Use those two model chains to read the off-diagonal ipTM cell. Protenix indexes that matrix by model asym ID, so the code checks the CIF chain labels against the cached feature order. [OpenStructure compare-structures](https://openstructure.org/docs/2.11/actions/), [AlphaFold 3 confidence outputs](https://github.com/google-deepmind/alphafold3/blob/main/docs/output.md), [Protenix implementation](https://github.com/bytedance/Protenix/blob/main/protenix/model/sample_confidence.py)

Preserve pose-specific assignments for sequence-compatible copies. For a contradicted assignment, the audit requires a unique replacement supported by the resolved reference residues, their spacing, and a one-to-one assignment across the structure. Rescore those pairs with OpenStructure's explicit chain mapping. DockQ v2 likewise uses sequence identity to establish equivalent chains before considering their permutations. [OpenStructure chain mapping](https://openstructure.org/docs/2.11/mol/alg/chain_mapping/), [DockQ v2 paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC11467047/)

## Rebuild the CSV

From the workflow checkout, set `PY` and `DATA` as in the [README](README.md). Reconstruction consumes the raw `results459.csv`, the archived OpenStructure mapping table, and the original pose and confidence caches. The [raw baseline snapshot](https://github.com/ebrahimfeghhi/confidence_recalibration/blob/f9c84551219c0288014db8cb29b28d53da639c35/extra_training/analysis/results459.csv) differs from the verified CSV used by training and diagnostics.

```bash
CODE="$PWD"
(
  set -e
  cd "$DATA"
  WORK=/tmp/confidence-score-rebuild
  SCORE="$CODE/workflows/recompute_results459_iptm.py"
  BASELINE="$DATA/analysis/results459.csv"
  "$PY" -BI "$SCORE" prepare --work-dir "$WORK" --baseline "$BASELINE"
  "$PY" -BI "$SCORE" recover --work-dir "$WORK" --baseline "$BASELINE"
  "$PY" -BI "$SCORE" recover7tr4 --work-dir "$WORK" --baseline "$BASELINE"
  test "$("$PY" -BI "$CODE/workflows/runtime/run_logging/cards_busy.py" 1 \
    --holder-file training/runs/gpu_holder_pids)" = 0
  CUDA_VISIBLE_DEVICES=1 "$PY" -BI "$SCORE" gpu \
    --shards 1 --with-supplement --work-dir "$WORK"
  "$PY" -BI "$SCORE" merge --work-dir "$WORK" --baseline "$BASELINE" \
    --out "$WORK/reconciled.csv"
  "$PY" -BI "$CODE/workflows/repair_sequence_pairs.py" repair \
    --input "$WORK/reconciled.csv" --output "$WORK/results459_chain_pair_iptm.csv" \
    --work-dir "$WORK/pinned-ost" --matrix-work-dir "$WORK"
  "$PY" -BI "$CODE/workflows/repair_sequence_pairs.py" audit \
    --input "$WORK/results459_chain_pair_iptm.csv"
)
```

The final table carries the two scores, named model chains, and source records. Sequence-pinned repair keeps the corresponding OpenStructure results in its work directory and reads ipTM from the saved matrix for that exact pose. Rows marked `no_native_interface` are reference pairs without native contacts under OpenStructure's DockQ definition.
