# Confidence-head workflows

This folder runs cropped PAE training, within-seed DockQ ranking, chain-matched scoring, the 200-blueprint diagnostic, and Paper V2 figures. The Protenix runtime and shared cache and loss code live in [extra_training](../extra_training) and [eval](../eval). Alderaan holds the pose banks, reference structures, trained heads, and paper inputs.

Run these commands from the root of the workflow checkout using the Alderaan Protenix environment.

```bash
PY=/home/ebrahim/Protenix/.venv/bin/python
DATA=/home/ebrahim/confidence_recalibration/extra_training
CODE="$PWD"
```

## Training

```bash
"$PY" -BI workflows/train.py pae --data-root "$DATA" --cards 4,7 --lambda 0.1
"$PY" -BI workflows/train.py ranking --data-root "$DATA" --cards 4,7 \
  --rank-weight "$RANK_WEIGHT" --inputs-dir /tmp/confidence-ranking-inputs
```

The commands print a preview. Add `--execute` to run on the named idle cards. Run records and checkpoints go to `extra_training/training/runs/` in the workflow checkout. Use `--resume` with an existing checkpoint for a continuation and `--numa-map 0:0,1:0` to reproduce the original binding on Alderaan.

The PAE recipe uses the train80 manifest, eight sibling poses per blueprint per visit, the same 256-token crop for the whole blueprint, and stock cross-entropy on all valid token pairs. Set `--lambda 0`, `0.1`, or `1` to choose the centred term weight. Existing trained runs are `psuwh4`, `aew5x4`, and `4atrhq`, respectively. The shipped head is the untrained comparison. The original λ=0.1 run resumed after epoch 1, which had TF32 disabled. The preview starts a new run with TF32 enabled unless it receives a resume checkpoint.

The ranking recipe compares all 30 siblings using centred DockQ regression per reference interface and adds stock PAE. Its preflight reads the verified pose-level chain mapping, checks complete labels for all native interface groups, and restricts crop choices where necessary to keep every scored chain. Choose and record the ranking weight for the experiment. `--grad-norm-every 1` records the separate PAE and ranking gradients during a smoke test.

[build_crop_pool_abag.py](build_crop_pool_abag.py) builds the antibody–antigen anchored crop pool from the cached fold. Training and cache regeneration use the same pose and label ordering helpers in [phase_j_build_cache.py](../extra_training/phases/phase_j_build_cache.py).

```bash
(cd "$DATA" && "$PY" -BI "$CODE/workflows/build_crop_pool_abag.py" \
  --skip 9mx1,4zto,9q5m --out /tmp/confidence-crop-pool)
```

## ipTM and DockQ

[result459 reconciliation](recompute_results459_iptm.py) rebuilds the shipped-head table from Alderaan's cached matrices, pose banks, and OpenStructure records. Run it from `$DATA`. Its stages are `prepare`, the two CPU recoveries `recover` and `recover7tr4`, the GPU shards, and `merge`. The merge checks the source digest and exact pose coverage and refuses to overwrite the final `analysis/results459_chain_pair_iptm.csv`. The output carries both scores, both model chain labels, and verification provenance. `no_native_interface` identifies reference chain pairs for which OST establishes no native contacts.


```bash
(
  set -e
  cd "$DATA"
  WORK=/tmp/confidence-score-rebuild
  SCORE="$CODE/workflows/recompute_results459_iptm.py"
  "$PY" -BI "$SCORE" prepare --work-dir "$WORK"
  "$PY" -BI "$SCORE" recover --work-dir "$WORK"
  "$PY" -BI "$SCORE" recover7tr4 --work-dir "$WORK"
  test "$("$PY" -BI run_logging/cards_busy.py 1)" = 0 || exit 1
  CUDA_VISIBLE_DEVICES=1 "$PY" -BI "$SCORE" gpu --shards 1 --with-supplement --work-dir "$WORK"
  "$PY" -BI "$SCORE" merge --work-dir "$WORK" --out /tmp/results459_chain_pair_iptm.csv
)
```

[ost_dockq.py](../eval/ost_dockq.py) calls OpenStructure with a model CIF and a reference CIF and reads the per-pose mapping. [phase_j_rescore_cache.py](../extra_training/phases/phase_j_rescore_cache.py) computes the per-pose matrix using the existing Protenix head. The scoring code verifies the CIF chain labels against the matrix axis before reading the matching cell.

## Fixed 200-blueprint diagnostic

```bash
"$PY" -BI workflows/diagnose.py check --data-root "$DATA" --output-dir /tmp/confidence-diag200
"$PY" -BI workflows/diagnose.py run --data-root "$DATA" --output-dir /tmp/confidence-diag200 --gpu 1
```

The run evaluates the shipped head plus the epoch-10 λ=0.1 and λ=1.0 checkpoints. It requires all 30 uncropped sibling poses in every blueprint and exports named chain-pair ipTM values for the offline DockQ join. The outputs include one table per interface, one table paired by blueprint, and a summary with equal weight per blueprint. Standard and centred PAE both report the all-valid-pair scope. Prior fixed-pair reports and launch recipes are available in Git history.

## Paper V2

```bash
"$PY" -BI workflows/render_paper.py --source-root "$(dirname "$DATA")" \
  --output-dir /tmp/confidence-paper-figures
"$PY" -BI workflows/render_paper.py --source-root "$(dirname "$DATA")" \
  --output-dir /tmp/confidence-paper-verified --figures 1 \
  --fig1-verified-scores "$DATA/analysis/results459_chain_pair_iptm.csv"
```

The first command reproduces the original panels from Alderaan's paper inputs. The second regenerates Figure 1 using verified training scores, preserving its separate validation rows. The input identities and complete 15-by-15 grids are checked before plotting. Figure 2 uses geometry-derived pose agreement, and Figure 3 uses cross-blueprint confidence-head scores. Their existing inputs are useful for reproduction and need independent verification before being used as updated scientific results.

Retired tracked experiments are recoverable at `f9c84551`. Older paper renders are in [paper_v2/archive](../paper_v2/archive). The workflow checkout references the existing server caches and paper input files.
