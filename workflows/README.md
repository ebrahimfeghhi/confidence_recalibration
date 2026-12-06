# Confidence head workflows

## Training

The launcher for the centred PAE runs is [launch_centred_pae.sh](../extra_training/shell_scripts/launch_centred_pae.sh). It calls [launch.py](../extra_training/run_logging/launch.py), which launches [phase_k_train.py](../extra_training/phases/phase_k_train.py). The GPU 4/7 run `psuwh4` used standard PAE with `--pae-only --centred-pae-lambda 0 --group-k 8 --pose-batch 8`. Its files are in `extra_training/training/runs/psuwh4` on Alderaan. The shell launcher changes into the training checkout on Alderaan.

Within-blueprint ranking plus PAE is pending. The trainer accepts `--rank-loss --rank-form rel --rel-target quality` without `--rank-cross-seed`, but the per-unit branch that supplies ranking coefficients was removed in `b99b047a`. The acceptance check added in `67df9bbf` did not restore the gradient. The cross-seed quality variant also looks up a reference interface name in a label table keyed by model asym tuples. Restore the ranking calculation over siblings of each seed, join DockQ by reference interface and true sample ID, and confirm nonzero ranking and PAE gradients at a shared optimizer step with `--grad-norm-every 1`.

## ipTM and DockQ

- [phase_j_build_cache.py](../extra_training/phases/phase_j_build_cache.py) resolves trunk and pose identity. [phase_j_rescore_cache.py](../extra_training/phases/phase_j_rescore_cache.py) exposes `pair_iptm_only` for head-only scoring from cached trunk features.
- [ost_dockq.py](../eval/ost_dockq.py) exposes `invoke`, `parse`, and `interface` for native DockQ and the pose-specific reference-to-model chain assignment. Resolve the selected model chains against the actual CIF chain labels and model asym IDs before indexing the ipTM matrix. Use the same pose ID and reference interface for both scores.
- The live repair entry point is `extra_training/run_logging/recompute_results459_iptm.py` on Alderaan. It matches CIF chain labels to feature asym IDs and verifies original sample IDs and injected pose sources. Its export path is `extra_training/analysis/results459_chain_pair_iptm.csv`.

## Paper figures

Run the wrapper with a Python environment containing NumPy, pandas, Matplotlib, SciPy, and PyTorch. On Alderaan, the Protenix virtual environment supplies these dependencies.

```bash
/home/ebrahim/Protenix/.venv/bin/python workflows/render_paper.py \
  --source-root /home/ebrahim/confidence_recalibration \
  --output-dir /tmp/confidence-paper-figures
```

The wrapper renders the ipTM panels with [figure1.py](../paper_v2/figure1.py), [figure2.py](../paper_v2/figure2.py), and [figure3.py](../paper_v2/figure3.py). It checks the requested input files before rendering and verifies each PDF and PNG before putting it in the output directory. Use `--figures 2 3` for a subset or `--draws 10` for a Figure 1 smoke test. The manuscript uses 1,000 draws.

| Figure | Inputs relative to the source checkout |
| --- | --- |
| 1 | `paper_v2/controlled_grid_15x15_free15_fig1.csv.gz` |
| 2 | `paper_v2/pose_agreement_free15_fig2.csv.gz` |
| 3 | `extra_training/docs/cross_blueprint_cases_xagree.csv`, `extra_training/docs/cross_blueprint_case_scores.csv`, `extra_training/training/fold/chain_roles_all.csv`, and `extra_training/training/fold/dockq_components.csv` |

Figure 3 uses the DockQ components table to verify each label's model pair. The corrected grids and Figure 3 case files are server-side inputs. The paper cohort includes validation structures, so use the repaired training export to update matching rows when rebuilding the paper grids. `paper_v2/archive/` holds older render outputs.
