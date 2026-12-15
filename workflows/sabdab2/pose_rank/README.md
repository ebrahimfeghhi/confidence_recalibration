# Does contact recurrence across seeds help pick one pose?

This reference implementation compares a frozen confidence score with the same score plus a learned correction. It targets the SAbDab2 development manifest with 2,135 Train and 364 Val inputs. The primary metric is the mean DockQ of **one selected candidate per input** from the five seeds × 30 saved poses. The official Test split is excluded.

The CPU tests use synthetic data. Production archives, CUDA, speed, and real Val performance remain unverified. This package implements the proposed ranker and the anchor baseline. ABAG-Rank is a separate comparison.

## Updated protocol for issue #21

Fit once for all 12 epochs. Every epoch uses all 2,135 training inputs. Keep the existing Val as the only validation set. The random-500 cohort stays in Train and gets one dedicated evaluation using the best Val checkpoint after all 12 epochs. No cross-validation, inner holdout or separate refit. The official Test split remains untouched.

If the original CPU extraction is running, let it finish. The cache key and contents are compatible with commit a1795b8bb. Use this revised checkout for the fit, with the same RANK_WORK and a fresh RANK_NAME. Skip smoke and cache phases already completed. Run the revised test_run.py with the same Python environment before fitting. Never start a second writer in an active cache.

## Launch on Alderaan

Use a separate checkout on the experiment branch. From its repository root, run in Bash with Python 3.11+, NumPy, SciPy with rankdata(axis=...), PyTorch, Gemmi and the zstd executable. CPU verification used Python 3.12, torch 2.8 CPU, NumPy 2.3.5, SciPy 1.17.0 and Gemmi 0.7.5. Reuse the server environment if compatible.

```bash
export SABDAB2_TRAIN_READY="$HOME/confidence_recalibration/extra_training/SAbDab2_v0.3.0/fold_preflight/training_ready"
export RANK_PYTHON="$HOME/Protenix/.venv/bin/python"
export RANK_WORK="$SABDAB2_TRAIN_READY/geometry-rank-v1"
export WORKERS=4 RANK_NAME=fulltrain12
workflow="$PWD/workflows/sabdab2"
run_phase() {
    bash "$workflow/with_training_memory.sh" bash "$workflow/pose_rank/launch.sh" "$1"
}
run_phase smoke
```

Confirm the paths, installation, host allocation, quota and scratch location first. The wrapper uses the repository's systemd memory limits. In an existing managed job with equivalent limits, use `bash "$workflow/pose_rank/launch.sh" smoke` and likewise for the next phases. Logs go to RANK_WORK. The smoke phase runs three synthetic CPU checks, then processes four real Train inputs. Check archive compatibility and estimate full extraction cost before expanding. Verify at least one repeated-antigen case, a long input, and any noncanonical residue case on Train. Set RANK_WORK to approved writable storage outside this checkout.

```bash
run_phase cache
# In a GPU allocation, keep the scheduler's CUDA_VISIBLE_DEVICES.
# On a shared host without a scheduler, first set it to the assigned GPU.
run_phase fit
```

Use one assigned GPU. The script never changes allocations. The cache is keyed by the frozen manifest and extraction code. Manifest SHA-256 must be `fa98b5c78a91b36be84d937306c526f3dcef84bb19a37b902e57e86b3d09da2e`. Its release path must resolve locally. Keep the release immutable. The reader checks pose and score hashes at extraction, writes each NPZ atomically and skips existing shards on rerun. Use one cache writer. If a shard is damaged, quarantine it before rebuilding. If memory is tight reduce RANK_BATCH while retaining all 150 poses, and report the change. Training restarts from scratch after interruption. Use a fresh RANK_NAME to preserve prior output. Logs, cache, checkpoints and data stay external to Git.

## Architecture and loop

`contacts.py` extracts edges from predicted coordinates. `preflight.py` reads the caches, collects the raw anchor and computes supervision separately. `pose_rank.py` builds the two recurrence features and defines the model. `fit.py` runs one optimization schedule. `run.py` trains once and tracks the best Val checkpoint. `reports.py` summarizes Val after each epoch and the fixed Train diagnostic once.

| Stage | Width and calculation |
|---|---|
| Pair | 21 Cα Gaussian responses (centers 0–20 Å, σ 1 Å), 17 heavy-atom responses (0–8 Å, σ 0.5 Å), 6 local direction components, two learned 8-value residue embeddings and 2 recurrence rates = 62 |
| Shared encoder | 62 → 64 → 64 |
| Message passing | 64 + two endpoint summaries of 64 means and one log degree each = 194 → 64 → 64. Add this update to the pair |
| Pose | 64 means, 64 attention-pooled features, log(1 + pair count) = 129 |
| Decoder | Concatenate the pose and its difference from the 150-pose mean. 258 → 64 → 64 → dropout → 1. Center corrections across all poses |

Each two-layer block uses LayerNorm after the first linear transform and SiLU after both transforms. The embedding table includes an unknown token. The head never reads the trunk, ESM or PAE.

## What goes in

* For each candidate, the anchor is the maximum raw chain-pair ipTM over every predicted antibody-to-antigen chain pair. It is a starting choice for a single pose decision. Also benchmark other strong native scores under the same rules before claiming a win.
* Use predicted geometry for all those pairs. Each residue pair within 8 Å by minimum heavy-atom distance supplies two distances, two three-component directions in right-handed backbone frames, and the two amino-acid identities. There are no sequence embeddings, PAE, reference contacts or reference-dependent crops in the model.
* Mark a contact when its minimum distance is at most 5 Å. Estimate how often the same pair contacts among the 29 other poses of that seed and among the 120 poses of other seeds. Give sequence-identical copies of the same role one vote per pose, using the union of contacts at the same residue positions. Keep their geometry separate. The model can learn either sign for these features.
* The reader assumes one protein per model chain, stable model-chain IDs, 1-based label sequence positions covering the input, and N, CA and C coordinates for every residue. It fails on inconsistent input. Check the frozen manifest, chain_roles.csv, instances.csv, per-bundle verified.json, trunk.json, poses.tar.zst and interface_scores.csv against the actual checkout. Audit equivalent copies by permuting copy IDs and checking score stability.

## How it learns

A width-64 MLP encodes each pair. Messages summarize the other contacts incident on each endpoint, including the contact itself. A second MLP updates pairs, then mean and attention pooling plus log contact count describe each pose. A decoder sees both the pose descriptor and its deviation from the 150-pose mean. The final linear layer starts at zero. This version has 46,250 trainable parameters.

Let x be raw ipTM, y be mean DockQ and C subtract each input's 150-pose mean. Fit a single positive slope a by weighted least squares of C(y) on C(x) using fitting inputs only. The model adds a correction d to a times x. Minimize mean squared C(a x + d - y) across each pool. This is equivalent to squared error on signed pairwise DockQ differences up to a constant. One pass retains both seed-mean differences and pose differences within each seed. It is a surrogate for selecting the best candidate. A lower loss need not imply better top-1 DockQ.

The target averages scored antibody–antigen interfaces within each reference and then scorable references within the input at each pose. Native assignments enter only the labels. No reference is available to the score path. The score is a ranking statistic, not a probability.

## Training and decision rule

* Merge Oxford groups sharing PDBs and inputs from the frozen development manifest. Use groups for training weights and bootstrap uncertainty. Keep all inputs in their frozen partitions.
* Each input's training weight is proportional to the inverse square root of its fitting group size. This makes total group weight grow as the square root of its size. It is a hypothesis motivated by the two dominant groups. The outer evaluation gives every scorable input one vote.
* Use AdamW at 0.0003, weight decay 0.01, gradient norm clip 1, cosine decay to 0.00003 over 12 epochs, seed 42 and dropout 0.1. Fit the positive anchor slope once on all Train inputs. Keep correction strength fixed at 1.0. Training continues through epoch 12 even if an earlier epoch scores higher.
* At each epoch end save the inference checkpoint and evaluate only Val. Log online training metrics from the optimizer forwards without extra passes. Select by highest pooled Val mean top-1 DockQ, breaking exact ties in favor of the earlier epoch. Preserve the anchor comparison even if every checkpoint loses to it. Do not tune correction strength on Val.
* Read the root `decision.json`, `history.csv` and `best.pt`. Each `epoch_01` through `epoch_12` folder contains model.pt, val_scores.npz and val_by_input.csv. Val scores and targets are shaped [input, 5, 30] ordered by seeds 500000–500004 and sample IDs 0–29. For a one-pose decision, argmax over the two trailing axes, breaking ties in that order. The output retains one unscored input, excluded from the reported 363. The script prints a paired 95% percentile interval over 10,000 resamples of merged Val groups.
* Within-seed diagnostics in this script restrict selection to 30 at a time but retain all 150 poses as feature context. They answer a different question from a standalone one-seed test. Use --no-support for a matched ablation without the recurrence features, with a fresh output path. This still uses relative pooling over 150. Predeclare any additional comparisons.

## Results and checks

Each epoch shuffles inputs without replacement. One optimizer update per batch, eight complete inputs (1,200 poses) except the final partial batch. No accumulation or mixed precision. AdamW uses betas (0.9, 0.999), epsilon 1e-8 and no warmup. No pose cropping. The full fit has 267 updates per epoch at batch size 8. Every epoch comprises 266 full batches and a final seven-input batch, or 320,250 training poses. No mid-epoch checks. Save the checkpoint before scoring. Each evaluation uses model.eval() and no gradients. Resume training mode for the next epoch.

The launcher verifies the frozen random-500 list and its references. Each epoch writes to RANK_WORK/RANK_NAME/epoch_NN. Val scores, `val_metrics.json` and the per-input CSVs are saved there. The `online_train_*` columns in history.csv report pooled and within-seed top-1 DockQ and Spearman from all training inputs using detached predictions recorded before each batch update. These measurements combine changing weights and active dropout. Use them as a training trace only.

After epoch 12 the runner reloads best.pt and scores the frozen random-500 once with dropout off. Outputs are `best_train500/train500_metrics.json`, `best_train500/train500_metrics.csv` and `best_train500/train500_scores.npz` under the run directory. Match train500_epoch in decision.json to best_epoch and use the same epoch's Val report for comparison. The random-500 report plays no role in selection.

Both fixed-checkpoint reports include pooled and within-seed selected mean DockQ, fractions passing the strict >0.23 and >0.49 cutoffs and Spearman. Apply cutoffs on each interface before averaging. Spearman compares scores with the per-pose averaged DockQ and excludes undefined correlations. The JSON includes paired sample sizes, cluster-bootstrap intervals for changes, random expected DockQ, best achievable DockQ, and pooled changes of winner. The oracle is the highest average DockQ of one available pose. Read the absolute numbers alongside the anchor and oracle. A gain in Spearman alone does not meet the primary objective.

## Fair head-to-head

The existing per-interface benchmark may select different winners for different reference interfaces. Keep it as a separate diagnostic. Its reported 0.523 is not directly comparable to this one-winner endpoint. Do not use the saved DockQ-maximizing assignment to choose input chains, features or the anchor.

1. Retrain full ABAG-Rank on the same Train inputs with the same fixed Val set and one-pose target. Give it its normal PAE, confidence and language-model features. Retrieve or regenerate PAE features on exactly the same poses if needed. Identify reduced-feature versions separately. Include the released pretrained model only as a separate result with an overlap caveat.
2. For each method, score the same candidate IDs for an input. Normalize ABAG-Rank over all 150 real candidates together, with no padded candidates in the statistics. Verify invariance to reordering and compare with the released inference path. Report unsupported cases and the paired intersection. Include the strong native baseline and ABAG-Rank's combined score where supported. Choose the primary competitor before scoring Val.
3. Align external scores to val_scores.npz by input, seed and sample ID. Compare mean paired selected DockQ differences with cluster bootstrap intervals. Report how many picks changed, gains versus losses, and secondary threshold success. For threshold metrics apply the threshold per interface on the chosen pose before averaging. The bundled runner implements the anchor comparison. External baseline training and scoring are separate.
4. If the full model improves, check the no-support ablation and repeat with multiple training seeds. Show the whole Val curve and epoch 12 alongside the selected checkpoint. The best Val value is a model-selection estimate. Its paired interval does not correct for epoch selection. Freeze the method before an official Test evaluation.

## Reference points

* [Frozen split and generation](https://github.com/ebrahimfeghhi/confidence_recalibration/tree/main/workflows/sabdab2)
* [ABAG-Rank methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13588714/) and [inference code](https://github.com/tadteo/ABAG-Rank/blob/main/run_inference.py)
* [AbPoolRank](https://pmc.ncbi.nlm.nih.gov/articles/PMC13803532/) tested agreement across different predictors. The added value of agreement across real seeds of a single predictor is an open hypothesis in this pilot.
