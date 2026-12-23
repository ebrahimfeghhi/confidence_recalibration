# Centred PAE confidence-head fine-tuning: implementation and experiment plan

**Date:** 2026-12-05  
**Model:** Protenix v2, cached trunk representations, diffusion poses and experimental structure labels.  
**Priority:** GPUs are expected to become available soon. Prioritize getting the training runs going, not building validation or cross-validation infrastructure.

## 0. Execution order (latest decision; supersedes earlier plans)

1. Implement the new loss, shared cropping and grouped training path. Run the essential correctness and memory checks with no optimizer updates.
2. **Run a gradient-parity probe over one full training epoch**, starting from shipped confidence-head weights and making **no parameter updates**. Calculate the median per-optimizer-batch ratio of standard PAE to centred PAE gradient norms.
3. Launch **three matched training runs**, each independently initialized from the shipped weights:
   - Control: lambda = 0 (standard PAE only).
   - Proposed: lambda = 1.
   - Gradient-parity arm: lambda = the measured median parity ratio from step 2.
4. Train each arm for 20 epochs and evaluate uncropped training-set selection at epochs 0, 5, 10 and 20.
5. Report the three arms' results, and **stop for user approval**. Do not launch validation evaluation, the remaining cross-validation folds, additional hyperparameter sweeps, or optional overfit runs without approval.

Implement only what is needed to run these experiments reliably; do not let optional analysis delay the GPU jobs. Report hard blockers immediately (especially missing sibling poses or an out-of-memory failure). Once the essential checks and parity probe pass, the three runs are the authorized experiment for the implementing agent; no intermediate hyperparameter approval is needed. Use available GPUs sensibly, do not disrupt existing jobs, and record the actual launch commands.

This plan supersedes the earlier centred TM / relative iTM proposal. The new loss has **no d0, TM transformation, scalar ipTM loss, DockQ loss, benchmark-specific chain-pair mask, new model parameters or architecture changes**.

## 1. Scientific objective

Train the confidence head to correctly predict how the actual aligned error of a token pair varies across sibling diffusion poses generated from the same structural blueprint. Use dense relative-error supervision while retaining absolute calibration through the existing standard PAE loss.

Freeze the folding trunk and diffusion model; reuse cached conditioning and coordinates. Initialize the stock confidence head from shipped Protenix weights and fine-tune its existing parameters. Do not add pose-injection modules, change initialization, or change inference scoring. The initial confidence scores must be unchanged.

## 2. Data and sibling groups

- A **complex** is the unit of splitting. Keep all its blueprints and poses together.
- A **blueprint** is one fixed trunk realization (normally a seed) for a complex. Siblings must share the actual trunk conditioning, token identities and token order. Never treat different trunk seeds as siblings.
- Sample **K = 8 distinct sibling poses without replacement** per blueprint visit. Randomly resample each epoch, and use the identical 8 for predicted and true centring.
- Use each pose's own cached coordinates, symmetry/permutation-aligned experimental labels and resolution mask. Respect the existing pose-index to sample-index mapping. Check consistent token/atom correspondence across siblings; refuse and count inconsistent groups.
- Epoch definition: visit every eligible training blueprint once in shuffled order, drawing a fresh crop on each visit. Record actual coverage, skipped groups and reasons.
- Use the first reproducible **80/20 complex-level split** of the training dataset, retaining the 20% holdout unused for now. No homology split is needed. Record the seed and save the split manifest. Do not build a full CV pipeline yet; the holdout simply allows later generalization checks without rerunning the initial training. All three arms use the same 80% and the same fixed candidate pool. FoldBench and PXM-2025 remain untouched.

### Cache preflight

Inspect the real server-side cache before launching. Historical repository configurations used five diffusion samples per seed, while the intended current evaluation uses 30 per seed. Verify the actual number of distinct sibling poses, trunk identities, sample-index mapping, label coverage and evaluation candidate pool. Confirm at least 8 distinct eligible sibling poses per training blueprint and 30 for the proposed within-seed evaluation. Report coverage. If the cache cannot support the requested budgets, stop and report rather than silently mixing seeds, sampling with replacement, lowering K, or describing a smaller evaluation as 30 poses.

## 3. Cropping (training only)

Use Protenix's SpatialInterfaceCropping as closely as possible, changing only the anchor eligibility rule.

- Eligible anchors are antibody tokens within 15 Å of any antigen token, or antigen tokens within 15 Å of any antibody token. Use the original resolved token-centre distance geometry and validity rules; obtain antibody/antigen roles from actual metadata.
- Antibody-antibody (including heavy-light) and antigen-antigen contacts do not qualify anchors. Do not restrict anchors to benchmark-scored chain pairs.
- Draw one eligible anchor uniformly at random. Select the k = min(256, n_tokens) nearest tokens **across the whole assembly**, following the original distance ordering and tie handling. Drop partially included ligands/nonstandard residues as in the original spatial crop; a final crop smaller than 256 is allowed for that reason.
- Use the true structure's coordinates for cropping. Verify common experimental geometry and token correspondence across siblings, including any label permutation.
- One crop per blueprint per visit, shared by all eight poses. Slice all features, trunk tensors, pose and label coordinates with identical token/atom indices. Remap atom-to-token and frame atom indices correctly and clear invalid frames.
- If no anchor or no usable common supervision exists, refuse and count the blueprint, rather than silently falling back to the full assembly.
- **No ground-truth cropping at evaluation or inference.** All reported pose-selection metrics are on uncropped structures.

Cropping is enriched for antibody-antigen contacts; neither loss is restricted to those contacts or chain pairs.

Relevant code: Protenix `protenix/utils/cropping.py` and this repo's `extra_training/phases/phase_j_build_cache.py` (cached slicing/reindexing). Inspect the actually installed code, including local patches.

## 4. Losses

### Standard PAE (absolute error)

Use the existing Protenix 64-bin PAE cross-entropy, with its original binning, validity masks and reduction. Supervise **all valid token pairs within the crop**, including intra-chain and inter-chain pairs. Use PAE-only fine-tuning with standard PAE coefficient 1.0. Do not enable historical `--pae-scored-pairs`, PAE row weighting, ranking losses, relative iTM or other confidence terms. The standard loss should be unchanged for each pose; average it over the eight poses and then over the optimizer batch.

### Centred PAE (relative error)

For logits of shape [K, N, N, M], with M = 64, compute the predicted expected aligned error from the existing Protenix PAE bin centres:

```
p[k,i,j,m] = softmax(logits[k,i,j,:])[m]
pred[k,i,j] = sum_m p[k,i,j,m] * bin_centres[m]
true[k,i,j] = min(sqrt(squared_aligned_error[k,i,j]), bin_centres[-1])
```

Reuse the continuous squared aligned error and validity mask returned by the stock `PAELoss.calculate_label()`. The true target is continuous, not the discretized bin index. Detach the true target. Use the existing bin-centre function used for expected PAE at inference. Cap the true error at the centre of the final bin, not the outer edge. Compute the probability/expectation and centring in adequate precision (at least fp32).

The valid-entry domain V is the **intersection of the original PAE validity masks across all eight siblings**, with valid frame for token i (including all frame atoms resolved) and resolved representative atom for token j, all within the crop. Include all valid directed token pairs, including intra-chain pairs. Match the frame-row indexing used by the original PAE loss. Do not zero invalid entries and then average over them.

For each valid entry, subtract the mean over the K poses independently for predicted and true errors:

```
pred_c = pred - pred.mean(dim=0, keepdim=True)
true_c = true - true.mean(dim=0, keepdim=True)
centred_pae = ((pred_c - true_c) ** 2)[:, V].mean()
total = standard_pae + lambda * centred_pae
```

No extra normalization, standardization, epsilon, clipping, weighting, or d0 in this loss. The only cap is the specified true-error cap. If a group has no valid entries, refuse/count it. Both losses act on the same spatial crop; the new loss additionally requires common validity across poses. Centring must not detach the predicted mean. The units of the new loss are Å².

Equivalently, the centred loss is the mean squared discrepancy in every pairwise difference between sibling errors, up to the exact factor 1/K² for unordered sibling pairs. A per-entry constant shared by all poses cancels. A pose-independent head cannot fit nonzero relative target variation.

## 5. Training mechanics and hyperparameters

| Setting | Value |
|---|---|
| Confidence head | Stock shipped weights, independently initialized for each arm |
| Trainable parameters | Existing confidence head only |
| K siblings retained in one graph | 8 |
| Training crop | 256 nearest tokens, ab/ag anchor eligibility |
| Standard PAE coefficient | 1 |
| Centred PAE coefficient | 0, 1, or measured median gradient parity |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Warmup | Linear, 20 optimizer steps |
| LR after warmup | Constant; no decay initially |
| Activation checkpointing | Enabled; reuse stock blocks-per-ckpt=1 first |
| Epochs | 20 per arm |
| Checkpoints | Save every epoch |
| Evaluation | Uncropped training candidate pool, epochs 0, 5, 10, 20 |

Keep all 8 forward graphs for a blueprint live until both losses are computed and backpropagated. Do not accumulate individual pose gradients before computing the shared mean or substitute an approximate/two-pass objective. Use activation checkpointing to reduce memory. If K=8 cannot fit with the specified crop and checkpointing, stop and report, rather than silently reducing K.

Gradient accumulation across different blueprints is allowed; release a blueprint's graph after backward. Effective batch size was not finalized: suggested starting point is 8 blueprints (64 poses) per optimizer step, subject to the existing distributed trainer and GPU setup. Record the actual choice and use it identically for the parity probe and all three arms. Normalize across actual contributing blueprints, including a partial final batch; in distributed runs correctly combine gradients across ranks before clipping. Do not accidentally divide twice or silently make skipped groups zero-weight batches.

The lambda=0 control must use identical sampling, cropping, full-crop standard PAE, initialization, optimizer, batch size, warmup, epoch count and checkpoint/evaluation protocol. Match blueprint order, crop draws and sibling indices across arms as far as practical, with recorded RNG seeds. No changes other than lambda. Retain the ability to measure centred PAE for the control without letting it contribute gradient. No old ranking losses, added pose features, or new regularizers.

## 6. Correctness and resource checks (before training; no optimizer updates)

Run the following against the actual implementation. Label all reported values as measured in this run; distinguish synthetic checks from shipped-weight/cache measurements.

1. **Constant-offset invariance:** centred PAE is zero if predicted equals true plus any per-entry constant. Use exactly representable synthetic values for an exact-zero check; otherwise allow only floating-point roundoff.
2. **Gradient invariant:** gradient w.r.t. predicted expected PAE sums to zero across the K poses for every valid entry (within numerical tolerance); invalid entries receive zero direct gradient.
3. **Shipped-weight signal:** measure the nonzero centred PAE loss on real sibling groups.
4. **Shuffle test:** permute whole true tables among sibling poses; measure the original and shuffled losses (only use common-valid entries; choose a group with nondegenerate signal).
5. **Target signal:** for real blueprint(s), report the valid fraction (state denominator, preferably cropped N²), mean across-pose SD of predicted and true PAE over valid entries, their ratio, and Pearson correlation of centred predictions and targets. Report undefined correlations explicitly.
6. **Mask and crop:** verify both losses cover all valid cropped pairs as specified, not only cross-chain pairs; two eligible crop draws can produce different crops, all 8 siblings share identical indices within a visit, anchors satisfy ab/ag rule, and remapped features/frames are valid. Check no-label/no-anchor/incomplete-molecule cases.
7. **Memory/time:** measure one full K=8 cropped forward/backward with checkpointing, peak allocated and reserved GPU memory and wall time; synchronize CUDA for timing. Include actual device and crop token count. No optimizer step.
8. **Starting score and parameters:** verify no architecture/parameter changes; reproduce stored shipped scores on uncropped cached poses with the existing evaluator and score convention. No d0 is part of the new loss; leave the evaluator's existing normalization untouched.
9. **Regression control:** lambda=0 equals the standard full-crop PAE objective and its gradients on the same inputs; disabled mode preserves existing trainer behavior.

Also run static/import checks and small synthetic tests. Save the real-data check output, refuse on essential failures, and don't mistake synthetic success for shipped-weight or GPU validation.

## 7. Full-epoch gradient parity probe (first GPU experiment)

Before any real fine-tuning, freeze the shipped initial weights and run **one entire epoch over the same 80% training blueprints** with the intended K=8 shared crops, stochastic training forward mode, batch accumulation, checkpointing and precision.

For every intended optimizer batch t, compute both unweighted parameter gradients on the **same forward graphs and identical samples/crops**, with respect to the same trainable confidence-head parameters:

```
g_std[t] = grad(standard_pae_batch, theta)
g_ctr[t] = grad(centred_pae_batch, theta)
parity[t] = norm(g_std[t]) / norm(g_ctr[t])
```

Measure the norm of each **accumulated batch gradient**, not the mean of per-pose or per-blueprint norms. Aggregate gradient contributions across ranks first if distributed, using the same reduction and scaling as the actual optimizer batch. Account for cancellation across poses. Use unscaled gradients, before gradient clipping, and treat unused parameter gradients as zero. No optimizer/scheduler update, no weight change, no checkpoint modification, and no stale accumulated gradients. If measuring both terms requires additional backward passes, do so without changing the forward inputs/weights or retaining all blueprints simultaneously.

Report per-batch norms, cosine similarity, parity ratio and coverage in a CSV; summarize medians, quartiles, extrema, nonfinite/zero-norm counts, and peak memory/time. Compute **lambda_parity = median of the finite ratios for batches with positive gradient norms**. Record exactly how many batches contributed; do not silently omit zero/nonfinite gradients or add an epsilon to force a ratio. If invalid ratios are widespread or parity is undefined, stop and report the issue.

Use this measured median unchanged as the third arm's fixed lambda (full precision in the run metadata). Do not tune it after seeing DockQ, change it online, or use a per-batch adaptive weight. If it coincides with 1, report that fact rather than pretending the experiments are distinct.

## 8. Training-set evaluation

Evaluate only the training split for now. Save each epoch's checkpoint, but run the expensive uncropped selection evaluation only at epochs **0, 5, 10 and 20**. Epoch 0 is the common shipped baseline; compute/verify it once and reuse it for all three arms where identical.

Use the exact same fixed, uncropped cached candidate structures and ground-truth DockQ records for every arm/checkpoint. Do not refold or change the selection score. Use existing chain-pair ipTM ranking and per-pose evaluation mapping as in the current benchmark evaluator; these are evaluation-only details and never define the loss or crop. Retain the existing evaluation unit (scored interface), aggregate consistently across interfaces and complexes, and record denominators. Resolve ties deterministically and match candidate identities across checkpoints.

Report two selection settings using the same confidence-head forward outputs (do not rescore the structures twice):

- **Within seed:** one trunk seed × all 30 diffusion poses. For each complex and each evaluated scored interface, independently choose the highest-ipTM pose for each seed. Compute the metrics per seed, average over seeds and interfaces within complex, then average across complexes. This avoids selecting an arbitrary seed or over-weighting complexes with more seeds. This is the principal scientific diagnostic: a fixed trunk isolates sibling discrimination.
- **Overall:** all seeds × all available poses in the fixed pool. Choose highest ipTM across all candidates for each scored interface, then aggregate consistently across complexes.

For both settings report:
- Fraction of selected poses with DockQ > 0.23 (strict threshold as requested; document if historical evaluator uses >=, and report consistently).
- Mean DockQ of selected poses.
- Oracle mean DockQ (maximum actual DockQ over the identical candidate pool).
- Mean oracle-minus-selected DockQ regret.

Also report within-seed Spearman(ipTM, DockQ), with explicit counts of constant-score or constant-DockQ groups where correlation is undefined. Keep per-seed/per-complex data to enable paired comparisons across arms. Log training standard and centred PAE losses, centred correlation and predicted/true SD directly from cropped training forwards, without additional expensive evaluations.

Report absolute and paired changes against shipped at each checkpoint, and **lambda=1 and lambda=parity versus lambda=0** on identical examples. The lambda=0 control is essential: a gain over shipped alone does not identify the benefit of the new loss.

## 9. Deliverables and stopping rule

- Source changes and focused tests (prefer a small reusable loss/crop module and existing trainer/evaluator integration; avoid unrelated refactors).
- Actual cache/sibling preflight counts, correctness results, and K=8 memory/time measurements.
- Full-epoch gradient parity CSV and summary, including the measured lambda_parity.
- Reproducible split manifest, fixed evaluation pool, three launch commands, run IDs/configs and checkpoint paths.
- Training curves and a paired results table at epochs 0, 5, 10 and 20 for both selection settings, all three arms.
- State any blockers, departures from the plan, exclusions, and incomplete measurements.

**After these three runs, stop and present the results to the user for approval.** Do not run held-out evaluation or the rest of five-fold cross-validation yet. If training-set mean selected DockQ and acceptable fraction fail to improve by epoch 20, diagnose the learning/optimization/selection issue rather than spending more compute on validation. If the new loss improves on the lambda=0 control, later validation can be performed on the saved per-epoch checkpoints without retraining. The eventual complex-level five-fold experiment and optional 20-blueprint centred-only overfit test are deferred, not part of this launch.


## 10. Implementation handoff: grouped K=8 path (latest clarification)

**Proceed with the grouped K=8 training path.** The user explicitly wants all eight sibling forward graphs retained simultaneously, followed by one backward pass on the combined standard PAE and centred PAE objective. Do not introduce a separate no-grad scoring forward pass or a two-pass ranking-style implementation.

- Reuse the existing activation checkpointing and crop-pool machinery. One blueprint visit draws eight distinct siblings and one shared 256-token crop. Run each sibling through the confidence head once (either batched if supported and efficient, or eight sequential forwards retaining their graphs). Stack their expected PAE predictions, or compute the expectations from stacked logits of shape [8, N, N, 64]. Use the same outputs for standard PAE and centred PAE.
- Backpropagate the combined loss once per blueprint, then release all eight graphs. Only parameter gradients persist across blueprints. Do not retain all effective-batch activations simultaneously.
- Start with **eight blueprints per optimizer step globally (64 poses)**, superseding the tentative batch-size discussion in section 5. With two GPUs, accumulate four blueprints per GPU, one eight-pose group at a time. Average over actual contributing blueprints globally, including any partial final batch. Keep the group intact on one GPU. Synchronize/reduce accumulated gradients before clipping and stepping; avoid unintended per-blueprint reductions or double normalization. Record the actual implementation and batch coverage.
- Activation checkpointing may recompute intermediate activations during backward; that is expected and is not a separate scoring pass. Use a checkpointing mode compatible with the existing autograd.grad probe.
- For the full-epoch parity probe, compute the two unweighted gradients from the same forward graphs using torch.autograd.grad (retain the graph for the first gradient, release it after the second). Accumulate each term's parameter gradients separately across blueprints and GPUs with identical normalization. Measure norms and cosine after cross-GPU reduction and before clipping, not before accumulation. Do not update weights, run the optimizer or advance the scheduler during this probe.
- Use the same batch composition, crop and sampling protocol for all three arms (lambda=0, 1, and the measured median parity ratio). Run the essential checks, measure actual K=8 peak GPU memory and time, complete the parity probe, and prioritize launching the three experiments. If eight simultaneous graphs do not fit, stop and report the measured blocker rather than silently reducing K or introducing extra scoring forwards.

The reported server-side cache preflight supports 459 structures x 15 blueprints with 30 distinct poses per blueprint; the implementing agent reports passing synthetic loss checks and crop-pool agreement. These are agent-reported results, not independently verified here. The remaining work is grouped trainer integration and real-data/resource checks. Keep the existing single-pose training path intact for other experiments.

Do not build validation infrastructure or run held-out evaluations yet. Finish the three agreed training runs and training-set evaluations, report results, then stop for user approval.


## 11. Independent review of grouped implementation at 67df9bbf (pre-launch)

Reviewed the committed source statically; no GPU execution or server-side cache verification was performed by the reviewer.

**Normalization approved; do not change it.** In the pinned commit, `phase_k_train.py:7605` adds lambda times the centred loss to the standard mean loss, then line 7740 multiplies the combined objective by nb. Line 7949 divides by the global pose count. The centred loss itself is a mean over [K, n_valid] (`centred_pae.py:118`). With K=8 and eight blueprints per step, the resulting weight is 8/64 per blueprint, exactly as intended. The probe also scales its separate centred term by nb (line 7746), then divides by the same step denominator (line 8626). No extra multiplication is needed. The capture hook returns the original label tensors unchanged (lines 2928–2934), refuses missing captures (7570–7582), and clears the capture after consumption (7624–7628). No objection to K=8 on statistical grounds; keep the objective as specified.

**Check the following before launching the full runs:**

1. **Multi-GPU pose-count guard and accounting (potential blocker).** In `phase_k_train.py:7211–7230`, the group sampling gathers K poses and their label rows. But lines 7251–7254 then compare the post-gather n_pose with a.nsample and abort for world > 1 on disagreement. If the launch uses --nsample 30 and --group-k 8, the guard will reject it. Check the actual CLI/configuration and ensure the available pool of 30 and processed group size of 8 are distinguished consistently. Inspect all optimizer-step budgeting, global/local pose counts, epoch coverage, distributed shard alignment, and partial-window normalization. Do not simply delete the guard or change --nsample to 8 if that would truncate the pool to eight fixed poses or compromise random sampling from all 30. Verify eight distinct complexes/blueprints and 64 processed poses per full global optimizer batch as agreed.
2. **Distributed parity smoke test.** The cross-rank branch has not yet been exercised according to the implementing agent. The code at lines 8608–8685 computes separate gradients from the same forward graph and sums flattened gradients before taking norms; that is the correct mathematical ordering. Run a short two-rank test using the actual launch backend, verify matching collective participation, no optimizer/scheduler updates, finite norms and ratios, and correct global coverage. Compare against a serial reference using identical inputs/forward randomness where feasible. Note that the CSV groups field at line 8663 is currently a local count; report global counts explicitly (or label it rank-local). Check final partial-window behavior in the probe as well as training. Do not spend hours on a new test harness if a short real distributed smoke test can settle this.
3. **Shared-label assumption.** The batched path selects the first label for the whole group (line 7362). The preceding comment cites historical verification of representative-atom coordinate equality. Verify on the current 30-pose cache that **both representative-atom and frame-atom coordinates, their resolution masks, and the frame/token mapping** are invariant across the grouped labels, not just the representative coordinates. If not invariant, use each pose's correct target and the intersection of its true validity masks without adding a second model forward. Verify against independently computed per-pose labels on a real group.

These are targeted checks, not a request for more experimental arms or a redesign. The normalization and K=8 decisions are settled. Once the above checks and the agreed essential preflight pass, prioritize the full-epoch parity probe and three training arms (lambda=0, 1, and median parity), with no validation or cross-validation until user approval. Report any hard blocker rather than silently changing the experiment.
