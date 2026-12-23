# Every training run on the scoring stage — the full record

Companion to `docs/model_x_brief.md`. Same vocabulary, same reader. The brief states the goal, the
variance split, the selector ablation, the separately trained ranker, the label defect, the trim
rule and its leak; **none of that is repeated here.** This file is the one piece the brief does not
cover: the training runs themselves, what each one trained on, what each one was measured on, and
what came of it.

Written 2026-12-04. Nothing is running: the last training pass of any kind finished 2026-11-23, and
the one process that has written since is a small auxiliary model described at the end, which is not
the scoring stage.

---

## Bottom line

**Nothing has beaten its control.** Across 120 distinct training arms — 349 run directories with a
recorded argument set, 210 of which completed at least one pass over their data — not one arm has a
held-out gain in the quantity the project is trying to move (the quality of the single candidate the
scoring stage puts first) that clears its own paired error bar against a matched control. The
largest held-out gain ever recorded is **+0.0164 quality at pass 16 of arm #68** (the lineage
`fshpzx -> 7mo52r -> ggd8uv -> qkicr2`, trimmed to the 256-position pool, carrying the
centred-squared-difference ranking term), measured on 139 held-out scored pairs at t = +1.95 against
a bar of 1.977 — a near miss at a single favourable pass, and that arm has **no clean control**,
because the only candidate control differs from it in a second setting as well. The one matched
control pair that did come out favourably (#64 against #63: identical recipe, one carrying pair
dropout and a start-weight anchor) was favourable at passes 5 and 10 and then decayed to
indistinguishable by pass 15 and stayed there through pass 50 — and the record of that result was
never updated with the later passes. Against this, the *only* cell in the whole record that reaches
significance on the single-pick quality metric does so **in the wrong direction**: arm #118 at pass
12, −0.0178 at t = −2.25. Two things do reproduce: short-list quality (best of the first five
candidates) and the rank at which the first acceptable candidate appears both improve reliably and
significantly for arm #68, and the in-sample fit is very large for small example sets. Neither has
ever converted into the single pick on held-out examples. The project's own measured verdict on why
is that the held-out evaluation pool has essentially no power: at 139 scored pairs the paired
standard error is about 0.006, anything under 0.012 is unresolvable, and detecting an effect the
size of what the arms produce at 80% power would need roughly 6,500 scored pairs.

---

## How to read the table

**One row per arm, not per run.** Where a run was resumed, every segment is listed in order in the
lineage column and the row describes the arm as a whole; the pass counts are the furthest pass any
segment reached. 120 arms cover the 210 runs that trained. The remaining 139 argument records belong
to launches that never completed a pass (startup refusals, memory failures, immediate signals) and to
21 **measurement-only passes** that read a stored state, computed a loss and wrote no new weights —
those are not training runs and are excluded from the 120.

**Never name an arm by a bare id in prose.** The table's `#` is the handle used in the narrative.

**The two sets.** There are two generation runs, with separate index files and separate stored
material:

| | training set | evaluation set |
|---|---|---|
| blueprint-id base | 500000 | 400000 |
| blueprints per example | 1 or 10 or 15, depending on the set (see codes) | 30 |
| candidates per blueprint | 5 | 5 |
| used for | every gradient step in this report | every held-out number in this report |

A number measured on the training set and a number measured on the evaluation set are different
measurements and are given in **separate columns**. Where an arm has both, read the gap: it is
usually the most informative thing about the arm.

**Training-set codes** (examples, and how deep the blueprints go):

| code | examples | depth | notes |
|---|---|---|---|
| `EARLY501` | 501 | 10 blueprints x 5 | the first set used; superseded |
| `O30` | 30 | 10 x 5 | the deliberate overfit set |
| `F488` / `F487` | 488 / 487 | 10 x 5 | the first full set; 487 excludes one example |
| `W368` | 368 | 10 x 5 | the 368 of `F488` with a winnable candidate in the pool |
| `H180` | 180 | 15 x 5 | the "hard" set; 280 scored pairs, enriched for near-misses |
| `H180+` | 180 | 15 x 5 | `H180` plus 65 easy scored pairs on the same examples (345 pairs) |
| `HD97` | 97 | mixed | a harder subset; depth not recorded in the argument file |
| `E853` / `FS853` | 853 listed | 412 at 1 blueprint, 434 at 15 (recorded per run) | the current full set; runs report 846 or 842 after a skip list |
| `L9` | 9 | 10 x 5 | the nine largest examples; memory probes only |
| `S1` | 1 | — | a single example, 200 passes |

**Evaluation-set codes.** `V…` is held out; `T…`/`O…`/`TF…`/`TH…` is the training set scored on
itself:

| code | what it is | scored pairs | blueprints |
|---|---|---|---|
| `V141` | the held-out pool as scored by most recent arms | 141 | 30 |
| `V139` | the same pool with 2 pairs dropped: one example shares a similarity cluster with a training example | 139 | 30 |
| `V92` | the earlier held-out pool | 92 | 30 |
| `V49` | a 49-pair subset used once | 49 | 30 |
| `V18` | an 18-pair held-out pool used by the `O30` era | 18 | 30 (once 100) |
| `O77` | **the `O30` training examples, scored on themselves** | 77 | 10 |
| `T280` / `T345` | **`H180` / `H180+` scored on themselves** | 280 / 345 | 15 |
| `T738` | **`W368` scored on itself** | 738 | 10 (once 1) |
| `T975` | **`F488` scored on itself** | 975 | 10 |
| `TF1688` | **`E853` scored on itself** | 1688 | 15 |
| `TH21` / `TH130` / `TH155` / `TH4` | **`HD97` scored on itself** at 1 or 15 blueprints | 21 / 130 / 155 / 4 | 1 or 15 |
| `UNNAMED` | **the pool is not recorded** anywhere readable: not in the argument file, not in the result file | 92 | 100 |

**`V141` and `V92` are not comparable, and neither is comparable to `V18`**: different pools,
different best-in-pool ceilings. Nor are two numbers at different blueprint depths comparable — 30
blueprints give 150 candidates to choose among and 10 give 50. The table states the depth in every
cell for exactly this reason.

Throughout, **the incumbent** means the frozen stage as shipped — the base score it already emits,
used as the selector, with nothing trained. It is the thing every arm has to beat.

**The result columns** give the arm's selected-candidate mean quality **minus the incumbent's**, on
the identical scored pairs and the identical candidates, with the incumbent recomputed from that
run's own stored rows rather than taken from a constant (a hard-coded incumbent has been a defect in
this project before). Two figures per cell: the **best pass** and the **last pass**. *The best-pass
figure is a maximum over up to 27 passes and is therefore biased upward* — it is given because it is
what a reader would otherwise reconstruct, and the last-pass figure beside it is the honest one.

**Significance bars, measured rather than assumed.** On the untrimmed held-out pool the paired
standard error is 0.0048 at 92 pairs and about 0.006 at 139, so the two-sided 95% bar is about
+0.009 to +0.012. On a *trimmed* comparison the per-pair spread is about 2.7x wider and the bar is
about +0.025. A trimmed delta read against an untrimmed bar overstates its significance by roughly
three times; that mistake was made once in this project and is corrected in the record.

**Trim.** Trimming restricts an example to a subset of positions before scoring. The two trim
columns are deliberately separate: several arms trained trimmed and were evaluated whole, which is not
one measurement but two. Every trim rule used in training reads the true answer in some way, so
every trimmed arm carries the leak the brief describes; untrimmed arms do not. **Every selection
number in the table was measured on whole, untrimmed examples** — the one arm configured to be
evaluated on its own trim, #54, died in its first pass and produced nothing.

## The losses, so the forms can be told apart

Six loss ingredients appear in the record. The table's `loss` column names which were on.

**1. The raw-table term — present in all but 17 of the 210 training runs.** Cross-entropy of the
scoring stage's predicted per-position-pair error distribution against the true error, masked to the
position pairs that span the scored pair of parts. This is the only term with a gradient in a
majority of arms. Its target is the **true per-position-pair error**, not quality and not the score
read from the true table.

**2. The other three stage terms** — a per-position confidence, a per-position-pair distance error,
and a resolved flag. These were on for the 16 earliest runs only (`all four stage terms` in the
table) and have been stubbed out ever since. No arm after 2026-10-19 trains them.

**3. The within-blueprint centred-squared-difference form** (`centred squared difference` in the
table; 54 training runs). For one scored pair's candidates,

    L = (1/P) * sum_i [ (s_i - mean_s) - (g_i - mean_g) ]^2

where `s_i` is the stage's score for candidate `i`, `g_i` is the **score read from the true table**
for the same candidate, and both means are taken over that scored pair's whole group of candidates —
every candidate of every blueprint of that pair, so 75 on a 15-blueprint example and 5 on a
single-blueprint one. Subtracting each group's own mean removes the across-example signal the stage
already has, leaving only the within-example ordering that selection reads. Its gradient
coefficients **sum to exactly zero by construction**, so the term cannot move a group's level; its
weight must therefore be set from gradient norms and not from loss values. Weights actually used:
15.05, 16.61, 25, 50, 59, 75, 100, 200, 250, 300.

  *A variant exists and was never used in a training arm:* the same regression with **quality** as
  the target instead of the score read from the true table. The target enters the loss as a plain
  per-candidate dictionary and the arithmetic is identical, so this is a choice of which table to
  read. It was added on 2026-12-04 and no arm has run with it.

**4. The z-scored classification form** (`z-scored classification`; 16 runs, 2 arms with any passes).
For one group of candidates: z-score the scores using the group's own mean and standard deviation
**as detached constants**, take a softmax over the group with no temperature, and minimise
`-log(sum of the softmax mass on the acceptable candidates)`. A candidate is acceptable when its
**quality** is at or above 0.23. The target is therefore **quality, thresholded** — not the score
read from the true table. The normalisation is held constant deliberately: it exists to put groups
on a comparable scale, not to be optimised. Groups where every candidate is acceptable, or none is,
or the spread is exactly zero, are skipped and counted.

**5. Deleted pairwise forms** (`pairwise softplus`, `pairwise linear`, `expected-rank`; 80 runs, all
before 2026-10-29). Pairwise margin losses over candidate pairs, with a scale set from the median
score gap over the data. All six such forms were deleted from the code at the owner's direction, and
with them nine settings that only served them. Two consequences for reading the old rows: the form a
run names can no longer be run, and the default of the deleted pair-family setting **excluded
within-blueprint comparisons** from the pairwise forms, so those arms were mostly learning to order
candidates across blueprints rather than siblings. Worse, the record states that the pairwise
softplus form was later shown to lower its own loss by **margin collapse** rather than by ordering —
so a falling loss in those arms is not evidence of ordering.

**6. Per-pair weighting of the raw-table term** (22 runs). Each position pair's cross-entropy is
multiplied by a weight derived from the pair's true error, either `w = 1/(1 + e^2/d0^2)` from the
**true** error alone, or `w = max(true, predicted)` with the predicted value detached. The reduction
stays a plain mean over masked pairs. Motivation, measured: on the held-out pool 64.2% of an
unacceptable candidate's pairs sit in the farthest bin and 98.6% beyond 8 distance units, so
"everything is far apart" is most of the unweighted objective and is cheap to fit; the weight cuts
that mass to about 10%.

### The 0.23 split and the balancing setting — a standing rule the record does not match

The project has a standing rule that the acceptability split at 0.23 and the class balancing are on
for every arm, because an empty default once changed the objective silently. **The record does not
bear that out.** Of the 210 runs that trained at least one pass:

| setting | recorded on | recorded off | the setting does not exist in the record |
|---|---|---|---|
| 0.23 split (diagnostic only; takes no gradient) | 74 | 6 | 130 |
| class balancing of the raw-table term (changes the gradient) | 33 | 45 | 132 |
| class balancing of the ranking term | 0 | 80 | 130 |

Two things follow. The split is a **diagnostic** — it reports the loss separately for all-acceptable
and all-unacceptable candidate groups and takes no gradient — so its absence changes no objective,
only what can be read off a log; the arm the project considers its best (#68) predates the flag, so
the per-group figure every other arm is read on cannot be drawn for it at all. The balancing *does*
change the gradient: with it on, each group's acceptable candidates carry half that group's loss, so
in a 2-of-75 group a good candidate gets 36x the weight it gets under a plain mean. It was on for 33
runs — the `HD97` and `FS853` families — and off or absent everywhere else, including every arm whose
held-out number is quoted anywhere in the project's records. **The ranking term's own balancing has
never been on in any arm.**

---

## The table: all 120 arms

Wide; scroll it. Read it with the legend above.

| # | lineage (run ids, in order) | what trained | training set | trimmed in training | loss | rate | passes ran / asked, how it ended | evaluated on | trimmed in evaluation | held-out result | training-set result | matched control | known exposure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `9mfb4y` | 248 tensors, 19.8M | **EARLY501** | no | all four stage terms | 0.001 | 3 / 5, error exit | UNNAMED: 92 scored pairs, 100 blueprints x 5 candidates, NOT RECORDED | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 52 of 501 examples carry the pair-mapping disagreement; no trim leak |
| 2 | `amucyf` | 248 tensors, 19.8M | **EARLY501** | yes - true-answer window, +10 units | all four stage terms | 0.005 | 2 / 15, error exit | UNNAMED: 92 scored pairs, 100 blueprints x 5 candidates, NOT RECORDED | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 52 of 501 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 3 | `425fct` | 248 tensors, 19.8M | **EARLY501** | yes - true-answer window, +10 units | all four stage terms | 0.001 | 6 / 15, error exit | UNNAMED: 92 scored pairs, 100 blueprints x 5 candidates, NOT RECORDED | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 52 of 501 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 4 | `n3s8gb` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | all four stage terms | 0.005 | 25 / 30, error exit | O77: 77 scored pairs, 10 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 5 | `pykssn -> x3888d -> tgfiqx -> 89uwjx -> owdyyp -> hhzddi -> jy6sah -> uqtnbn` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | all four stage terms | 0.005 then 0.01 | 140 / 200, earlystop; + error exit; + error exit,earlystop;stopped by signal + error exit,earlystop | O77: 77 scored pairs, 10 blueprints x 5 candidates, TRAINING SET; V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 -0.0355 at pass  (last -0.0355 at pass ); incumbent 0.5831 | NOT MEASURED | none. Its own evaluation pool WAS its training examples; the held-out number was taken later from one stored state | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 6 | `dapghi` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.005 | 7 / 30, error exit | O77: 77 scored pairs, 10 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 7 | `x5a4uj` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | all four stage terms | 0.01 | 3 / 30, error exit | O77: 77 scored pairs, 10 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 8 | `krah8z` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.005 | 29 / 100, earlystop | O77: 77 scored pairs, 10 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 9 | `q7nyu6` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.1 | 1 / 60, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 10 | `e4tvxe -> f8rqck` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.1 | 10 / 50, error exit | V18: 18 scored pairs, 100 blueprints x 5 candidates, held out | no - whole examples | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 11 | `335psh -> 2u8tf4` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 146 / 200, error exit | V18: 18 scored pairs, 100 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0375 at pass 133 (last -0.0375 at pass 133); incumbent 0.2626 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 12 | `x3k2m4 -> jhgfxy -> 2w5to5 -> 6sru9u -> 92pa3m -> ocqtyt -> p5yoza -> xsy8a2` | 248 tensors, 19.8M | **F488** | yes - true-answer window, +10 units | raw table | 0.01 | 37 / 50, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out; T975: 975 scored pairs, 10 blueprints x 5 candidates, TRAINING SET; V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0568 at pass 26 (last +0.0568 at pass 26); incumbent 0.2909 | T975 +0.0012 at pass  (last +0.0012 at pass ); incumbent 0.4202 | none | 52 of 488 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 13 | `ggfhj5 -> zcuiab` | 3 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 22 / 150, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0190 at pass 2 (last -0.0089 at pass 11); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 14 | `mdv9x7` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 30 / 30, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0005 at pass 23 (last -0.0593 at pass 30); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 15 | `m8rote` | 298 tensors, 0.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 3 / 30, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0330 at pass 3 (last +0.0330 at pass 3); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 16 | `eewbr5` | 298 tensors, 0.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 30 / 30, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0429 at pass 27 (last +0.0105 at pass 30); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 17 | `jjvdhk` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 1 / 100, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0222 at pass 1 (last -0.0222 at pass 1); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 18 | `wd656y` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 1 / 100, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 19 | `xtq4vh` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 1 / 100, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0127 at pass 1 (last -0.0127 at pass 1); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 20 | `8eiek8` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 50 / 50, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0337 at pass 10 (last +0.0004 at pass 50); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 21 | `4x8t44` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 50 / 50, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0043 at pass 15 (last -0.0321 at pass 50); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 22 | `wpg274` | 248 tensors, 19.8M | **O30** | yes - true-answer window, +10 units | raw table | 0.01 | 50 / 50, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0020 at pass 16 (last -0.1293 at pass 50); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 23 | `zbbci6` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table + ranking term, form NOT RECORDED, weight 50.0 | 0.01 | 16 / 50, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0049 at pass 4 (last -0.0064 at pass 16); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 24 | `ntwjfp` | 5 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table + ranking term, form NOT RECORDED, weight 250.0 | 0.01 | 19 / 50, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0317 at pass 11 (last +0.0128 at pass 18); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 25 | `4y3ve6` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 20 / 50, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0199 at pass 15 (last +0.0180 at pass 20); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 26 | `64trgt` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table + pairwise softplus, weight 2.0 | 0.01 | 30 / 30, ran to the asked length | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0003 at pass 3 (last -0.0020 at pass 30); incumbent 0.5831 | NOT MEASURED | none | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 27 | `h7msge` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 43 / 50, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0162 at pass 2 (last +0.0077 at pass 42); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 28 | `ctij23` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + expected-rank, weight 1.0 | 0.01 | 14 / 50, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0079 at pass 4 (last -0.0129 at pass 13); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 29 | `zfahpb -> zfahp2` | 8 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 10 / 50, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0162 at pass 8 (last -0.0166 at pass 10); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 30 | `2g65a6` | 12 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 1 / 50, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 31 | `24u34d -> 24u342` | 12 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 50 / 50, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0141 at pass 28 (last -0.0119 at pass 50); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 32 | `nzqhdf` | 100 tensors, 5.3M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 6 / 50, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0094 at pass 3 (last -0.1131 at pass 6); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 33 | `zg5fnw` | 12 tensors, 0.0M | **F487** | yes - true-answer window, +10 units | raw table + pairwise softplus, weight 1.0 | 0.01 | 7 / 12, stopped by signal + error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0047 at pass 5 (last +0.0017 at pass 7); incumbent 0.5831 | NOT MEASURED | none | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 34 | `hronsr` | 12 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 15 / 25, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0133 at pass 10 (last +0.0115 at pass 15); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 35 | `bjwcm5` | 12 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 15 / 15, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0033 at pass 5 (last -0.0064 at pass 15); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 36 | `6v6bbf` | 12 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 15 / 15, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0088 at pass 1 (last -0.0271 at pass 15); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 37 | `xmz9ge` | 17 tensors, 0.8M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 9 / 50, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0125 at pass 3 (last -0.0603 at pass 9); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 38 | `oe6sru` | 17 tensors, 0.8M | **O30** | yes - true-answer window, +10 units | raw table + pairwise softplus, weight 5.347 | 0.01 | 15 / 25, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0120 at pass 4 (last -0.0197 at pass 15); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 39 | `aup7ku` | 15 tensors, 0.1M | **O30** | yes - true-answer window, +10 units | raw table + pairwise softplus, weight 7.854 | 0.01 | 1 / 15, error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 -0.0160 at pass 1 (last -0.0160 at pass 1); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 40 | `8fkrsu` | 8 tensors, 0.0M | **F487** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 8 / 15, stopped by signal + error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 -0.0044 at pass 2 (last -0.0060 at pass 8); incumbent 0.5831 | NOT MEASURED | none | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 41 | `ykhvzs` | 12 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table + pairwise softplus, weight 1.0 | 0.01 | 15 / 15, ran to the asked length | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0005 at pass 11 (last -0.0155 at pass 15); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 42 | `x5frz6` | 2 tensors, 0.0M | **O30** | yes - true-answer window, +10 units | raw table OFF (ranking only) + pairwise softplus, weight 1.0 | 0.01 | 12 / 20, stopped by signal + error exit | V18: 18 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V18 +0.0204 at pass 10 (last +0.0122 at pass 12); incumbent 0.2909 | NOT MEASURED | none recorded | 10 of 30 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 43 | `j583i8 -> uhyypy -> ip8ga4` | 2 tensors, 0.0M | **F487** | yes - true-answer window, +10 units | raw table | 0.01 | 20 / 20, error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0073 at pass 20 (last +0.0073 at pass 20); incumbent 0.5831 | NOT MEASURED | #44 (bit-identical starting state; capacity the only difference) | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 44 | `dntxmn` | 8 tensors, 0.0M | **F487** | yes - true-answer window, +10 units | raw table | 0.01 | 20 / 20, ran to the asked length | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0043 at pass 19 (last +0.0029 at pass 20); incumbent 0.5831 | NOT MEASURED | #43 | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 45 | `ij24wr -> tv6hue` | 254 tensors, 19.8M | **F487** | yes - true-answer window, +10 units | raw table | 0.01 | 20 / 20, error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 -0.0015 at pass 18 (last -0.0083 at pass 20); incumbent 0.5831 | NOT MEASURED | #44 (one setting apart) | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 46 | `jer222` | 254 tensors, 19.8M | **F487** | yes - true-answer window, +10 units | raw table | 0.01 | 8 / 20, error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0077 at pass 2 (last +0.0031 at pass 7); incumbent 0.5831 | NOT MEASURED | #45 (stronger anchor) | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 47 | `fawgtu -> j9pspo -> tvden2 -> j8axco -> 45q96x` | 254 tensors, 19.8M | **F487** | yes - true-answer window, +10 units | raw table | 0.01 then 0.0001 | 60 / 60, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none | 52 of 487 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 48 | `nskyne -> d32kqp -> t35ub6 -> 2gxc9u` | 258 tensors, 19.8M | **W368** | yes - true-answer window, +10 units | raw table | 0.01 | 70 / 80, stopped by signal + error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none | 52 of 368 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 49 | `gu3kh7` | 258 tensors, 19.8M | **W368** | yes - true-answer window, +10 units | raw table + centred squared difference, weight 75.0 | 0.01 | 1 / 60, stopped by signal + error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 368 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 50 | `o2qczq -> t4jtjr -> s6szr8` | 258 tensors, 19.8M | **W368** | yes - true-answer window, +10 units | raw table + centred squared difference, weight 75.0 | 0.01 | 32 / 60, stopped by signal + error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0051 at pass 10 (last -0.0067 at pass 25); incumbent 0.5831 | NOT MEASURED | #53 (same loss, untrimmed) | 52 of 368 examples carry the pair-mapping disagreement; TRIM LEAK (window cut from the true answer) |
| 51 | `m46jdy` | 258 tensors, 19.8M | **L9** | no | raw table + centred squared difference, weight 75.0 | 0.01 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 3 of 9 examples carry the pair-mapping disagreement; no trim leak |
| 52 | `irc8pz` | 258 tensors, 19.8M | **L9** | no | raw table + centred squared difference, weight 75.0 | 0.01 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 3 of 9 examples carry the pair-mapping disagreement; no trim leak |
| 53 | `erb7nd -> mieumn -> jb5veo -> fnegj8 -> kz536p` | 258 tensors, 19.8M | **W368** | no | raw table + centred squared difference, weight 75.0 | 0.01 then 0.001 | 28 / 60, error exit;stopped by signal + error exit | V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0059 at pass 4 (last +0.0051 at pass 9); incumbent 0.5831 | NOT MEASURED | #50 (same loss, trimmed) | 52 of 368 examples carry the pair-mapping disagreement; no trim leak |
| 54 | `ffj8m4` | 258 tensors, 19.8M | **W368** | yes - position mask | raw table + centred squared difference, weight 75.0 | 0.01 | 1 / 60, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 368 examples carry the pair-mapping disagreement; TRIM LEAK (true contacts forced in) |
| 55 | `egw5wq -> 57zxgz` | 258 tensors, 19.8M | **W368** | yes - position mask | raw table + centred squared difference, weight 75.0 + position dropout 0.7/0.2 | 0.01 | 40 / 60, stopped by signal + error exit | T738: 738 scored pairs, 10 blueprints x 5 candidates, TRAINING SET; V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0051 at pass 10 (last +0.0035 at pass 27); incumbent 0.5831 | T738 +0.0084 at pass 30 (last +0.0071 at pass 40); incumbent 0.5474 | #56 (other dropout rates); #53 (no augmentation) | 52 of 368 examples carry the pair-mapping disagreement; TRIM LEAK (true contacts forced in) |
| 56 | `y8pyuq -> j2mnoz` | 258 tensors, 19.8M | **W368** | yes - position mask | raw table + centred squared difference, weight 75.0 + position dropout 0.9/0.35 | 0.01 | 30 / 60, stopped by signal + error exit | T738: 738 scored pairs, 10 blueprints x 5 candidates, TRAINING SET; V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0042 at pass 10 (last -0.0022 at pass 20); incumbent 0.5831 | T738 +0.0066 at pass 20 (last +0.0066 at pass 20); incumbent 0.5474 | #55 | 52 of 368 examples carry the pair-mapping disagreement; TRIM LEAK (true contacts forced in) |
| 57 | `mqird6` | 248 tensors, 19.8M | **E853** | no | raw table + centred squared difference, weight 75.0 | 0.01 | 6 / 10, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 58 | `ddesgn -> v7nfzg -> 5dgrsu -> suz564` | 20 tensors, 1.2M | **E853** | no | raw table + centred squared difference, weight 75.0 | 0.01 | 7 / 60, error exit | V49: 49 scored pairs, 30 blueprints x 5 candidates, held out; V92: 92 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V92 +0.0010 at pass 5 (last +0.0010 at pass 5); incumbent 0.5897 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 59 | `qip9ta` | 20 tensors, 1.2M | **E853** | no | raw table + centred squared difference, weight 75.0 | 0.003 | 5 / 60, error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0056 at pass 5 (last -0.0056 at pass 5); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 60 | `3h3y37 -> peae97` | 20 tensors, 1.2M | **E853** | no | raw table + centred squared difference, weight 75.0 | 0.001 | 15 / 20, error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0056 at pass 5 (last -0.0056 at pass 5); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 61 | `73vv52` | 105 tensors, 5.4M | **E853** | no | raw table + centred squared difference, weight 75.0 | 0.001 | 1 / 20, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 62 | `87ja6a -> 9gsbdq` | 102 tensors, 5.3M | **E853** | no | raw table + centred squared difference, weight 75.0 | 0.001 | 29 / 40, error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0055 at pass 5 (last -0.0007 at pass 20); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 63 | `privsp -> axrorr -> rdi25k -> 2cax4o` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table | 0.001 | 13 / 50, error exit;stopped by signal + error exit | T738: 738 scored pairs, 1 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0038 at pass 5 (last -0.0027 at pass 10); incumbent 0.5813 | T738 +0.0020 at pass 11 (last +0.0020 at pass 11); incumbent 0.4587 | #64 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 64 | `ea9vy2 -> 7roo28 -> q6mgyc` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table | 0.001 then 0.0001 | 50 / 50, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0083 at pass 10 (last +0.0033 at pass 15); incumbent 0.5813 | NOT MEASURED | #63 (same recipe, neither added term) - the one matched pair that favoured the arm | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 65 | `yw8rtt` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table | 0.001 | 25 / 50, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0045 at pass 10 (last -0.0121 at pass 20); incumbent 0.5813 | NOT MEASURED | #68 (adds the ranking term); imperfect, 2 vs 3 examples per step | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 66 | `3ywika` | 128 tensors, 0.3M | **E853** | yes - 256-position pool | raw table | 0.001 | 1 / 50, stopped by signal + error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 67 | `yn34zs -> vdmheg -> dmekx9` | 120 tensors, 0.3M | **E853** | yes - 256-position pool | raw table | 0.001 | 31 / 50, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0062 at pass 15 (last -0.0074 at pass 20); incumbent 0.5813 | NOT MEASURED | NOT a control for #68 (low-rank; a different experiment) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 68 | `fshpzx -> 7mo52r -> ggd8uv -> qkicr2 -> latest -> on7bkp` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.001 | 35 / 35, error exit;stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out; TF1688: 1688 scored pairs, 15 blueprints x 5 candidates, TRAINING SET | no - whole examples | V141 +0.0110 at pass 17 (last +0.0022 at pass 18); incumbent 0.5813 | TF1688 -0.0018 at pass 16 (last -0.0018 at pass 16); incumbent 0.5317 | #65 (imperfect); NO clean ranking-term control exists | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 69 | `7bhp32` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.0005 | 12 / 12, ran to the asked length | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0118 at pass 5 (last -0.0009 at pass 12); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 70 | `xg94q8` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.0001 | 12 / 12, ran to the asked length | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0049 at pass 5 (last -0.0054 at pass 12); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 71 | `idwgjo` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.0008 | 1 / 12, stopped by signal + error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 72 | `3a2vxi` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.001 | 3 / 12, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0030 at pass 1 (last +0.0024 at pass 2); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 73 | `e7b8cy` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 1.0 | 0.001 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 74 | `nad5rc -> wykjjz` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 15.05 | 0.001 | 20 / 20, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0036 at pass 5 (last +0.0036 at pass 5); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 75 | `2qir8v` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 75.0 | 0.001 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 76 | `eohkib` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 16.61 | 0.001 | 20 / 20, ran to the asked length | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0028 at pass 5 (last -0.0174 at pass 20); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 77 | `97e2b2` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.003 | 20 / 20, ran to the asked length | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0109 at pass 4 (last -0.0033 at pass 20); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 78 | `vmkiea` | 102 tensors, 5.3M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.005 | 16 / 20, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0117 at pass 4 (last +0.0039 at pass 14); incumbent 0.5813 | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 79 | `7c8koq` | 102 tensors, 5.3M | **HD97** | yes - 256-position pool | raw table | 0.001 | 5 / 60, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 18 of 97 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 80 | `kemacq` | 102 tensors, 5.3M | **HD97** | yes - 256-position pool | raw table | 0.001 | 5 / 60, stopped by signal + error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 18 of 97 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 81 | `73qhb5` | 102 tensors, 5.3M | **HD97** | yes - 256-position pool | raw table | 0.001 | 5 / 60, stopped by signal + error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 18 of 97 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 82 | `ambgom -> 55reqf -> ctgfwj -> 3mwrwq -> xi5gbj -> 5rru5z -> 7uhgmw -> upgkqf` | 102 tensors, 5.3M | **HD97** | yes - 256-position pool | raw table | 0.001 then 0.0005 | 150 / 150, error exit;stopped by signal + error exit | TH21: 21 scored pairs, 1 blueprints x 5 candidates, TRAINING SET; TH130: 130 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; TH4: 4 scored pairs, 15 blueprints x 5 candidates, TRAINING SET, added mid-run; TH155: 155 scored pairs, 15 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | TH155 +0.1357 at pass 150 (last +0.1357 at pass 150); incumbent 0.1138 | none, and no held-out number exists at all | 18 of 97 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 83 | `pt3vve` | 102 tensors, 5.3M | **S1** | yes - 256-position pool | raw table | 0.001 | 200 / 200, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 1 of 1 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 84 | `fobq26 -> ni3drb` | 108 tensors, 5.4M | **HD97** | yes - 256-position pool | raw table | 0.001 | 55 / 150, error exit | TH21: 21 scored pairs, 1 blueprints x 5 candidates, TRAINING SET; TH130: 130 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; TH4: 4 scored pairs, 15 blueprints x 5 candidates, TRAINING SET, added mid-run; TH155: 155 scored pairs, 15 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | TH155 +0.0537 at pass 50 (last +0.0537 at pass 50); incumbent 0.1138 | #82 (6 more trainable groups) | 18 of 97 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 85 | `zt4i35 -> arxp6o -> u42j3z -> jfxeqp -> ugj5p8 -> azypbc -> 5iz9hq -> cekje8 -> oowhyw` | 102 tensors, 5.3M | **FS853** | yes - 256-position pool | raw table | 0.001 | 50 / 50, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | #87 (adds the z-scored form); neither has a selection number | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 86 | `ssh9j6` | 102 tensors, 5.3M | **FS853** | yes - 256-position pool | raw table + z-scored classification, weight 1.0 | 0.001 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 87 | `y565bm -> o4rvah -> swopc6 -> wir34q -> o4vn2i -> 82zwdx -> 2tr3sj` | 102 tensors, 5.3M | **FS853** | yes - 256-position pool | raw table + z-scored classification, weight 1.0 | 0.001 | 24 / 30, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | #85 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 88 | `v8rzyu -> 6gci5b` | 102 tensors, 5.3M | **FS853** | yes - 256-position pool | raw table | 0.0001 | 27 / 60, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0069 at pass 20 (last +0.0014 at pass 26); incumbent 0.5813 | T280 +0.0036 at pass 20 (last +0.0036 at pass 20); incumbent 0.2501 | #89 (adds the z-scored form) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 89 | `jgaeoj` | 102 tensors, 5.3M | **FS853** | yes - 256-position pool | raw table + z-scored classification, weight 1.0 | 0.0001 | 18 / 60, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0101 at pass 14 (last +0.0022 at pass 16); incumbent 0.5813 | T280 -0.0074 at pass 10 (last -0.0074 at pass 10); incumbent 0.2501 | #88 (same recipe, ranking term off) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 90 | `hz9ujj` | 15 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 75.0 | 0.0001 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 91 | `jyz3g2` | 15 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 50.0 | 0.0001 | 55 / 60, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0066 at pass 32 (last +0.0065 at pass 54); incumbent 0.5813 | T280 +0.0004 at pass 40 (last -0.0041 at pass 50); incumbent 0.2501 | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 92 | `k5x24w` | 15 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.0001 | 20 / 20, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0021 at pass 10 (last -0.0021 at pass 20); incumbent 0.5813 | T280 -0.0094 at pass 10 (last -0.0100 at pass 20); incumbent 0.2501 | #93 (same arm, higher rate) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 93 | `4yu3s4` | 15 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0015 at pass 20 (last +0.0015 at pass 20); incumbent 0.5813 | T280 -0.0091 at pass 20 (last -0.0091 at pass 20); incumbent 0.2501 | #92 and #94 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 94 | `tx8p2v` | 18 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0001 at pass 20 (last +0.0001 at pass 20); incumbent 0.5813 | T280 -0.0085 at pass 20 (last -0.0085 at pass 20); incumbent 0.2501 | #93 (one more trainable group) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 95 | `w57hjo -> 32khid` | 20 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, stopped by signal + error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0001 at pass 10 (last -0.0012 at pass 20); incumbent 0.5813 | T280 -0.0098 at pass 20 (last -0.0098 at pass 20); incumbent 0.2501 | #94; and #96/#97 (add low-rank) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 96 | `6sf5gp` | 26 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0007 at pass 10 (last -0.0010 at pass 20); incumbent 0.5813 | T280 -0.0125 at pass 20 (last -0.0125 at pass 20); incumbent 0.2501 | #95 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 97 | `4b39sk` | 26 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, stopped by signal + error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0017 at pass 10 (last -0.0036 at pass 20); incumbent 0.5813 | T280 -0.0132 at pass 10 (last -0.0132 at pass 10); incumbent 0.2501 | #95 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 98 | `73rf4v` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0011 at pass 20 (last +0.0011 at pass 20); incumbent 0.5813 | T280 -0.0100 at pass 10 (last -0.0113 at pass 20); incumbent 0.2501 | #95 (more trainable groups) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 99 | `oyhvug` | 68 tensors, 0.2M | **E853** | yes - 256-position pool | raw table | 0.001 | 5 / 20, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 100 | `t58nah` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 75.0 | 0.001 | 1 / 1, ran to the asked length | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 101 | `vtg6mi` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 100.0 | 0.001 | 10 / 10, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0011 at pass 10 (last -0.0011 at pass 10); incumbent 0.5813 | T280 +0.0080 at pass 10 (last +0.0080 at pass 10); incumbent 0.2501 | #98 (same trainable set, ranking term off) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 102 | `cbks96` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 200.0 | 0.001 | 10 / 10, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0030 at pass 10 (last -0.0030 at pass 10); incumbent 0.5813 | T280 +0.0101 at pass 10 (last +0.0101 at pass 10); incumbent 0.2501 | #98 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 103 | `5rijzf` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 50.0 | 0.001 | 10 / 10, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0047 at pass 10 (last +0.0047 at pass 10); incumbent 0.5813 | T280 +0.0035 at pass 10 (last +0.0035 at pass 10); incumbent 0.2501 | #98 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 104 | `3vzr5w` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 250.0 | 0.001 | 10 / 10, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0015 at pass 10 (last -0.0015 at pass 10); incumbent 0.5813 | T280 +0.0106 at pass 10 (last +0.0106 at pass 10); incumbent 0.2501 | #98 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 105 | `ho9enq` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 300.0 | 0.001 | 10 / 10, ran to the asked length | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0022 at pass 10 (last -0.0022 at pass 10); incumbent 0.5813 | T280 +0.0090 at pass 10 (last +0.0090 at pass 10); incumbent 0.2501 | #98 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 106 | `2t4ke2` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 25.0 | 0.001 | 4 / 10, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | #98 | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 107 | `qbpgpv -> 4wi2fe -> o2oe9r` | 89 tensors, 0.2M | **E853** | yes - 256-position pool | raw table | 0.001 | 20 / 20, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0022 at pass 10 (last +0.0022 at pass 10); incumbent 0.5813 | T280 -0.0082 at pass 10 (last -0.0082 at pass 10); incumbent 0.2501 | #98 (adds low-rank 8) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 108 | `tku5z6` | 53 tensors, 0.1M | **E853** | yes - 256-position pool | raw table | 0.001 | 2 / 20, error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0000 at pass 1 (last +0.0000 at pass 1); incumbent 0.5813 | NOT MEASURED | #98 (same arm, balancing on) - 2 passes only | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |
| 109 | `r22j9y` | 108 tensors, 5.4M | **H180** | no | raw table | 0.001 | 3 / 10, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 110 | `yajo4p` | 92 tensors, 5.3M | **H180** | no | raw table | 0.001 | 1 / 3, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 111 | `q4x6wn -> 5sgk9d -> rt38ba -> i376xz -> ud3rf4` | 92 tensors, 5.3M | **H180** | no | raw table | 0.001 | 14 / 30, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET | no - whole examples | NOT MEASURED | T280 +0.0246 at pass 12 (last +0.0246 at pass 12); incumbent 0.2501 | #112, #113, #116, #117 each differ from it by one setting | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 112 | `xv76z4` | 92 tensors, 5.3M | **H180** | no | raw table + per-pair weight from the true value | 0.001 | 4 / 30, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | #111 | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 113 | `dy3gt8 -> b59ac6` | 92 tensors, 5.3M | **H180** | no | raw table + per-pair weight max(true, predicted) | 0.001 | 14 / 18, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0022 at pass 6 (last -0.0026 at pass 12); incumbent 0.5813 | T280 +0.0264 at pass 12 (last +0.0264 at pass 12); incumbent 0.2501 | #111 (no per-pair weight); #112 (weight from the true value only) | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 114 | `2zrtg2` | 92 tensors, 5.3M | **H180+** | no | raw table | 0.001 | 18 / 18, ran to the asked length | T345: 345 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0004 at pass 12 (last -0.0009 at pass 18); incumbent 0.5813 | T345 +0.0490 at pass 18 (last +0.0490 at pass 18); incumbent 0.316 | #111, but the example set differs too - NOT matched | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 115 | `8gxqwr` | 92 tensors, 5.3M | **H180+** | no | raw table | 0.001 | 1 / 12, error exit | NOT EVALUATED | n/a - not evaluated | NOT MEASURED | NOT MEASURED | none recorded | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 116 | `bzo82g` | 92 tensors, 5.3M | **H180** | no | raw table | 0.001 | 9 / 12, error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0032 at pass 6 (last -0.0032 at pass 6); incumbent 0.5813 | T280 +0.0223 at pass 6 (last +0.0223 at pass 6); incumbent 0.2501 | #111 (adds dropout) | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 117 | `t3bra2 -> 93cxmt` | 21 tensors, 0.1M | **H180** | no | raw table | 0.001 | 11 / 12, error exit;stopped by signal + error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 -0.0023 at pass 6 (last -0.0023 at pass 6); incumbent 0.5813 | T280 -0.0030 at pass 6 (last -0.0030 at pass 6); incumbent 0.2501 | #111 (freezes everything but the injection sites) | 30 of 180 examples carry the pair-mapping disagreement; no trim leak |
| 118 | `qjneze -> 7tc8bk` | 92 tensors, 5.3M | **E853** | no | raw table | 0.001 | 12 / 20, stopped by signal + error exit | T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 141 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0030 at pass 5 (last -0.0076 at pass 10); incumbent 0.5813 | T280 +0.0217 at pass 10 (last +0.0217 at pass 10); incumbent 0.2501 | #119 (adds the per-pair weight) | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 119 | `5yetx3 -> kimt97 -> 3oerb5` | 92 tensors, 5.3M | **E853** | no | raw table + per-pair weight max(true, predicted) | 0.001 | 9 / 10, stopped by signal + error exit | V141: 141 scored pairs, 30 blueprints x 5 candidates, held out; T280: 280 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; TF1688: 1688 scored pairs, 15 blueprints x 5 candidates, TRAINING SET | no - whole examples | V141 +0.0084 at pass 3 (last +0.0053 at pass 5); incumbent 0.5813 | T280 +0.0090 at pass 5 (last +0.0090 at pass 5); incumbent 0.2501 | #118 (same recipe, no weight) | 52 of 853 examples carry the pair-mapping disagreement; no trim leak |
| 120 | `7mo52r-readout-prepost` | 108 tensors, 5.4M | **E853** | yes - 256-position pool | raw table + centred squared difference, weight 59.0 | 0.001 | 10 / 50, stopped by signal + error exit | TF1688: 1662 scored pairs, 15 blueprints x 5 candidates, TRAINING SET; V141: 139 scored pairs, 30 blueprints x 5 candidates, held out | no - whole examples | V141 +0.0110 at pass 3 (last -0.0116 at pass 10); incumbent 0.5883 | TF1688 -0.0033 at pass 5 (last -0.0033 at pass 5); incumbent 0.5378 | #68 (adds two readout sites) | 52 of 853 examples carry the pair-mapping disagreement; TRIM LEAK (anchor test and nearest-selection read the true answer) |

---

## What happened, family by family

### A. The first sixteen runs: all four stage terms, no selection measurement (#1–#4, #6–#10)

Rows 1–3 train the whole stage (248 tensors, 19.8M parameters) on `EARLY501` with all four stage
terms live, at rates 1e-3 and 5e-3, for 2–6 passes before erroring out. They wrote result files for
92 scored pairs at 100 blueprints — but **the pool those 92 pairs came from is recorded nowhere**,
and the files carry no incumbent baseline, so there is no delta to quote. That is the first entry on
the unresolved list below. From row 11 onward the raw-table term is the only live term.

### B. The 30-example overfit lineage (#5) — the largest fit in the project, and it inverts out of sample

`pykssn -> x3888d -> tgfiqx -> 89uwjx -> owdyyp -> hhzddi -> jy6sah -> uqtnbn`, 140 passes over 30
examples, whole stage trainable, no anchor, trimmed to a true-answer window. Measured **on its own 30
examples** (`O77`, 77 scored pairs, 10 blueprints = 50 candidates): mean selected quality rose
0.1135 at pass 2 to **0.2386** at pass 136, and the share of pairs whose selected candidate clears
0.23 went **0.0000 to 0.3896** — the incumbent places none of the 77 above the threshold and this arm
places 39% above it. Paired against the incumbent on the same rows that is **+0.1965 ± 0.0306**
(t ≈ +6.4), about 42% of the distance to best-in-pool, and it is a floor rather than a ceiling because
the lineage was stopped with the training loss still falling and both selection numbers still rising.
Those three figures rise together across the whole 138 passes, which is the project's strongest
evidence that the raw-table objective does convert into candidate selection when it has enough
signal per example.

**And the same stored state is worse than the incumbent out of sample.** Scored on the 92-pair
held-out pool at 30 blueprints: mean selected quality **0.5476 against the incumbent's 0.5831**,
−0.0355, and the acceptable share 0.6957 against 0.7391 (four fewer pairs of 92). Same weights, two
pools, +0.1965 in-sample and −0.0355 held out.

Two cautions the record states plainly. The arm had **no control** — all seven segments ran with no
held-out pool configured at all, so the transfer failure was assumed rather than known until
2026-10-27, when one stored state was scored after the fact. And the in-sample result files for this
lineage **carry no recomputed incumbent**, so the +0.1965 comes from a separate paired computation
and not from the result files the rest of the table is built from.

### C. The 18-pair era: pairwise ranking forms on 30 examples (#11–#42)

Thirty-two arms, almost all on `O30`, almost all evaluated on an 18-pair held-out pool. This is where
the pairwise forms were swept: weights from 1 to 250, scales from 0.027 to 7.85, start-weight anchors
from 2.5e-5 to 1e-2, injection sites tied and untied, and 17 runs with the raw-table term switched
**off** entirely so the ranking term was the whole objective.

**None of it is usable as evidence.** Eighteen pairs means one pair is 1/18 of the mean and the
paired standard error on that pool was measured at ±0.029 — four to six times the size of every
effect anyone was reading. The best-pass figures look impressive (#16 at +0.0429, #12 at +0.0568,
#15 at +0.0330) and the last-pass figures beside them are at or below the incumbent in most cases
(#16 ends +0.0105, #22 ends −0.1293, #32 ends −0.1131). The forms themselves have since been
deleted, and the record states that the dominant one lowered its loss by margin collapse rather than
by ordering. The one comparison in this family with a real design is a three-way: #34 and #35 differ
only in the weight given to within-blueprint comparisons (8 against 1) and separate perfectly by
sign over eight settled passes — **+0.0116 mean in 8 of 8 passes against −0.0073 in 0 of 8** — while
#37's added top-k decay is worse than either at −0.0219. Even there the record's own honest limit is
that each arm contributes roughly one converged state, not eight observations, and no arm is
individually significant (the best reaches 1.74 standard errors).

### D. The 487-example arms: capacity is not the limit (#43–#48)

Five arms on `F487`/`F488`, same objective, same set, same trim, 20 passes, evaluated on the 92-pair
held-out pool. The variable is what is allowed to move.

| arm | what trained | training loss, first to last | held-out loss | held-out selected quality vs incumbent, averaged over 20 passes |
|---|---|---|---|---|
| #43 | 2 tensors / 10,240 parameters (one shared injection site) | 2.7693 → 2.6443 | 2.8305 → 2.7923 | **+0.0024**, t = +4.11 |
| #44 | 8 tensors / 40,960 (four untied sites) | 2.7654 → 2.6256 | 2.8283 → 2.7770 | +0.0012, t = +1.69 |
| #45 | whole stage, anchored at 1e-3 | 2.7005 → 2.6095 | 2.8207 → 2.7444 | −0.0105, t = −7.58 |
| #46 | whole stage, anchored at 1e-2 | 2.7243 → 2.6596 (7 passes) | 2.9191 → 2.7501 | +0.0031 at its last pass |
| #12 (`ocqtyt` segment) | whole stage, no anchor | **2.7384 → 2.1007** | 2.6953 → **3.0841** | not comparable (different pool) |

#43 and #44 are the cleanest matched pair in the project: their starting states are asserted to be
bit-identical, so capacity is the only difference. Untying helps the *ordering* more than the pick —
#44 leads #43 on within-example rank correlation by +0.0239 against +0.0184 over matched passes
(t = +2.38) and trails it on the pick — and #44's generalisation gap is wider than #43's by
+0.0067 ± 0.0017, wider in 11 of 12 matched passes.

**The unconstrained arm reaches 2.10 on the training loss while every constrained arm plateaus near
2.61, so the arms are not capacity-limited** — and its held-out loss *rose* over the same run, from
2.6953 to 3.0841. Yet the unconstrained arm's own in-sample selection barely moved: scored on its
975 training scored pairs at 10 blueprints, **+0.0012 ± 0.0042**, 0.9% of its own distance to
best-in-pool, with the training loss down 0.64. So at 487 examples the arm is not failing to
transfer; it is not fitting the training set at all in the terms the benchmark measures. That is a
different failure from the 30-example lineage's, and it bounds how section B may be read: the
conversion from raw-table loss to candidate selection is a 30-example, 136-pass phenomenon.

**#43's best single pass is +0.0024 against a distance to best-in-pool of 0.1096 — about 2%.** No arm
in this family moved the acceptable share at all: averaged over 20 passes they get between 0.1 and
0.6 scored pairs of 92 differently.

### E. Centred squared difference, trimmed to a true-answer window (#50) — the ranking metric moves a long way and the pick does not follow

`o2qczq -> t4jtjr -> s6szr8`, `W368`, whole stage, weight 75, 32 passes. Built against a measured
gap: the correlation between an example's **mean** predicted score and its mean quality was +0.866
while the median **within**-example rank correlation was only +0.2994, against +0.6898 for the score
read from the true table. The stage had learned which examples are easy and not which candidate is
best, and only the second is used.

**It worked on its own metric.** Over 27 passes the in-sample median within-example rank correlation
went **+0.2994 → +0.5392** and the predicted-score spread ratio 0.433 → 0.867 against the true
table's — 43% of the distance from the incumbent to the true-table ceiling.

**On selection, read on whole examples, it was below the incumbent in-sample:** at pass 27, on the
same 738 scored pairs it trains on, mean selected quality 0.5387 mean-pooled and 0.5466 max-pooled
against the incumbent's 0.5474 — **−0.0087 and −0.0008**. Held out it peaked at +0.0051 at pass 10
and ended −0.0067 at pass 25.

**Then the evaluation was found to be the wrong measurement**, and this is the single most important
methodological event in the record. The evaluator had **no trim code at all** while the trainer
trimmed every candidate: 199,800 trim records over passes 1–27, 100% trimmed, median 333 of 617
positions kept. The arm had never once seen a whole example in training and was being read on whole
examples. With the evaluator taught to trim using the same two library functions the trainer calls,
and both the arm and the incumbent given the identical trimmed input:

| scored on | input | mean selected quality | acceptable share |
|---|---|---|---|
| its own 738 training pairs | whole | 0.5387 | 0.6992 |
| its own 738 training pairs | **trimmed** | **0.6305** | **0.8523** |
| incumbent, same pairs | whole | 0.5474 | 0.7060 |
| incumbent, same pairs | **trimmed** | 0.5572 | 0.7209 |

Matched and trimmed, the arm is **+0.0733 quality and +0.1314 acceptable share in-sample**, where
read whole it was −0.0087. Trimming flatters the incumbent too, by +0.0098, which does not account
for the arm moving +0.0918. And the gain moved to the top of the list: within-example rank
correlation over the top ten candidates by true quality went +0.0326 → +0.2040, and the rate at
which the truly best candidate is picked 3.79% → 15.99%.

Held out, matched and trimmed, the same stored state reached **+0.0376 max-pooled (t = +2.86)** and
+0.0163 mean-pooled. **That +0.0163 was read in-session as "3.7 standard errors, the only number in
this project that clears the bar" and that reading is retracted in the record**: the error bar used
was the untrimmed one, and the trimmed comparison's own bar is about 2.7x wider, making it about 1.3
standard errors. None of the trimmed held-out deltas clears its own bar.

**And the gain is a label effect, not a trim effect.** The trim window is cut from the true answer.
Rebuilt from the model's own predicted contacts, with no labels, the same stored state recovers
nothing: four passes at two margins and two poolings give −0.0104, +0.0058, −0.0042, −0.0016 against
the incumbent on the identical trim, no t clearing 2, against the true-answer trim's +0.0376. It is
not a size or coverage problem — at the tighter margin the predicted trim keeps 57% of positions
against the true-answer trim's 51% and retains every true contact position on all 53 examples
measured. Running the *identical* rule per candidate and changing only which coordinates define the
contact region turns **+0.0376 into −0.0063**. The record's conclusion: trimming to the contact
region cannot be made label-free, both routes have been measured on the same stored state, and
neither recovers any part of the gain.

### F. The same loss, untrimmed (#53), and why untrimmed is expensive (#51, #52)

`erb7nd -> mieumn -> jb5veo -> fnegj8 -> kz536p`, `W368`, whole stage, weight 75, 28 passes, section
E's experiment with the trim removed and everything else held.

**The ranking gain became significant on held-out data for the first time in the project.** The
paired within-example rank-correlation gain grew from +0.0105 (t = +0.62) at pass 1 to +0.0363
(t = +2.18) at pass 18, crossing t = 2 at pass 13 and at every pass from 15 on.

**Selection did not follow it anywhere.** The held-out selected-quality delta peaked at +0.0059
(t = +1.28) at pass 4, was negative at pass 16, and was +0.0004 (t = +0.10) at pass 19. The
acceptable share at pass 19 was exactly the incumbent's.

**And two columns moved the wrong way while the first improved.** Rank correlation restricted to the
ten candidates worth picking was **negative at all nineteen passes** (−0.0856 to −0.1739) against the
incumbent's −0.0607, with no trend toward zero; the median rank of the best candidate degraded from
66.5/150 at pass 1 to 74.5/150 at pass 19, starting ahead of the incumbent's 68.8 and ending behind
it; and the rate of picking the best candidate decayed from 2–4% to **0.00%** at passes 13, 16, 18
and 19. An earlier record calling that rate "the one thing on our side" is explicitly retracted: it
was two to four scored pairs of 92.

This is the same dissociation the trimmed arm showed, reproduced with the leak removed, which rules
the trim out as its explanation. The record also establishes that the loss did not create it:
measured on the incumbent alone on the identical 92 pairs, the top-ten rank correlation is −0.0853
whole and −0.0428 trimmed — negative in a stage nobody trained. What the loss does is deepen it, and
the mechanism is stated: the term sums squared error over all candidates with equal weight, so
nearly all its gradient comes from the ~40 candidates per pair that no selector reads.

In-sample, this arm reached **+0.0321 quality and +0.0542 acceptable share** at pass 27 (0.5795
against the incumbent's 0.5474), roughly double its pass-19 gain, so the eight extra passes at the
lower rate did move it — while held-out selection over the same window sat at or just below the
incumbent and the held-out rank correlation had not trended since pass 3.

**Untrimmed training does not fit without help.** A deliberate probe on the nine largest examples
(#51, #52) ran out of device memory **in the forward pass on all three devices before a single
candidate completed**, at about 91 GiB of a 94.97 GiB device. It is not fragmentation —
reserved-but-unallocated was under 0.1% of the device — and it is not marginal: the trimmed arm peaks
at 67.08 GiB with a largest unit of 801 positions, and untrimmed the largest is 1543, 3.71x in every
quadratic term. Activation checkpointing had been refused by design because a per-block copy read a
global the outer forward clears; that was then fixed rather than worked around, gated by an
equivalence test that reproduces the forward output to ten digits and every one of 18 parameter
gradients exactly, with a negative control that fails. With checkpointing on, the same probe got past
the forward and reached 100+ candidates — **and peaked at 96,116 MiB of 97,887 on one device, 98.2%,
still climbing.** The pass bar set beforehand was 80 GiB. The untrimmed arms run at 143–155 minutes
per pass against the trimmed arms' 28–30.

### G. Position-dropout augmentation (#55, #56) — the fit axis closes

Two arms on `W368`, whole stage, weight 75, trained on a position mask with two different dropout
rates (keep 70%/20% and keep 90%/35% of the union and the periphery). The 40-pass arm (#55) is the
one with a full read.

Held out at 92 pairs, nine evaluations across 40 passes: **+0.0009, +0.0051, +0.0012, +0.0018,
+0.0014, +0.0035, +0.0028, +0.0040, +0.0037.** The whole series lives in a 0.0031-wide band against
a paired standard error of 0.0044; the bar is +0.009 and the best pass reached 0.44 of it. **And the
acceptable share is exactly 0.7500 at all nine evaluations** — 69 of 92, never 68, never 70, across
40 passes. The stage reorders candidates within a pair without ever moving one across the threshold.

In-sample it was below the incumbent through pass 20, crossed above between 20 and 27, peaked at
+0.0084 at pass 30 and came back to +0.0071 by 40. **Both pools went flat together between passes 30
and 40**, which rules out both standard stories: overfitting needs in-sample still rising while
held-out stalls, and underfitting needs in-sample still climbing. What did not stop is the weights —
the distance from the starting weights rose monotonically every pass of the resume, +13.0%, and the
mean gradient norm rose 68% off its floor, as a **tail** effect (median +36%, maximum +218%, the top
decile's share of total gradient going 22.7% → 33.9%). Three candidate causes are ruled out by
measurement: the start-weight anchor (its gradient is under 0.1% of the median task gradient),
gradient clipping (never engaged), and the resume boundary (the rise starts six passes earlier). The
untested candidate is named and was never probed.

The result worth keeping: **this arm barely fits (training loss −6.7% over 40 passes, a floor effect)
and section E's arm fits hard (−16.9% over 32 passes with the whole distribution shifting, reaching
+0.0733 in-sample), and they land in the same place held out, +0.0037 and +0.0058, both inside the
noise.** The augmentation worked exactly as designed as a regulariser and bought nothing, because
held-out performance was never limited by overfitting. The one place the numbers point anywhere is
the paired breakdown at pass 35: of 92 pairs, 24 pick the identical candidate, 33 are better by a
mean +0.0345 and 35 are worse by a mean −0.0227, netting +0.0037 on 0.0210 of gross movement — **six
times more motion than net gain, with the losses outnumbering the wins.** Halving the losses at the
same win rate would give about +0.013, which would clear the bar. The lever is loss asymmetry, not
fit.

**A read-out hazard in this family:** these two arms trained on a position mask and were evaluated on
whole examples, so their numbers are a train/evaluation input mismatch of exactly the kind section E
found and corrected. Their own training mask keeps a median 58.3% of positions; a pure mask
evaluation keeps 0% of the periphery and a whole-example evaluation keeps 100%, so neither the training mask
nor a whole example is the training distribution. The matched reading was built, verified and never run as a
training arm.

### H. The 853-example untrimmed arms at smaller trainable sets (#57–#62)

Six arms moving to the current full set, untrimmed, at rates 3e-3 to 1e-3 and trainable sets from 20
tensors to the whole 102-tensor effective stage. Held-out best passes: +0.0010, −0.0056, −0.0056,
+0.0055. Last passes: +0.0010, −0.0056, −0.0081, −0.0007. The largest of these is a quarter of the
bar and the trend within each arm is downward. #57 and #61 died before any evaluation.

### I. The 256-position pool: the one matched control pair that came out favourably (#63, #64)

The pool these arms trim with is described in the brief: anchors restricted to within 15 distance
units of the other member of a scored pair, 256 nearest positions, enumerated not sampled, filtered
on quality regret, rotating per pass. Three results about the *label* under that pool are
established and are statements about the target rather than about any trained stage: restricting the
anchor lifts the share of usable trims from 0.7234 to **0.9872** and the share where *every* scored
pair of an example survives from 0.6961 to **0.9669**, at an identical position count, while the
label's own ordering gets slightly better (rank correlation +0.0522 against the untrimmed label, regret
−0.0116); the benefit decays monotonically with trim size, so the right policy is the smallest trim
that keeps coverage, which inverts what the retention table alone would suggest; and over 853
examples, 256 positions sufficed for 818 (96.7%), 28 needed escalation and **none** fell through to
untrimmed.

**The arms.** #64 (`ea9vy2 -> 7roo28 -> q6mgyc`) is the raw-table objective on that pool **plus pair
dropout 0.25 and a start-weight anchor at 1e-3**. #63 (`privsp -> axrorr -> rdi25k -> 2cax4o`) is the
same recipe with neither term. Same set, same pool, same blueprint depth, same rate, same selector.

| | pass 5 | pass 10 | pass 15 | passes 20–50 (#64's resume at the lower rate) |
|---|---|---|---|---|
| #64, max-pooled, minus incumbent | +0.0032 | **+0.0083** | +0.0033 | +0.0029 (p20), +0.0049 (p35), +0.0026 (p50) |
| #63, max-pooled, minus incumbent | +0.0038 | **−0.0027** | — | — |

Over the pass-5-to-10 window #63 went 0.5851 → 0.5786 and ended below the incumbent on both the pick
and the acceptable share while its training loss fell 2.7709 → 2.6401; #64 went 0.5845 → 0.5896 with
its training loss falling 2.8615 → 2.7884. **Same pool, same depth, same passes, same selector: the
dissociation that appeared in every previous trimmed arm did not appear in the one carrying
regularisation.** That is the project's one favourable matched comparison.

Three things keep it from being a result, and the record states the first three itself:

1. **One evaluation pair.** The record says "pass 15 and 20 decide it."
2. **141 scored pairs.** The +0.0071 on the acceptable share is one pair flipping.
3. **The rank correlation fell while the pick rose** (+0.1878 → +0.1811) — the same decoupling
   recorded five times before, pointing the other way for once, and reading whichever of the two is
   favourable is how that keeps being missed.
4. **The passes that were to decide it exist and were never written into the record.** Pass 15 is +0.0033 and the
   resumed lower-rate continuation sits at +0.0026 to +0.0049 through pass 50. On the arm's own
   terms the advantage over its control decayed to inside the noise at the pass the record nominated
   as decisive. This is the clearest case in the whole record of an outcome that its own files do not
   support as written; see the disagreements section.

**And the anchor is not what did it, measured rather than assumed.** The anchor's *gradient* share
was under 1% of the task gradient at every pass and falling (0.97% → 0.70% over passes 3–10), with 0
of 145 steps in any pass having the penalty exceed the task gradient. It falls not because the
penalty weakens but because the task gradient grows faster. So at this strength the arm is
effectively **dropout-only**, and dropout is the term that plausibly produced the table. The two
terms are confounded by construction — one device slot instead of two, at the owner's direction — and
separating them needs a dropout-only arm and an anchor-only arm against this one. Neither exists.

**Context on the anchor, measured.** At 1e-4 and 1e-5 the anchor is not weak, it is off: its gradient
is 0.80% and **0.08%** of the median task gradient, and the distance from the starting weights grows
freely. The usable range starts around 1e-3 (7.99%). Any arm in the table showing an anchor at or
below 1e-4 should be read as having **no anchor**; the per-pass line reporting the penalty as a share
of the loss *value* (0.5–0.6%) is the wrong statistic, because the loss value does not act on the
weights.

**And the dropout setting is not a departure from the upstream recipe but a return to it.** The
stage's four blocks are built with dropout 0.0 in this codebase, explicitly, against 0.25 for the
frozen body and 0.25 as the signature default; the published algorithm the stage implements
hard-codes 0.25 at all four sites. So **every arm in this project before #64 trained 19.8M parameters
with no dropout and no masking of any kind**, and turning it on moves toward the published recipe and
away from the shipped configuration. (One claim about an axis mismatch at the fourth site was made
and is withdrawn: an axis swap around that site makes the implementation faithful, and reading the
call without that swap is how the error arose.)

### J. The project's best arm (#68), and its missing ablation

`fshpzx -> 7mo52r -> ggd8uv -> qkicr2`, `E853`, the 256-position pool, pair dropout 0.25, the
centred-squared-difference term at weight 59, 102 trainable tensors, 35 passes across four segments.
Scored against every other arm that has rows on the leak-free held-out pool — 53 arms, all
recomputing the incumbent from their own rows — **it is first on the single pick.**

| arm | best single-pick quality | at | minus incumbent | t | best short-list (best of 5) | minus incumbent | t | best mean rank of first acceptable | at |
|---|---|---|---|---|---|---|---|---|---|
| **#68** | **0.6048** | pass 16, max | **+0.0164** | **+1.95** | **0.6297** | **+0.0216** | **+3.11** | **10.80** | pass 13 |
| #119 | 0.5963 | pass 3, max | +0.0077 | +1.26 | 0.6208 | +0.0128 | +1.97 | 14.74 | pass 8 |
| #118 | 0.5926 | pass 4, max | +0.0040 | +0.64 | 0.6195 | +0.0115 | +1.82 | 13.46 | pass 10 |

Incumbent on these 139 pairs: 0.5884 single-pick, 73.4% acceptable, 0.6081 best-of-5, mean rank of
the first acceptable candidate 15.04. **The shape matters more than the peak.** #68 holds its gain
across 21 scored passes and its best-of-5 clears |t| ≥ 1.977 at 16 of 18 passes max-pooled and at
**every** pass mean-pooled; #118 and #119 peak at passes 3–5 and then go negative, #118 reaching
−0.0178 (t = −2.25) by pass 12. #68 beats the incumbent's mean rank at all 21 of its scored passes
(10.80 to 13.8) while #119 beats it at exactly one pass of six and #118 only at passes 10–12.

**In-sample it is a wash.** On the whole training set (1,688 scored pairs, 853 examples) it is
−0.0034 max-pooled and −0.0110 mean-pooled against the incumbent on the 947 pairs that can separate
arms, while being the clear best on mean rank. It is not picking acceptable-but-mediocre candidates:
its picks reach quality ≥ 0.80 on 34.8% against the incumbent's 34.5%, and among the 629 pairs where
both pick an acceptable candidate it is better on 186, worse on 208, tied on 235. A coin flip.

**One statistic clears significance, and it is not a quality column.** The rank of the first
acceptable candidate, paired against the incumbent: in-sample −1.19 (t = −3.68) max-pooled and −1.46
(t = −3.92) mean-pooled over 885 pairs. Honest limit, stated in the record: the sign test is not
significant (131 better / 105 worse, p = 0.10) and 649 of 885 pairs have identical rank under both,
so it is a large effect on a minority. The normalised rank improvement is the same in both pools —
1.5 percentile points held out, 1.6 in-sample — and the entire difference is whether it reaches rank
1: held out, rank-1 hits go 81.6% → 84.0%; in-sample 73.6% → 73.3%, flat to down. Why the same
reordering converts at the top only off-distribution is open; an earlier guess that the held-out pool
offers more room is ruled out by the normalised column.

**What is not established, and the record says so:** there is **no clean ablation of the ranking term
for this arm.** Four trimmed arms with the term off looked matched on a twelve-argument comparison
and are not — three of them (#67's segments) run low-rank adapters, a different experiment. Only #65
is dense with the term off, and it still differs in how many examples go into a step (2 against 3),
which changes the effective batch; it reaches +0.0106 and collapses to −0.0088 by pass 20, which is
suggestive and is one imperfect pair. It has no stored states on disk, so a clean control has to be a
fresh run. **The trim, the ranking term and the injection sites are all confounded in #68; separating
them is three arms, not one.** The arm also asked for 50 passes and was stopped by signal at 18, then
resumed to 21, then to 30 and 35 — **no segment stopped for a result.** #120 is the one successor,
adding two readout sites: +0.0110 at pass 3, −0.0116 by pass 10.
### K. The sweeps around #68 (#69–#78, #100–#106) — nothing in them separates

**Rate sweep at weight 59** (#68 at 1e-3, #69 at 5e-4, #70 at 1e-4, #71 at 8e-4 which died in pass 1,
#77 at 3e-3, #78 at 5e-3). Best passes +0.0110, +0.0118, +0.0049, —, +0.0109, +0.0117. Last passes
+0.0022, −0.0009, −0.0054, —, −0.0033, +0.0039. Every one of the four that ran to length peaks at
pass 4 or 5 and is at or below the incumbent by pass 12–20. Four arms peaking at the same early pass
and decaying is the family's only consistent signal.

**Weight sweep** (#73 at 1, #74 at 15.05, #76 at 16.61, #75 at 75, #68 at 59). Best passes: —,
+0.0036, +0.0028, —, +0.0110. Nothing orders with the weight.

**Weight sweep at a 53-tensor trainable set, 10 passes each** (#101 at 100, #102 at 200, #103 at 50,
#104 at 250, #105 at 300, #106 at 25 which died at pass 4), against #98 as the weight-zero control.
This is the best-designed sweep in the record — one variable, a matched control, equal pass counts —
and it is also where the two pools disagree most sharply:

| arm | weight | training-set delta (280 pairs, 15 blueprints) | held-out delta (141 pairs, 30 blueprints) |
|---|---|---|---|
| #98 | 0 (control) | −0.0100 | +0.0011 |
| #103 | 50 | +0.0035 | **+0.0047** |
| #101 | 100 | **+0.0080** | −0.0011 |
| #102 | 200 | **+0.0101** | −0.0030 |
| #104 | 250 | **+0.0106** | −0.0015 |
| #105 | 300 | **+0.0090** | −0.0022 |

**The ranking term reliably improves the training-set pick and reliably does not improve the
held-out pick.** Every non-zero weight beats the control in-sample by 0.013 to 0.021; every non-zero
weight except the smallest is below the control held out. No held-out cell is a third of the bar.

### L. The trainable-set ladder and the low-rank variants (#92–#99, #107, #108)

A clean ladder on `E853` and the 256-position pool, 20 passes each, pair dropout 0.25, raw table
only, evaluated on both the 280-pair training slice and the 141-pair held-out pool:

| arm | trainable | training-set delta | held-out delta (best, last) |
|---|---|---|---|
| #92 | 15 tensors / 0.1M, rate 1e-4 | −0.0094 | −0.0021, −0.0021 |
| #93 | 15 tensors / 0.1M, rate 1e-3 | −0.0091 | +0.0015, +0.0015 |
| #94 | 18 tensors / 0.1M | −0.0085 | +0.0001, +0.0001 |
| #95 | 20 tensors / 0.1M | −0.0098 | +0.0001, −0.0012 |
| #96 | 20 + low-rank 4 | −0.0125 | −0.0007, −0.0010 |
| #97 | 20 + low-rank 8 | −0.0132 | −0.0017, −0.0036 |
| #98 | 53 tensors / 0.1M | −0.0100 | +0.0011, +0.0011 |
| #99 | 68 tensors / 0.2M | not reached (5 of 20 passes) | not measured |
| #107 | 89 tensors / 0.2M, low-rank 8 | −0.0082 | +0.0022, +0.0022 |
| #108 | 53 tensors, **balancing on** | not measured | +0.0000 at pass 1 only |

**The whole ladder is negative in-sample and inside ±0.0022 held out.** Eleven arms, 220 passes, and
the spread across the entire family is smaller than one standard error. Scaling the trainable set
from 15 tensors to 89, and adding low-rank adapters at two ranks, changes nothing that can be
measured on this pool. #95 and #94 differ by whether one normalisation is unfrozen and are the arms
the project's own per-arm notes call its best at the time; both sit at +0.0001 held out on the
max-pooled pick, and the gain those notes report (0.5940 against 0.5819, 73.0% against 72.3%) exists
**only under mean pooling** — the max-pooled acceptable share is flat at 72.3% for every arm in the
family including the incumbent. #108 is the only arm in the ladder with balancing on and it ran 2 of
20 passes, so the one setting the standing rule cares most about has **no read** in this family.

### M. The 97-example lineage: 150 passes, and no held-out number exists (#79–#84)

`ambgom -> 55reqf -> ctgfwj -> 3mwrwq -> xi5gbj -> 5rru5z -> 7uhgmw -> upgkqf`, 97 examples, the
256-position pool, raw table only, **the 0.23 split and the class balancing both on** (the only
family where that is true), rate 1e-3 dropping to 5e-4, 150 passes.

In-sample the fit is enormous and climbs monotonically with passes: on the 155-pair version at 15
blueprints, +0.0803 at pass 95, +0.0993 at pass 100, **+0.1357 at pass 150** against an incumbent of
0.1138 — the arm more than doubles the incumbent's selected quality on its own examples, and the
acceptable share goes 0.0839 → 0.4194. The 130-pair version shows the same shape (+0.0462 at pass 25
rising to +0.0859 at pass 90) and the 21-pair single-blueprint version is flat by comparison
(+0.0128 to +0.0236 throughout), which is itself informative: almost all the gain is in choosing
among 75 candidates, not among 5.

**And there is no held-out number at all.** A held-out pool was configured for every segment and no
result file for it was ever written: the whole family's output is in-sample. 150 passes, eight
segments, the largest in-sample effect in the project at this scale, and **nothing that speaks to
generalisation.** The sibling lineage #84 (six more trainable groups) reaches +0.0537 at pass 50 on
the same in-sample pool and likewise has no held-out number. #79–#81 are three 5-pass launches of the
same recipe that differ only in whether the split and balancing are on; none produced a result file,
so **the balancing setting's effect was never read even in-sample.** One arm in this family, #83,
trained on a **single example** for 200 passes and wrote no result at all; its one example is one of
the 52 carrying the pair-mapping disagreement.

### N. The z-scored classification form (#85–#89)

Four arms on the 853-example set with the 256-position pool, balancing and split on, pair dropout
0.25. The design is a matched pair twice over:

- #85 (no ranking term, 50 passes, ran to length) against #87 (the z-scored form at weight 1, 24 of
  30 passes). **Neither produced a single result file.** Fifty and twenty-four passes, a clean
  one-variable design, and no number of any kind — in-sample or held out.
- #88 (no ranking term, rate 1e-4, 27 passes) against #89 (the z-scored form at weight 1, same rate,
  18 passes). This pair does have numbers: held out, #88 +0.0069 at pass 20 and +0.0014 at pass 26;
  #89 +0.0101 at pass 14 and +0.0022 at pass 16. In-sample on the 280-pair slice, #88 +0.0036 and
  #89 **−0.0074**. So the form that classifies on thresholded quality is *worse* than its control
  in-sample and ahead of it only at a best-of-fifteen-passes held-out figure, 0.0032 apart, against a
  0.006 standard error.

The form itself remains the only live alternative to the centred squared difference in the code, and
**the only read on it is that one pair.**

### O. The untrimmed hard-set series (#109–#117) — six arms, each one setting off a control

Nine arms on the 180-example hard set, untrimmed, rate 1e-3, the 0.23 split on and balancing off,
103 trainable tensors with the provably gradient-free ones skipped. Evaluated both on their own 280
scored pairs and on the 141-pair held-out pool. This is the most disciplined design in the record:
#111 is the control and #112, #113, #116 and #117 each differ from it in exactly one way. **The
aggregated numbers for this family exist only in the project's prose record** — for several of these
arms the evaluation ran as shards and the aggregate was never written to a result file, so the
figures below are quoted from that record and not reconstructed from result files; where a result
file does exist it agrees to within 0.0004.

Single pick, mean-pooled, minus the incumbent on the same pool:

| arm | the one difference | own pool, best pass | held out, best pass (max-pooled) | held-out short-list acceptable share |
|---|---|---|---|---|
| incumbent | — | 0.2505 | 0.5816 (72.3% acceptable) | 72.3% |
| #111 | control | **+0.0435** (pass 12) | **−0.0053** (0.5763, pass 13) | **74.5%** |
| #112 | per-pair weight from the true value only | −0.0014 (pass 4) | **+0.0083** (0.5899, pass 4) | 73.8% |
| #113 | per-pair weight max(true, predicted) | +0.0369 (pass 12) | +0.0019 (pass 6), −0.0029 (pass 12) | 73.0% |
| #114 | the easy pairs added (its own 345-pair pool) | **+0.0645** (pass 18) | +0.0001 (pass 12) | **74.5%** (passes 12 and 18, both poolings) |
| #116 | pair dropout 0.25 | +0.0199 (pass 9) | −0.0035 (pass 6) | 73.0% |
| #117 | **only** the six injection sites trainable (21 tensors, 82,944 parameters, 0.419% of the stage, 19 starting at exactly zero) | −0.0016 (pass 6) | −0.0024 (pass 6) | **72.3% — no gain at all** |

Five readings, all of them the record's own and all confirmed against it:

1. **Every arm improves on its own pool and none improves the held-out single pick.** The largest
   own-pool gain is +0.0645 with +12.4 points of acceptable share; the largest held-out gain by any
   arm at any pass is **+0.0083**, which is one scored pair of 141 and **does not survive the change
   of pooling** (the same pass is −0.0049 mean-pooled).
2. **No arm beats the incumbent on the held-out acceptable share.** The incumbent is 72.3%, the best
   any arm reaches is 73.0%, and most sit 1–2 points below.
3. **The short list is the one repeatable gain**: 74.5% against 72.3%, reached by #111 at pass 13 and
   reproduced by #114 at passes 12 and 18 under **both** poolings, with best-of-5 quality up 0.012 to
   0.022. Same effect as #68's, in a different family.
4. **The good/bad asymmetry is universal and explains the shape.** Held-out raw-table loss on
   *acceptable* candidates is **worse** than the incumbent's for every arm (+0.06 to +0.12) while on
   unacceptable candidates it improves (−0.10 to −0.16). The training data is 23.3% acceptable
   candidates against the held-out pool's 60.7%, and unacceptable candidates put 64.2% of their
   position pairs in the farthest bin — so "predict a large error" is a cheap transferable rule and
   discriminating among good candidates is the part that does not transfer. Every arm learned the
   cheap half.
5. **Training longer hurts.** #114's held-out raw-table loss worsens monotonically with passes
   (2.8647 → 2.8803 → 2.9476 at passes 6, 12, 18) while its own-pool numbers climb throughout.

**#112 is the one clear failure and it is instructive**: weighting each position pair by the true
value alone drives its held-out loss on unacceptable candidates to 3.1763 against the incumbent's
2.3905, far worse than any other arm, because discounting pairs the stage already calls bad removes
the only part it was getting right. That is what motivated #113's max form, which fixed the loss and
changed nothing about the pick.

**#117 is the only arm that tests whether the injection pathway can express anything the rest of the
stage cannot**, and at pass 6 it is behind the incumbent on everything: own-pool pick, held-out pick,
and it is the only arm in the project with **no** short-list gain. Its loss on acceptable candidates
is *worse* than the incumbent's (3.6795 against 3.4523) where every other arm improved it. The
pathway is demonstrably live — 21 of 21 selected tensors moved between passes 1 and 2 and 0
unselected tensors moved, and 19 of the 21 started at exactly zero, which rules out an inert
pathway. But the rate was inherited from arms training 103 tensors and the gradient scale on this
frozen architecture **was never measured**; the probe for it has not been re-run since the
architecture changed. Six passes at a rate chosen for a different parameterisation is not a test of
the hypothesis, and the record says so.

**Why this series exists** is the comparison that motivated it, and it points the opposite way from
section E. Sixteen earlier trimmed arms each have at least one pass read on the untrimmed 280-pair
pool — the input distribution inference actually uses — and read there, over 27 arm/pass passes:

| | incumbent | the sixteen trimmed arms, each at its own best pass |
|---|---|---|
| single pick, mean-pooled | 0.2505 | 0.2412 … 0.2607 — **7 of 16 above**, best **+0.0102**, worst −0.0093 |
| single pick, acceptable share | 30.7% | 28.2% … 31.8% — 7 of 16 above |
| best-of-5 quality | 0.2825 | 0.2872 … 0.3201 — **16 of 16 above** |
| best-of-5 acceptable share | 35.7% | 38.2% … 44.3% — **16 of 16 above** |

**The best of sixteen trimmed arms gains +0.0102 read on whole inputs, and #111, a plain untrimmed
arm, gains +0.0435 — four times as much**, with nine of the sixteen at or below the incumbent. The
eight trimmed arms with more than one pass barely move with further training (six gain +0.0002 to
+0.0050 from pass 10 onward, two lose), and the longest trimmed arm in the project, #91 at 55 of 60
passes, ends at 0.2461 on this pool, still below the incumbent — while its own held-out figure is
remarkably stable at +0.0066 at pass 32 and +0.0065 at pass 54, a quarter of the bar and flat across
22 passes. Training trimmed and deploying whole costs more than any objective change measured since.
And section E's matched-trim result is not in conflict with that: it says the same trimmed arms
*did* learn something, and that what they learned is trim-dependent and the trim is an artefact of
training, not a property of the problem — inference runs on whole examples, so a method that only
helps on trimmed inputs helps nobody.

**One caveat on this whole family, from the record, and it bears on everything above.** The held-out
pool's *acceptable* candidates are 99.7% from easy scored pairs, so **no acceptable-candidate metric
on that pool can see what these arms were built to improve** — and all 206 hard 15-blueprint scored
pairs are already inside the training pool, so **no held-out hard slice can be carved from this
data at all.** The instrument and the hypothesis do not overlap.

### P. The full-set untrimmed pair (#118, #119) — and the finding that closes the pool

#118 (`qjneze -> 7tc8bk`) is section O's control objective moved to the 853-example set, untrimmed,
12 passes. #119 (`5yetx3 -> kimt97 -> 3oerb5`) is #118 **plus** the per-pair weight max(true,
predicted) — one difference, nothing else. Measured on the 139 scored pairs left after dropping the
two whose example shares a similarity cluster with a training example, paired per pair:

| arm | pass | max-pooled delta | t | mean-pooled delta | t |
|---|---|---|---|---|---|
| #118 | 1 | −0.0019 | −1.42 | −0.0081 | −1.35 |
| #118 | 4 | **+0.0040** | +0.64 | −0.0023 | −0.55 |
| #118 | 5 | +0.0022 | +0.35 | −0.0001 | −0.04 |
| #118 | 10 | −0.0072 | −0.92 | −0.0066 | −1.09 |
| #118 | 12 | **−0.0178** | **−2.25** | −0.0191 | −1.96 |
| #119 | 5 | **+0.0049** | +0.82 | **+0.0010** | +0.34 |

**Nothing is significant except the damage.** At 139 pairs two-sided p < 0.05 needs |t| ≥ 1.977; the
only cell that clears it is #118 at pass 12, in the wrong direction. Every positive entry sits
between t = +0.34 and +0.82. #119 is the first arm in the project positive under **both** poolings at
the same pass, which is the only thing distinguishing it — #118's mean-pooled column is at or below
zero at all seven of its passes while its max-pooled column is positive at 4 and 5, so reading only
the max column would have made it look like a small win for two passes. That is why both poolings
are now reported for every arm.

On its own pool (280 pairs, incumbent 0.2501) #118 gains +0.0217 from pass 5 to 10 while losing
0.0094 held out over the same window, so **853 examples with dropout still overfit by pass 10–12**,
and "not enough examples" does not explain the earlier arms either.

**The acceptable share is not a resolvable column at this pool size.** The right paired test for a
binary outcome is the paired discordant-count test, and the counts are the whole story: across all
15 arm/pass/pooling cells measured, the **largest** discordant set is 3 scored pairs. With 3
discordant the exact two-sided floor is p = 0.25; with 2 it is 0.50. **No move in the acceptable
share on this pool can reach p < 0.05 unless at least 6 pairs change in the same direction, and none
has.** The 73.4% → 74.8% that looks like a gain is two pairs.

**And that closes the instrument, not just these two arms.** The per-pair standard deviation of the
single-pick quality is about 0.075 — it jumps discretely when the pick changes — so the paired
standard error at 139 pairs is about 0.006 and anything under |0.012| is unresolvable. Detecting
#118's pass-5 +0.0022 at 80% power would need about **6,500 scored pairs**. Running more arms against
this pool cannot settle anything; the measurement has to change before the next arm is worth
interpreting. The instrument the record names is cluster-wise two-way cross-validation over the
training pool, which would yield roughly 1,600 held-out scored pairs instead of 139. **It has not
been built.**

### Q. What is not in the table

- **The separately trained ranker** (the brief's section 5). A standalone 5.2M-parameter set-input
  model, not the scoring stage, so it is not a row here. Its relevance to this report is that it
  fails one step earlier than every arm above: handed the incumbent's score as an input feature, it
  scores **below** it in-sample — −0.0097 on its own fitted 975 pairs and +0.0006 on its fitted 676 —
  while its own ranking objective reaches a held-out soft rank correlation of +0.77. Passing one
  number through unchanged would have matched the incumbent. So "the splits are too hard" cannot be
  the explanation, and neither can transfer: there is no in-sample gain for a held-out set to fail to
  inherit.
- **An auxiliary correction model**, the only thing that has run since 2026-11-23: a
  10,629-parameter model over position-pair features predicting a correction to the frozen score,
  trained on CPU, 705 blueprints training against 15 held out on a single held-out example, 100
  passes asked, one pass recorded (loss 0.08344). Not the scoring stage; no selection number exists.
- **The 20-blueprint sibling-ranking experiment** described in the brief's section 8. **It has not
  launched.** The data stage closed on 2026-12-04 with three items still open. There is no training
  run for it, so there is nothing here to report beyond that — and the result that motivates it,
  that a table built from the true answers orders siblings at a median rank correlation of about
  0.89 where the model manages 0.37, is the only reason to expect a different outcome from the next
  arm than from the previous 120.

---

## Controls: which comparisons are actually matched

Of 120 arms, **31 sit in a genuinely matched pair or ladder** — same set, same depth, same trim, same
rate, one setting different. Everything else is either unique or differs in two or more ways. Listed
so the reader can see the whole set at once:

| comparison | variable | verdict |
|---|---|---|
| #43 vs #44 | one shared injection site vs four untied | matched, bit-identical start. Untying wins the ordering, loses the pick, widens the generalisation gap |
| #44 vs #45 vs #46 | no anchor vs 1e-3 vs 1e-2 on the whole stage | matched. 1e-3 is the only usable strength and it is −0.0105 held out |
| #50 vs #53 | trimmed vs untrimmed, same loss | matched on everything but the trim. Trimmed is far better in-sample and the gain is a label effect |
| #55 vs #56 | two position-dropout rate pairs | matched. Indistinguishable |
| **#63 vs #64** | **neither dropout nor anchor, vs both** | **matched. Favourable at passes 5 and 10, gone by 15** |
| #65 vs #68 | ranking term off vs on | **NOT matched** — also differs in examples per step. The project's best arm has no clean ablation |
| #88 vs #89 | ranking term off vs the z-scored form | matched. #89 worse in-sample, 0.0032 ahead held out at a best-of-15-passes figure |
| #85 vs #87 | the same pair at a higher rate | matched by design, **no results at all from either** |
| #92 vs #93 | rate 1e-4 vs 1e-3 | matched. Indistinguishable |
| #93–#95, #98, #99 | 15 → 18 → 20 → 53 → 68 trainable tensors | matched ladder. Flat across the whole ladder |
| #95 vs #96 vs #97 | low-rank 0 vs 4 vs 8 | matched. Both adapters are worse in-sample and flat held out |
| #98 vs #101–#106 | ranking-term weight 0 vs 25…300 | matched sweep. Every weight helps in-sample, none helps held out |
| #98 vs #108 | balancing off vs on | matched, but #108 ran 2 of 20 passes — **no read** |
| #111 vs #112/#113/#116/#117 | per-pair weight (two forms), dropout, injection-sites-only | matched, four ways. None beats the control held out |
| #111 vs #114 | the easy pairs added | **NOT matched** — the example set differs, so the two in-sample numbers are not comparable |
| #118 vs #119 | the per-pair weight on the full set | matched. #119 is the first arm positive under both poolings at one pass, at t = +0.82 |

**Arms with no control at all, and this is itself a finding.** The 30-example lineage (#5) — the
project's largest in-sample effect, 140 passes — had no held-out pool configured in any of its seven
segments; its transfer failure was *assumed* for nine days and then measured once, after the fact,
from one stored state. The 97-example lineage (#82, #84) — 150 and 55 passes, the largest in-sample
effect at that scale — has **no held-out number of any kind**, and its three 5-pass siblings (#79–#81)
that differ only in the split and balancing settings produced no result files, so the one setting the
project's standing rule is about has never been read even in-sample. The whole 18-pair era (#11–#42,
32 arms) has a control pool so small that its measured standard error exceeds every effect in it.

---

## Trust: the known defects, and which runs they reach

**1. The two-interchangeable-copies label defect** (the brief's section 6 and the note added today).
Where an example contains two chemically identical parts, the stored true answer fixes them in one
arrangement and never varies it per candidate; on some blueprints that arrangement is the wrong way
round, so every candidate is measured against a part sitting in the other copy's place. Measured
directly on 2 of 10 examples: candidates sit 6.60–8.41 distance units from the stored answer as
stored and 0.64–5.42 with the copies exchanged, and the exchange verdict agrees with the
per-candidate records on 75 of 75 units. **The same stored answers feed the training loss**, so any
arm trained on an affected unit supervised the raw table against the wrong copy's geometry, silently.
**Exposure is not established.** The figure quoted for it — 1,158 of 18,400 checks across 54 of 368
examples — is a *different* audit's number and is superseded; see the next section. What is on disk
is a mapping audit finding **1,095 of 18,400 candidate-level checks disagreeing, across 52 of 368
examples**, where the per-example assignment of which two parts are scored disagrees with the
per-candidate one. Those two defects are related but not the same quantity, and the second is an
upper bound on nothing in particular.

Which arms are reached, by set: **52 of 853** for every arm on the current full set (all of
`E853`/`FS853`, 44 + 5 arms), **52 of 501** (`EARLY501`), **52 of 488/487** (`F488`/`F487`), **52 of
368** (`W368`), **30 of 180** (`H180`/`H180+`), **18 of 97** (`HD97`), **10 of 30** (`O30`), **3 of 9**
(`L9`), and **1 of 1** for the single-example arm #83. **No arm excluded them.** Every skip list in
the record names examples dropped for memory reasons or for one unresolvable mapping; the audit wrote
an exclusion list of 52 and it was never used in a launch.

The reach differs by loss term, and this matters:
- The **raw-table term's mask** comes from the static per-example assignment, so on those examples it
  may be masked to the wrong pair of parts for some candidates. This touches **every arm**, since
  every arm trains that term except the 17 that switch it off.
- The **centred-squared-difference term's target** was deliberately built through the per-candidate
  resolution, so it does *not* inherit the static assignment. Those 54 arms are reached through the
  raw-table mask only.
- The **z-scored form's** target is thresholded quality, which is a per-candidate label and carries
  the copy-exchange defect directly rather than through the mask.

**2. The trim leak** (the brief's section 7). Every trim rule used in training reads the true answer:
the true-answer window directly, the 256-position pool through both the anchor-eligibility test and
the nearest-position selection, the position mask through the forced-in true contacts. **99 of the 120
arms trained trimmed** and carry it; only 21 trained whole and do not. The leak does not invalidate a
*training* trim on its own — the upstream pipeline does the same and evaluates whole — but it makes
every trimmed-input *evaluation* undeployable, which is why the only two trimmed evaluations in the
record (section E) are labelled diagnostics rather than results, and why the two attempts to rebuild
the trim without labels were run and came back negative.

**3. The input mismatch between training and evaluation.** Every selection number in the table was
measured on whole examples. Ninety-nine arms trained trimmed. For the 256-position-pool arms the
gap is large (a median 41.5% of positions in training against 100% in evaluation) and the one
measurement that quantified what it costs — section E's four-pass matched comparison — found the
*same stored state* moving from −0.0087 to +0.0733 in-sample purely on the input. So for every
trimmed arm the held-out number in the table is a lower bound on what the arm learned and an upper
bound on nothing; it is, however, the number that matters, because deployment is untrimmed.

**4. Stopping.** Of the 120 arms, **86 were stopped by a signal or exited with an error** rather than
finishing, and the project's own note on its best arm is that neither of its first two segments
"stopped for a result". Thirteen arms died in pass 1. Only 34 ran to the length they declared, and
45 reached or passed the pass count they asked for.
So for most arms the last-pass figure is where the process ended, not where the arm converged — and
in the three families where a long run *was* completed (#5 at 140 passes, #82 at 150, #83 at 200) the
long run either has no control, no held-out number, or no result at all.

**5. Stored states.** 112 of 349 run directories still hold at least one stored state, so most arms
cannot be re-measured without retraining. The project's best arm's only candidate control (#65) is
among those with nothing on disk, which is why its missing ablation has to be a fresh run.

**6. What "not measured" means in the table.** 82 of the 120 arms have at least one delta that can be
quoted against a recomputed incumbent; **38 do not.** Of those 38, 30 were never evaluated at all and
8 wrote result files with no recomputed incumbent in them, so no paired delta can be formed. Separately,
**11 run directories hold a completed sharded evaluation whose aggregate was never written to a result
file** — the untrimmed hard-set family is largely in that state, which is why its numbers in section O
are quoted from the project's prose record rather than reconstructed. "Not measured" in the table
therefore means "no aggregated result file", not "never run".

---

## Where the record and the files disagree

Everything above distinguishes what the project's own records state from what I reconstructed out of
each run's argument file, its log and its result files. In five places the two do not agree, and
each disagreement is itself a finding.

**1. The best arm's held-out curve does decay, and the record says it does not.** The project's
ranking of all 53 arms with rows on the leak-free pool states of #68 that "it is the only arm whose
held-out curve does not decay — twenty-one scored passes above the incumbent". Its own result files,
read pass by pass on the 141-pair pool, give:

| passes | result |
|---|---|
| 1–18 | **above the incumbent at every one of 18 scored passes**, +0.0017 to +0.0110 |
| 20 | −0.0007 |
| 22–34 | **below the incumbent at 12 of 13 passes**, worst **−0.0285** at pass 24, −0.0160 at pass 32 |

The record was written while passes 22–30 were in flight and was never updated; passes 31–34 landed
later in a resumed segment. So the claim is true of the window it was written in and false of the
arm. Three consequences: the arm's decay is as deep as the one cell the record flags as significant
damage (#118's −0.0178 at pass 12); its best pass is a maximum over 34, which is a wider selection
than the 21 the record assumes; and the project's best-arm ranking, which is the basis for choosing
what to run next, rests on a window that its own files have since closed.

**2. The same arm's headline number comes from a 139-pair pool and its result files hold the
141-pair one.** The record's +0.0164 at pass 16 is computed on the 139 pairs left after dropping one
example that shares a similarity cluster with a training example; the result file for that pass, on
all 141, gives **+0.0097**. Both are correct and they are routinely quoted interchangeably.
**Dropping 2 of 141 scored pairs moves the headline delta by +0.0067** — larger than the entire
effect of most arms in the table, and about one standard error. Any comparison between an arm quoted
on 141 and an arm quoted on 139 is invalid, and three arms in the project's own comparison tables
are quoted on 139 while most result files are on 141.

**3. The one favourable matched control pair was decided and the decision was never recorded.** The
record's entry for #64 reads "+0.0083 at pass 10 against its control, not yet a result; pass 15 and
pass 20 decide it." Pass 15 exists (+0.0033), pass 20 exists (+0.0029), and the lower-rate
continuation runs to pass 50 (+0.0049 at pass 35, +0.0026 at pass 50). All of them are inside the
noise and the entry still reads "not yet a result". **The project's single favourable matched
comparison was resolved by its own files, against the arm, and the record still carries the
favourable reading.**

**4. The label-defect exposure figure in circulation is superseded, and two files in the codebase now
disagree with each other.** The figure quoted today — 1,158 of 18,400 checks across 54 of 368
examples — came from an audit that compared two part-assignments **as ordered pairs**. The script
that produced it now carries its own retraction in a comment: compared as ordered pairs it reported
a disagreement "that does not exist", and the correct comparison treats the pair as unordered, which
is what revealed the error. The audit on disk, rewritten and dated later, reports **1,095 of 18,400
across 52 of 368 examples**, and it wrote an exclusion list holding exactly those 52. A **second**
analysis file still asserts the 1,158/54 figure as "genuine disagreement, not ambiguity", and the
note added today quotes it as "the existing audit". Meanwhile a third file records that a different
join defect was "wrong on 3,154 of 36,900 rows (8.55%) across 52 examples". Three figures, three
files, one quantity, and the one most often quoted is the one its own author retracted. **None of
this changes any arm's number** — no arm excluded the affected examples under any of the three
figures — but a reader told "1,158 of 18,400" is being given a number the codebase has withdrawn.

**5. The hourly live-results block is stale by six weeks.** The project's experiment log carries an
auto-refreshed results block, regenerated hourly and last committed today. It still reports the three
487-example arms of section D as the current state and describes #63 as the running arm. The last
training pass of any kind finished 2026-11-23. The refresh is running; what it refreshes has not
changed. A reader taking that block as current would be eleven families behind.

**Two smaller mismatches, both benign and both worth stating** so the same numbers are not read as
conflicting: the three-way within-blueprint weight comparison (#34/#35/#36) is quoted in the record
as +0.0116 / −0.0073 / −0.0219, which are means over eight settled passes; the best-pass figures in
my table for the same arms are +0.0133 / −0.0033 / −0.0088, which agree in sign and ordering and are
a different statistic. And the 30-example lineage is described as 138 passes; the furthest pass in
any segment's log is 140 and the scored state is pass 136.

---

## Genuinely unresolved

**Evaluation sets that cannot be established from the files.** Four arms, named as the brief requires:

- **#1 (`9mfb4y`), #2 (`amucyf`), #3 (`425fct`)** — each wrote result files for 92 scored pairs at
  100 blueprints, and the pool those pairs come from is **recorded nowhere**: not in the argument
  file, not in the result files, not in the log. The depth of 100 blueprints matches no pool in use
  since, and the files carry no recomputed incumbent, so no delta can be formed. Their evaluation
  set is **not recorded**, and I have not inferred it from the era.
- **#10 (`e4tvxe -> f8rqck`)** — one segment's argument file leaves the evaluation-set field empty.
  Its evaluation set is resolvable only by inheritance from the parent segment it resumes (the
  18-pair held-out pool). That is an inference, flagged as one.

Separately, **one run directory carries result files and no argument file at all** (a near-ties
probe), so nothing about what it trained can be established; it is not among the 120.

**Things no run in the record can answer:**

1. **Whether the ranking term helps.** The project's best arm has no clean ablation, and the only
   dense candidate differs in a second setting and has no stored states, so the control has to be a
   fresh run. The trim, the ranking term and the injection sites are confounded in that arm —
   separating them is three arms, not one.
2. **Whether dropout or the start-weight anchor produced the one favourable matched pair.** They were
   deliberately put in the same arm. The anchor's measured gradient share was under 1% throughout, so
   dropout is the likelier cause, but that is an inference from a gradient norm and not a measurement
   of the effect. A dropout-only arm and an anchor-only arm would settle it; neither exists.
3. **Whether the 97-example family generalises.** 150 passes, the largest in-sample effect at that
   scale, a held-out pool configured for every segment, and **no held-out result file was ever
   written.** It is the largest block of compute in the record with no statement about
   generalisation attached.
4. **Whether the class balancing helps.** It is on in 33 runs, has never been on in any arm with a
   held-out number worth quoting, and the one arm in the clean trainable-set ladder that turned it on
   ran 2 of 20 passes. The project's standing rule says it is always on; the record says it has
   almost never been read.
5. **Whether the z-scored classification form works.** The matched pair designed to test it (#85
   against #87, 50 and 24 passes) produced **no result files at all**, and the one pair that did
   (#88 against #89) splits: the form is worse than its control in-sample and ahead of it only on a
   best-of-fifteen-passes held-out figure, 0.0032 apart against a 0.006 standard error.
6. **Whether the injection pathway can express anything.** The one arm that isolates it ran six
   passes at a rate inherited from a different parameterisation, and the gradient-scale probe has not
   been re-run since the architecture changed. The record calls this an optimisation statement, not an
   architectural one, and that is the right reading.
7. **Whether the in-sample-to-held-out gap is overfitting or distribution shift.** The two candidate
   stories have been separated once, in the position-dropout family, and the answer there was
   *neither*: both pools went flat together while the weights kept moving and the gradient tail grew.
   The cause named as untested in that analysis was never probed.
8. **Whether any of this is measurable on the current evaluation pool.** Measured, not argued:
   paired standard error 0.006 at 139 pairs; nothing under |0.012| resolvable; the acceptable share
   needs 6 pairs to flip for significance and the largest discordant set ever observed is 3;
   detecting the effect sizes the arms produce at 80% power needs about 6,500 scored pairs; and the
   pool's acceptable candidates are 99.7% from easy scored pairs, so the metric cannot see the thing
   the arms are built to improve. **This is the one item on this list that no further arm can
   resolve, and every other item depends on it.** The replacement instrument has been specified and
   not built.
9. **Whether the label defect changes any of it.** Between 1,095 and 3,154 units are affected
   depending on which of three figures is right, no arm has ever excluded them, the exclusion list
   exists and has never been used in a launch, and the one measurement made directly found the
   defect's verdict correct on 75 of 75 units of an affected example. The raw-table mask inherits it
   on every arm; the centred-squared-difference target does not; the z-scored form's target carries
   it directly.

---

## Provenance

Every number in this file comes from one of four places, and the sections state which:

1. **The project's results record**, read in full — 27 numbered sections. Trusted over anything
   reconstructed, and the source for sections B, C, D, E, F, G, I, J and P, and for the loss
   definitions.
2. **Two standing prose records** — the untrimmed-series results and the per-arm notes — the source
   for sections O and the arm-letter mapping, which exists in no central index.
3. **Per-run argument files (349), logs, and result files**, inventoried programmatically, never by
   hand: the source for every row of the table, for all pass counts, trim settings, trainable-tensor
   counts, evaluation sets and both delta columns, and for the five disagreements above.
4. **The argument-parser help text and the loss implementation**, for the exact form of each loss
   and for which settings take a gradient.

What I did not do: no process was signalled, no device was used, nothing was launched, no existing
file was changed, and nothing was deleted. Pass counts are taken as the maximum pass number in a log
rather than a line count, because all three workers log each pass and a count triples it.
Trainable-tensor counts are read from each log's own report rather than from the argument file, where
the field is zero or absent in most runs. Membership counts in example sets are read with a proper
parser rather than by splitting on commas, because those files carry a header and a leading column
and splitting gives a wrong count — it gave one here, and the corrected figures are the ones above.
