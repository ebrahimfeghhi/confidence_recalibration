# The correction head: what it is, and every choice the brief left open

`paper_v2/correction_head.py` — model, dataset, losses, train loop, CLI.
`paper_v2/test_correction_head.py` — 28 unit tests, runnable without the cache.

The point of the probe is not to get a good number. It is to decide **what a full-scale cache
should store**, by finding the smallest input set that still fits. Everything below is organised
around keeping that question answerable.

---

## 1. What is implemented, exactly as specified

Per record (one interface × one candidate pose):

| stage | what it does |
|---|---|
| pair inputs | for every ordered cross-chain pair (i,j), **both directions**: `s[i,j]`, `E[e]`, `sd[e]`, distance (optional), the 64-bin distribution |
| shared MLP | same weights for every pair → a vector and a scalar importance |
| pooling | softmax over importances, weighted average → one vector per record |
| final layer | (vector, n_i, n_j, frozen score) → scalar correction |
| output | `final = frozen + alpha * correction` |

The final layer's weight **and** bias are zeroed, so the correction is `0.0` exactly — not
approximately — and an untrained head reproduces the frozen model bit for bit. The test asserts
`torch.equal`, not `allclose`. A second assertion checks the zeroing did not freeze the head
permanently: the first optimiser step must move the correction (it does, because the final layer's
own weight gradient is the pooled vector, which is nonzero).

The frozen score is reproduced from the stored bins as a sanity check
(`--sanity-check`): on real cache files `max|repro − stored| = 2.3e-05`, which is fp16 storage
error and nothing else.

---

## 2. Decisions the brief left open

### 2.1 `L_abs` is Huber, not MSE — and it is in tension with the goal

DockQ on this set is massed near 0 with a thin high tail. Under squared error the handful of
high-DockQ records set the gradient for everything. Huber (`--huber-beta 0.1`) keeps them in the
loss, unlike a threshold, while bounding their pull. `--abs-form {huber,mse,none}`.

It is `F.huber_loss(delta=beta)`, **not** `F.smooth_l1_loss(beta=beta)`. The two differ by a
factor of `1/beta`: at `beta = 0.1` smooth_l1 is 10× the Huber of the same delta and its
small-residual gradient is 5× MSE's, which would have silently rescaled `--lambda-rank 1.0` by
ten and contradicted the paragraph above. (Caught in review; the first version used smooth_l1.)

**The tension, stated rather than resolved quietly.** The frozen score is *not* DockQ-calibrated,
so driving `score → DockQ` in absolute terms asks the correction for a large, mostly target-level
shift — which is precisely the across-target calibration the head is supposed to leave alone. The
brief asks for both. `--abs-form none` runs the rank term alone as the control, and every reported
metric (Spearman, selected DockQ) is rank-based, so the comparison survives either choice.
**This one is worth a decision before the real arms run.**

### 2.2 `L_rank`: logistic, gap-weighted, temperature 0.05

`weight = |ΔDockQ|`, `per_pair = softplus(−Δscore·sign / tau)`, normalised by `Σ weight`.
`--rank-form margin` is the alternative. Why no threshold is in the comment in the code and in the
test name: a hard 0.1 gap would discard 83.6% of within-seed pairs and 43% of seeds entirely, and
the median within-seed `|ΔDockQ|` is 0.020 — that regime is not noise, it is where per-seed top-1
selection actually operates.

`--rank-tau 0.05` is a real hyperparameter, not a hidden normalisation: within-seed score
differences are of order 0.01, so `tau = 1` would put every pair in the flat part of the logistic.
It is on the CLI and printed, so it can be swept.

**Exact ties are dropped** (`|ΔDockQ| > 0`, strict). A tie has no worse candidate to rank lower, so
it carries weight zero either way; this is the only thing the filter removes at
`--rank-min-gap 0`, and it is not a quality threshold. A 1e-6 gap survives, and a test asserts it.

A test pins the weighting down numerically: two seeds, one pair each, all scores equal, gaps 0.40
and 0.01 → the gradient ratio is **exactly 40**, the gap ratio. A threshold would make it 1 or ∞.

### 2.3 A direction flag on each pair — mine, not the brief's

PAE is asymmetric and both directions go through the *same* shared MLP, so without a flag the MLP
cannot tell `i→j` from `j→i` and the pooled vector is forced to be symmetric in a quantity that is
not. It is one extra input column, on by default, `--no-direction-flag` to measure the choice
rather than assume it.

### 2.4 Summaries are always computed at the **full 64 bins**

Even under `--bins 32` / `--bins 16`. This is what makes the `--bins` ablation answer its question —
"beyond s/mean/spread, does the *shape* matter, and at what resolution" — instead of confounding
the loss of shape with a degradation of the summaries.

*The brief is self-contradictory here and I read it one way:* it lists five pair inputs, says "the
first four are computed from the full 64 bins", and then says distance (the fourth) comes from
coordinates. I read it as the first **three** from the bins, distance from coordinates.

### 2.5 `optimal16` is my construction

The brief names only `optimal32` (0–19 singly, 20–35 in twos, 36–63 in sevens = 32), which is
implemented exactly and asserted group-by-group in a test. `--bins 16` needed *something*, so
`optimal16` follows the same principle at half the budget — fine where `w(e)` is steep, one bucket
for the flat tail: 0–9 singly, 10–19 in twos, 20–63 as a single tail bin = 16. `uniform32` and
`uniform16` are the stride controls for both. `--bin-scheme NAME` overrides `--bins`.

Every scheme is a named table of `(start, stop)` groups, and `merge_matrix` asserts each input bin
lands in exactly one group, so merging adds probabilities and total probability is preserved by
construction.

### 2.6 `--near-only K`: what "nearest" means without distances

It keeps the distribution for the K nearest partners of each row and zeroes it elsewhere; the
**summaries survive for the dropped pairs**, which is the point — the ablation asks whether the
distribution is needed everywhere or only up close. "Nearest" is the true distance when distances
are on, and otherwise `E[e]`, the cache's only proximity signal. A `near_kept` flag rides along so
the MLP is not forced to read an all-zero distribution as a confident one.

### 2.6b The frozen score is an input to the final layer

The brief specifies it, and the architecture diagram draws it as its own arrow. Worth being
explicit about what it buys the head: because the final layer sees `frozen` as a feature, it can
learn a global affine rescale of the frozen score (a weight of 0.5 on that column gives
`score = 1.5 × frozen`). That is in tension with "leave the across-target calibration alone" in
the same way `L_abs` is. It is kept because it is specified, and because `--alpha` bounds how far
it can go; the frozen baseline is printed on the same split every epoch so a drift is visible.

### 2.7 Sizes enter as `log1p`

`--size-feature {log,raw}`, default `log`. Token counts are in the hundreds; feeding them raw into
a linear layer makes the first steps badly scaled. The raw option exists so the choice is
measurable. Flagged because it is a scaling decision the brief did not specify.

### 2.8 `--max-pairs 4096`, one subset shared across a seed's candidates

A record carries up to `2·n_i·n_j = 151,200` ordered pairs on this set (median 53,250). Training on
all of them is not affordable, so pairs are subsampled.

**The subset is drawn once per (interface, seed) file and reused for all 15 candidates.** Sampling
independently per candidate would make a within-seed comparison partly a comparison of two
different pair subsets — exactly the signal the rank loss is meant to read.

The subsample is drawn **before** the features are built, and the gather runs on the stored fp16
array. The first version built the full `[15, 2·n_i·n_j, D]` tensor and sliced it afterwards: on
the largest cached interface (8u4q_BC, 219 × 632 tokens, 276,816 pairs) that peaked at **3.81 GB
of RSS to return 17 MB**, with up to four such loads in flight across workers. After the fix the
same call peaks at **1.34 GB**, nearly all of it the two fp16 blocks the npz hands over whole.
(Caught in review.)

`--near-only` is the exception that still touches the full matrix: ranking a row needs the whole
row. It computes `E[e]` one pose at a time, so the fp32 cast is never materialised for more than
one pose, then subsamples.

At eval time the holdout uses the SAME `--max-pairs` as training, and `--eval-chunk N` only chunks that already-sampled set to bound peak memory. This coupling is deliberate, not an oversight: a softmax-weighted average over pairs depends on how many pairs it is averaging, so scoring on every pair after training on a subsample would be a distribution shift and would bias the held-out numbers. Do not add a separate `--eval-max-pairs`.
matches the one-shot path and is order independent; review separately confirmed agreement to
1.9e-6 over 300 randomised trials covering leading padding, trailing padding and fully-masked
chunks.

### 2.9 `--overfit N` takes whole groups

The rank term is defined on within-seed pairs, so half a group would train a different objective
than the one being tested. Groups are added until the record count reaches N; the **actual** count
is printed rather than assumed. `--weight-decay` is forced to 0 in this mode.

### 2.10 `--shuffle-within-seed` permutes training labels only

DockQ is permuted inside each training (interface, seed); the marginal distribution, the group
sizes and every input are untouched, and held-out labels are left true. A head that still drives
training loss to ~0 has shown it can memorise 15 numbers per group, not that it read geometry.

### 2.11 Distances are a stub that raises

The cache stores none. The hook `load_distances()` raises with the three places they would come
from (`poses_extra` samples 100–104, `poses_extra2` 105–109, cif for 0–4) and tells the caller to
pass `--no-distance`. Three sources with three index conventions is not a cheap hook, and the first
ablations are specified to run without it.

---

## 3. Evaluation

Held out by **whole structure** (`split_by_structure`), never by interface or candidate: 82% of
structures carry more than one interface and they share a context, so an interface split would put
the same context on both sides. A test builds a two-interface structure and asserts across eight
split seeds that no structure lands on both sides.

Reported on held-out, **always beside the frozen model's own numbers on the same split**:

- Spearman of score vs DockQ, pooled
- Spearman within each seed, averaged over seeds
- **Selected DockQ** — the true DockQ of the top-1 candidate per seed
- the oracle (best available DockQ per seed), for context on the headroom

Selected DockQ is reported separately because it moves differently from correlation. A test
constructs exactly that case: within-seed ρ falls while the top-1 pick is unchanged.

**The two arms' within-seed means are taken over the same seeds.** A seed whose scores are all
equal has no Spearman, and that can happen for one arm and not the other — so differencing the raw
means would subtract averages over different subsets. `report()` intersects the two sets and
prints how many seeds the comparison rests on. (Caught in review.)

`--check-repro` asserts inside the loader that the stored bins reproduce the stored ipTM. It is
off by default because it roughly doubles the per-group read.

---

## 3b. Four bugs an independent review found, now each with a test

1. **The cache glob caught the writer's in-flight files.** `pae_cache.py` writes
   `<iface>__<seed>.tmp.npz` and then `os.replace`s it, so a plain `*.npz` glob picks up
   half-written zips while the job runs — `parse_cache_name` died on `"500013.tmp"`, and
   `--sanity-check` `np.load`ed a truncated file. `cache_files()` now filters them.
2. **A zero loss with no `grad_fn`.** Both `abs_loss(form="none")` and the empty-rank-pair
   fallback returned `score.new_zeros(())`; when both fire, `loss.backward()` raises. Not
   hypothetical — **9 of the 1,083 cached groups have all 15 DockQ identical**, so the documented
   `--abs-form none` control arm crashed on them. Both now return `score.sum() * 0`.
3. **The 3.8 GB peak**, above.
4. **`merge_matrix` validated rows but not columns or span.** `merge_matrix("optimal32", 32)`
   returned six all-zero groups, and `optimal16` at 32 bins passed outright because its tail group
   `(20, 64)` was silently *clipped*. Both are now errors: the tables are written for 64 bins and
   say so.

## 4. What the tests cover

The five the brief asked for, plus the regressions that would otherwise cost a training run:

1. zero-init gives **exactly** the frozen score (bitwise), and still learns
2. permutation invariance over pairs — on a head with a *non-zero* final layer, because with the
   zeroed one every output is 0 and the test would be vacuous
3. the pairwise loss sign, in both forms, plus the gradient direction, plus the 40× gap-weight ratio
4. bin merging preserves total probability for all five schemes, and `optimal32` matches the table
   group by group
5. the frozen score from the bins vs an **independent numpy spelling** (so a shared bug cannot pass)
   and vs the real stored `iptm` (skipped if the cache is absent)

plus: every `--inputs` combination changes the input width and still runs end to end; `--near-only`
actually zeroes something and keeps the right pairs; padding never leaks into a score; the chunked
eval pool matches the one-shot pool; the shuffle control keeps the marginal and never crosses
seeds; the train loop drives loss down and `report()` prints finite numbers for both arms; and one
real cache file loads all the way through the feature pipeline.

Added after review: the `.tmp.npz` filter; the all-tied group that used to break `backward()`;
the bin-count guard; that a gathered pair subset equals the same rows of the full build; that
**one pair subset is shared by all 15 candidates** (the invariant the sampling design rests on,
previously untested); that `load_group` gives ab_ag direction 0 and ag_ab direction 1 on a real
file; that `collate_groups` keeps labels aligned with features; and that `report()` compares the
two arms over the same seeds.

```
28/28 passed
```

---

## 5. Running it

```bash
PY=/home/ebrahim/Protenix/.venv/bin/python

# round-trip the frozen score from the stored bins (read-only)
$PY -I paper_v2/correction_head.py --sanity-check      # worst |repro - stored| = 2.3e-05

# experiment 1: does it overfit at all, and is it capacity?
$PY -I paper_v2/correction_head.py --overfit 300 --epochs 100 --inputs summaries,bins
$PY -I paper_v2/correction_head.py --overfit 300 --epochs 100 --inputs summaries,bins \
      --shuffle-within-seed                       # the control

# experiment 2: which ablation still fits
for I in summaries "summaries,bins"; do for B in 64 32 16; do
  $PY -I paper_v2/correction_head.py --overfit 300 --epochs 100 --inputs "$I" --bins $B \
        --out paper_v2/abl_${I//,/+}_$B.json
done; done
$PY -I paper_v2/correction_head.py --overfit 300 --epochs 100 --inputs summaries,bins --near-only 8

# held-out evaluation, frozen baseline printed on the same split every time
$PY -I paper_v2/correction_head.py --epochs 60 --holdout-frac 0.25
```

Defaults are CPU and `--workers 2`; nothing touches a card unless `--device cuda` is passed.
