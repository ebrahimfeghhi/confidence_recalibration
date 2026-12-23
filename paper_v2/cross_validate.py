#!/usr/bin/env python
"""5-fold cross-validation over EXAMPLES for the correction head.

WHY FOLDS AND NOT A SECOND SPLIT. One random 40/10 split of these 50 examples produced two halves
that behave qualitatively differently: the frozen score's selection gain was +0.0052 on the
training examples and +0.0912 on the held-out ten, while agreement went the other way, +0.1570
against +0.1063. A single held-out number therefore carries far less information than its record
count suggests. Folds fix this by construction: every example is held out EXACTLY ONCE, so the
result is 50 paired per-example comparisons instead of one draw of 10.

A PARTITION, NOT FIVE RANDOM DRAWS. Five independent random holdouts would test some examples
twice and others never, and the per-example table would silently weight the repeats. The folds
here are a permutation cut into N blocks, so each example appears in exactly one test fold.

FIXED EPOCHS, NO CHECKPOINT SELECTION. Choosing a checkpoint on a fold's own test set is how a
cross-validation result becomes optimistic, and it is the one thing folds cannot protect against.
Every fold trains for the same fixed number of epochs and the FINAL epoch is what gets pooled.

POOLED AT THE RECORD LEVEL. The headline is a ratio of sums, so averaging five fold-level gain
fractions would weight a fold by nothing in particular. The folds' per-record predictions are
concatenated and the ratio is taken once over all of them.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import correction_head as CH                                            # noqa: E402


def fold_examples(examples, n_folds, seed):
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(sorted(examples)))
    return [sorted(perm[i::n_folds]) for i in range(n_folds)]


def gain_fraction(d, col):
    """Ratio of sums over groups. A group with no spread contributes 0 to both sums."""
    num = den = 0.0
    for _, v in d.groupby("group", sort=False):
        mu = v.quality.mean()
        num += v.quality.iloc[v[col].to_numpy().argmax()] - mu
        den += v.quality.max() - mu
    return (num / den if den > 0 else float("nan")), num, den


def partial_within(d, col):
    """Within-group correlation of `col` with quality AFTER removing agreement from both.

    THE REPORT RULE: never a positive gain fraction without this beside it. Agreement alone wins
    +0.1521 on these examples against the frozen score's +0.0195, and the frozen score's own
    within-group behaviour is mostly agreement wearing a different label -- agreement explains
    12.2% of its within-blueprint variance against quality's 2.0%. So a head can post a positive
    gain fraction purely by tracking agreement more closely, which is not a new capability: that
    signal is already free. Residualising both score and quality on agreement inside each group
    and correlating what is left is the number that says whether anything NEW was learned.

    Reuses correction_head._partial_within rather than reimplementing it, so the folds and the
    per-epoch tables cannot drift apart in how they define it.
    """
    by = {}
    for i, k in enumerate(d["group"].to_numpy()):
        by.setdefault(k, []).append(i)
    by = {k: np.asarray(v) for k, v in by.items()}
    return CH._partial_within(d[col].to_numpy(dtype=float),
                              d["quality"].to_numpy(dtype=float),
                              d["agreement"].to_numpy(dtype=float), by)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0)
    ap.add_argument("--work-dir", required=True, help="per-fold logs and dumps land here")
    ap.add_argument("--only-fold", type=int, default=-1, help="run just this fold index")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exclude-examples", default="")
    ap.add_argument("rest", nargs=argparse.REMAINDER,
                    help="everything after -- is passed through to correction_head.py verbatim")
    a = ap.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)
    passthrough = [x for x in a.rest if x != "--"]

    import glob
    ex = sorted({os.path.basename(f).split("_")[0]
                 for f in glob.glob(os.path.join(a.cache_dir, "*.npz"))})
    drop = {x.strip() for x in a.exclude_examples.split(",") if x.strip()}
    ex = [e for e in ex if e not in drop]
    folds = fold_examples(ex, a.folds, a.fold_seed)
    print(f"{len(ex)} example(s) -> {a.folds} fold(s) of "
          f"{[len(f) for f in folds]}; excluded {sorted(drop) or 'none'}")
    for i, f in enumerate(folds):
        print(f"  fold {i}: {' '.join(f)}")
    if a.dry_run:
        return 0

    dumps = []
    for i, held in enumerate(folds):
        if a.only_fold >= 0 and i != a.only_fold:
            continue
        dump = os.path.join(a.work_dir, f"fold{i}_heldout.csv")
        log = os.path.join(a.work_dir, f"fold{i}.log")
        dumps.append(dump)
        if os.path.exists(dump):
            print(f"fold {i}: {dump} exists, skipping")
            continue
        cmd = [sys.executable, "-I", os.path.join(HERE, "correction_head.py"),
               "--cache-dir", a.cache_dir,
               "--hold-examples", ",".join(held),
               "--dump-heldout", dump,
               # PER FOLD, so every diagnostic can be recomputed offline from any fold without
               # retraining it. The control had none of these and that is exactly why its
               # training-side numbers are unobtainable.
               "--dump-train", os.path.join(a.work_dir, f"fold{i}_train.csv"),
               "--save-checkpoint", os.path.join(a.work_dir, f"fold{i}.pt"),
               "--out", os.path.join(a.work_dir, f"fold{i}.json")]
        if drop:
            cmd += ["--exclude-examples", ",".join(sorted(drop))]
        cmd += passthrough
        print(f"\n=== fold {i}/{a.folds-1}: holding out {len(held)} example(s) ===", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT)
        if rc != 0:
            print(f"FOLD {i} FAILED rc {rc}; see {log}")
            return rc
        print(f"fold {i} done -> {dump}")

    have = [d for d in dumps if os.path.exists(d)]
    if len(have) < a.folds:
        print(f"\n{len(have)} of {a.folds} fold(s) present; not pooling yet")
        return 0

    d = pd.concat([pd.read_csv(x) for x in have], ignore_index=True)
    print(f"\nPOOLED over {a.folds} fold(s): {len(d):,} record(s), "
          f"{d.example.nunique()} example(s), {d.group.nunique()} group-pair x blueprint")
    rows = []
    for ex_, g in d.groupby("example"):
        r = {"example": ex_, "recs": len(g)}
        for col in ("frozen", "agreement", "score"):
            r[col], r[col + "_n"], r["den"] = gain_fraction(g, col)
        r["partial"], r["partial_n"] = partial_within(g, "score")
        r["partial_frozen"], _ = partial_within(g, "frozen")
        rows.append(r)
    t = pd.DataFrame(rows).sort_values("den", ascending=False)
    print(f"\n{'example':<9}{'recs':>6}{'oracle':>8}{'frozen':>9}{'agree':>8}{'head':>8}"
          f"{'head-agree':>11}{'partial':>9}")
    for r in t.itertuples():
        print(f"{r.example:<9}{r.recs:>6}{r.den:>8.2f}{r.frozen:>9.3f}{r.agreement:>8.3f}"
              f"{r.score:>8.3f}{r.score-r.agreement:>+11.3f}{r.partial:>9.3f}")
    print()
    for col, lbl in (("frozen", "frozen score"), ("agreement", "agreement"), ("score", "HEAD")):
        gf, num, den = gain_fraction(d, col)
        print(f"  pooled gain fraction, {lbl:<13} {gf:+.4f}   "
              f"(per-example mean {t[col].mean():+.4f} +/- {t[col].std()/np.sqrt(len(t)):.4f})")
    # POOLED PARTIAL CORRELATION, printed next to the pooled gain fractions so a positive gain
    # cannot be read without it.
    pw_h, n_h = partial_within(d, "score")
    pw_f, n_f = partial_within(d, "frozen")
    print(f"  pooled partial corr,   HEAD          {pw_h:+.4f}   over {n_h} group(s)")
    print(f"  pooled partial corr,   frozen score  {pw_f:+.4f}   over {n_f} group(s)")
    print(f"  {'':22} (agreement removed from both score and quality within each group; "
          f"a positive gain fraction with a partial at or below the frozen score's is agreement "
          f"being retraced, not a new signal)")
    try:
        from scipy.stats import wilcoxon
        for ref in ("frozen", "agreement"):
            w = wilcoxon(t.score, t[ref])
            print(f"  head beats {ref:<10} in {(t.score > t[ref]).sum()} of {len(t)} example(s)"
                  f"   paired Wilcoxon p={w.pvalue:.4f}")
    except Exception as e:                                      # noqa: BLE001
        print(f"  (paired test unavailable: {e})")
    t.to_csv(os.path.join(a.work_dir, "pooled_per_example.csv"), index=False)
    d.to_csv(os.path.join(a.work_dir, "pooled_records.csv.gz"), index=False)
    print(f"\nwrote {a.work_dir}/pooled_per_example.csv and pooled_records.csv.gz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
