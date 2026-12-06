"""The two-arm epoch-10 comparison table, paired by (structure, seed).

PAIRED, NOT TWO INDEPENDENT MEANS. Both arms score the SAME 200 blueprints and the same 30 poses,
so the per-unit difference removes the structure-to-structure spread that dominates these metrics
-- the centred loss alone ranges 0.12 to 37 across units and correlates +0.789 with the structure's
own PAE scale. A difference of means over unpaired subsets would be swamped by which units each
arm happened to complete.

Units present in only ONE arm are dropped from the paired columns and counted, so a partial arm
cannot quietly shift a mean.
"""
import argparse, collections, csv, glob, math, os

NUM = ["pae_loss_mean", "centred_pae", "centred_corr", "centred_r2",
       "pred_sd", "true_sd", "sd_ratio", "valid_frac"]
SEL = ["spearman", "selected_dockq", "best_dockq", "mean_dockq"]


def mean(v):
    v = [x for x in v if x is not None and not math.isnan(x)]
    return sum(v) / len(v) if v else float("nan")


def paired_t(d):
    """One-sample t on the per-unit differences. Simple on purpose: the finding should be visible
    in the means, and this only says whether the pairing is consistent."""
    d = [x for x in d if x is not None and not math.isnan(x)]
    n = len(d)
    if n < 3:
        return float("nan"), n
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    return (m / se if se > 0 else float("nan")), n


def fnum(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", required=True)
    ap.add_argument("--select", nargs="*", default=[])
    ap.add_argument("--arms", nargs=2, default=["lam0.1", "lam1.0"])
    a = ap.parse_args()

    rows = []
    for pat in a.metrics:
        for f in sorted(glob.glob(pat)):
            rows += list(csv.DictReader(open(f)))
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["structure"], r["seed"])][r["arm"]] = r
    A, B = a.arms
    both = [k for k, v in by.items() if A in v and B in v]
    onlyA = [k for k, v in by.items() if A in v and B not in v]
    onlyB = [k for k, v in by.items() if B in v and A not in v]
    print(f"\n  units scored by BOTH arms: {len(both)}   only {A}: {len(onlyA)}   only {B}: {len(onlyB)}")
    if onlyA or onlyB:
        print(f"  (the paired columns use the {len(both)} common units only)")

    print(f"\n  FORWARD METRICS, paired over {len(both)} unit(s)")
    print(f"  {'metric':16} {A:>12} {B:>12} {'delta':>11} {'t':>8}")
    for m in NUM:
        va = [fnum(by[k][A].get(m)) for k in both]
        vb = [fnum(by[k][B].get(m)) for k in both]
        d = [(y - x) if (x is not None and y is not None) else None for x, y in zip(va, vb)]
        t, n = paired_t(d)
        print(f"  {m:16} {mean(va):12.4f} {mean(vb):12.4f} {mean(d):+11.4f} {t:+8.2f}")

    if not a.select:
        print("\n  (no --select given: Spearman / selected DockQ / fraction acceptable not shown)")
        return
    srows = []
    for pat in a.select:
        for f in sorted(glob.glob(pat)):
            srows += list(csv.DictReader(open(f)))
    sb = collections.defaultdict(dict)
    for r in srows:
        sb[(r["structure"], r["seed"], r["interface"])][r["arm"]] = r
    sboth = [k for k, v in sb.items() if A in v and B in v]
    print(f"\n  SELECTION METRICS, paired over {len(sboth)} interface(s)")
    print(f"  {'metric':16} {A:>12} {B:>12} {'delta':>11} {'t':>8}")
    for m in SEL:
        va = [fnum(sb[k][A].get(m)) for k in sboth]
        vb = [fnum(sb[k][B].get(m)) for k in sboth]
        d = [(y - x) if (x is not None and y is not None) else None for x, y in zip(va, vb)]
        t, n = paired_t(d)
        print(f"  {m:16} {mean(va):12.4f} {mean(vb):12.4f} {mean(d):+11.4f} {t:+8.2f}")
    for thr in ("sel_acceptable_023", "sel_acceptable_049"):
        va = [fnum(sb[k][A].get(thr)) for k in sboth]
        vb = [fnum(sb[k][B].get(thr)) for k in sboth]
        d = [(y - x) if (x is not None and y is not None) else None for x, y in zip(va, vb)]
        t, n = paired_t(d)
        print(f"  {thr:16} {mean(va):12.4f} {mean(vb):12.4f} {mean(d):+11.4f} {t:+8.2f}")


if __name__ == "__main__":
    main()
