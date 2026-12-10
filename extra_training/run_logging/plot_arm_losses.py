"""Both terms of the objective, per epoch, for every arm of the centred-PAE chain.

STANDARD PAE comes from the trajectory's own `pae_loss` column, grouped by its `epoch` column --
authoritative, one row per blueprint, both ranks pooled.

CENTRED PAE is not a trajectory column; it is only in run.log's `CENTRED <pdb>/<unit> group N:
loss X` lines, emitted every --centred-log groups. Attribution is by the `  epoch N/10:` marker
lines in file order.

TWO EARLIER GUESSES WERE BOTH WRONG, hence the explicitness. (1) The `group N` counter does NOT
restart each epoch -- it is CUMULATIVE (observed max 5250 against 2626 units/epoch), so "N
decreased" marks nothing. (2) Both ranks write CENTRED lines into the SAME run.log, so their
numbers interleave (50 50 100 100 ...) and any counter-based rule sees phantom boundaries. The
marker line is the only reliable anchor, and it is indented, so it does not match `^epoch`.

MEDIAN, NOT MEAN, for the centred term: observed spread within one epoch is 0.26 to 26.86, so a
mean is dominated by a few structures and would move for reasons that have nothing to do with
training. The IQR band is drawn so that spread stays visible instead of being hidden by the median.
"""
import argparse, csv, glob, os, re, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PURPLE, BLUE = "#3B2E5A", "#8FC2E3"

def standard_by_epoch(run):
    by = {}
    for f in glob.glob(f"{run}/trajectory_rank*.csv"):
        for x in csv.DictReader(open(f)):
            try:
                e = int(x["epoch"]); v = float(x["pae_loss"])
            except (ValueError, KeyError, TypeError):
                continue
            by.setdefault(e, []).append(v)
    return {e: st.mean(v) for e, v in by.items() if v}

def centred_by_epoch(run, first_epoch):
    log = os.path.join(run, "run.log")
    if not os.path.exists(log):
        return {}
    pat = re.compile(r"CENTRED \S+ group \d+: loss ([0-9.]+)")
    mark = re.compile(r"^\s*epoch (\d+)/\d+:")
    ep, out = first_epoch, {}
    for ln in open(log, errors="replace"):
        mm = mark.match(ln)
        if mm:
            ep = int(mm.group(1))
            continue
        m = pat.search(ln)
        if m:
            out.setdefault(ep, []).append(float(m.group(1)))
    return out

def completed_epochs(run):
    """Epochs whose own checkpoint exists on disk. ONE DEFINITION, used by both the plot and the
    printed summary -- they disagreed once: the plot excluded the in-progress epoch and the summary
    recomputed without the filter, so the same call reported a 14.85 centred median (n=4) that the
    figure did not contain."""
    done = set()
    for p in glob.glob(f"{run}/head_ep*_step*.pt") + glob.glob(f"{run}/resume_ep*.pt"):
        m = re.search(r"ep(\d+)", os.path.basename(p))
        if m:
            done.add(int(m.group(1)))
    return done


def series(run):
    std = standard_by_epoch(run)
    ctr = centred_by_epoch(run, min(std) if std else 1)
    done = completed_epochs(run)
    return ({e: v for e, v in std.items() if e in done},
            {e: v for e, v in ctr.items() if e in done})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="comma-separated run dirs, in arm order")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [r for r in a.runs.split(",") if r.strip()]
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 4.2), squeeze=False, layout="constrained")
    for i, run in enumerate(runs):
        ax = axes[0][i]
        std, ctr = series(run)
        lam = "?"
        try:
            import json
            lam = json.load(open(f"{run}/args.json")).get("centred_pae_lambda")
        except Exception:
            pass
        es = sorted(std)
        ax.plot(es, [std[e] for e in es], "o-", color=PURPLE, lw=2, ms=5,
                label="standard PAE (mean)")
        ax.set_xlabel("epoch"); ax.set_ylabel("standard PAE loss", color=PURPLE)
        ax.tick_params(axis="y", labelcolor=PURPLE)
        ax.set_title(f"$\\lambda$ = {lam}   ({os.path.basename(run.rstrip('/'))})")
        if ctr:
            ax2 = ax.twinx()
            ec = sorted(ctr)
            med = [st.median(ctr[e]) for e in ec]
            lo = [sorted(ctr[e])[len(ctr[e]) // 4] for e in ec]
            hi = [sorted(ctr[e])[(3 * len(ctr[e])) // 4] for e in ec]
            ax2.fill_between(ec, lo, hi, color=BLUE, alpha=0.30, lw=0)
            ax2.plot(ec, med, "s-", color=BLUE, lw=2, ms=5, label="centred PAE (median, IQR)")
            ax2.set_ylabel("centred PAE loss", color=BLUE)
            ax2.tick_params(axis="y", labelcolor=BLUE)
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
        else:
            ax.legend(fontsize=8, loc="best")
        ax.grid(alpha=0.25)
    fig.savefig(a.out, dpi=150)
    print(f"wrote {a.out}")
    for run in runs:
        s_, c_ = series(run)
        nm = os.path.basename(run.rstrip("/"))
        print(f"  {nm}: epochs {sorted(s_)}")
        print(f"  {nm}: standard {[f'{s_[e]:.4f}' for e in sorted(s_)]}")
        print(f"  {nm}: centred  "
              f"{[f'{st.median(c_[e]):.3f} (n={len(c_[e])})' for e in sorted(c_)]}")

if __name__ == "__main__":
    main()
