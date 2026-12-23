"""Both objective terms per epoch, one line per ARM, for comparing finished arms.

NOT the same as plot_arm_losses_split.py, which merges a list of runs as ONE chain (a resume
continuing the same arm). This plots several arms against each other.

PER-EPOCH OWNERSHIP, not a blind pool. A chain's epoch is credited to the run whose checkpoint
proves it finished that epoch. The lambda=0.1 chain is 68jt4n (epoch 1, fp32) then aew5x4 (epochs
2-10, TF32), and the aborted fp32 run also left ~470 partial epoch-2 rows: pooling every run's rows
by epoch number gave epoch 2 n=3,099 against 2,626 elsewhere, mixing precisions inside one point.
Each run now contributes only the epochs it has a checkpoint for.

Centred PAE is a MEDIAN: its within-epoch spread runs 0.12 to 37 and tracks structure scale
(corr +0.79 with sd_true), so a mean moves with which structures were logged.
"""
import argparse, csv, glob, json, os, re, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PURPLE, BLUE = "#3B2E5A", "#8FC2E3"


def completed_epochs(run):
    done = set()
    for p in glob.glob(f"{run}/head_ep*_step*.pt") + glob.glob(f"{run}/resume_ep*.pt"):
        m = re.search(r"ep(\d+)", os.path.basename(p))
        if m:
            done.add(int(m.group(1)))
    return done


def standard(run, own):
    by = {}
    for f in glob.glob(f"{run}/trajectory_rank*.csv"):
        for x in csv.DictReader(open(f)):
            try:
                e, v = int(x["epoch"]), float(x["pae_loss"])
            except (ValueError, KeyError, TypeError):
                continue
            if e in own:
                by.setdefault(e, []).append(v)
    return by


def centred(run, own, first):
    log = os.path.join(run, "run.log")
    if not os.path.exists(log):
        return {}
    pat = re.compile(r"CENTRED \S+ group \d+: loss ([0-9.]+)")
    mark = re.compile(r"^\s*epoch (\d+)/\d+:")
    ep, out = first, {}
    for ln in open(log, errors="replace"):
        mm = mark.match(ln)
        if mm:
            ep = int(mm.group(1)); continue
        m = pat.search(ln)
        if m and ep in own:
            out.setdefault(ep, []).append(float(m.group(1)))
    return out


def arm_series(runs):
    """Merge a chain, each run owning only the epochs its checkpoints prove it finished."""
    std, ctr, claimed = {}, {}, set()
    for run in runs:
        own = completed_epochs(run) - claimed
        claimed |= own
        for e, v in standard(run, own).items():
            std.setdefault(e, []).extend(v)
        for e, v in centred(run, own, min(own) if own else 1).items():
            ctr.setdefault(e, []).extend(v)
    return std, ctr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True,
                    help='"<label>::<run>[,<run>...]", repeatable; runs in chain order. '
                         'THE SEPARATOR IS "::", not "=": labels here are things like '
                         '"lambda=0.1", so splitting on the first "=" silently ate the label and '
                         'left the run list as "0.1=training/runs/...", which resolves to nothing '
                         'and plots an empty arm.')
    ap.add_argument("--out-standard", required=True)
    ap.add_argument("--out-centred", required=True)
    a = ap.parse_args()

    arms = []
    for spec in a.arm:
        if "::" not in spec:
            raise SystemExit(f"STOP: --arm {spec!r} has no '::' separator; expected "
                             f'"<label>::<run>[,<run>...]"')
        label, runs = spec.split("::", 1)
        arms.append((label, [r for r in runs.split(",") if r.strip()]))

    series = [(lab, *arm_series(runs)) for lab, runs in arms]
    styles = [dict(color=PURPLE, marker="o", ls="-"), dict(color=BLUE, marker="s", ls="--"),
              dict(color="#7A6A99", marker="^", ls=":")]

    for which, agg, ylab, out in (("std", st.mean, "standard PAE loss (mean)", a.out_standard),
                                  ("ctr", st.median, "centred PAE loss (median)", a.out_centred)):
        fig, ax = plt.subplots(figsize=(7.0, 4.6), layout="constrained")
        drew = False
        for i, (lab, std, ctr) in enumerate(series):
            d = std if which == "std" else ctr
            es = sorted(d)
            if not es:
                continue
            ax.plot(es, [agg(d[e]) for e in es], lw=2.2, ms=6, label=lab, **styles[i % len(styles)])
            drew = True
        ax.set_xlabel("epoch"); ax.set_ylabel(ylab)
        ax.set_title(ylab.split(" (")[0] + " per epoch")
        ax.grid(alpha=0.25)
        if drew:
            ax.set_xticks(sorted({e for _l, s_, c_ in series for e in (s_ if which == "std" else c_)}))
            ax.legend(fontsize=9)
        else:
            ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)
        fig.savefig(out, dpi=150)
        print(f"wrote {out}")

    for lab, std, ctr in series:
        es = sorted(std)
        print(f"  {lab}: epochs {es}")
        print(f"    standard {[f'{st.mean(std[e]):.4f}' for e in es]}")
        print(f"    n/epoch  {[len(std[e]) for e in es]}")
        ec = sorted(ctr)
        if ec:
            print(f"    centred  {[f'{st.median(ctr[e]):.3f}' for e in ec]}")


if __name__ == "__main__":
    main()
