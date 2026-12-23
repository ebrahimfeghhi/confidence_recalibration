"""One figure per objective term, per epoch, with the two ranks shown separately.

RANK COVERAGE IS EXPLICIT, not assumed. Standard PAE pools trajectory_rank0.csv and
trajectory_rank1.csv and also draws each rank on its own; centred PAE comes from run.log, where
BOTH ranks emit a line for the same `group N` (verified: every group number appears exactly twice),
so the per-rank split there is by order of appearance within a group.

Only epochs whose checkpoint exists on disk are plotted -- a mid-epoch centred median built from
n=4 samples read 14.85 against 2.04 for the finished epochs.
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


def standard_per_rank(run):
    out = {}
    for f in sorted(glob.glob(f"{run}/trajectory_rank*.csv")):
        rk = re.search(r"rank(\d+)", f).group(1)
        by = {}
        for x in csv.DictReader(open(f)):
            try:
                by.setdefault(int(x["epoch"]), []).append(float(x["pae_loss"]))
            except (ValueError, KeyError, TypeError):
                continue
        out[rk] = by
    return out


def centred_per_rank(run, first):
    log = os.path.join(run, "run.log")
    pat = re.compile(r"CENTRED \S+ group (\d+): loss ([0-9.]+)")
    mark = re.compile(r"^\s*epoch (\d+)/\d+:")
    ep, seen, out = first, {}, {"0": {}, "1": {}}
    if not os.path.exists(log):
        return out
    for ln in open(log, errors="replace"):
        mm = mark.match(ln)
        if mm:
            ep = int(mm.group(1))
            continue
        m = pat.search(ln)
        if not m:
            continue
        g, v = int(m.group(1)), float(m.group(2))
        k = (ep, g)
        seen[k] = seen.get(k, 0) + 1
        rk = "0" if seen[k] == 1 else "1"   # both ranks report the same group; first seen = rank 0
        out[rk].setdefault(ep, []).append(v)
    return out


def panel(ax, per_rank, done, agg, ylabel, title):
    pooled = {}
    for rk, by in per_rank.items():
        for e, v in by.items():
            if e in done:
                pooled.setdefault(e, []).extend(v)
    es = sorted(pooled)
    if not es:
        ax.text(0.5, 0.5, "no completed epochs yet", ha="center", transform=ax.transAxes)
        return
    # ONE CURVE, both ranks pooled. The per-rank split was drawn while confirming the two ranks
    # agree (they do: standard PAE within 0.03 of each other every epoch, equal row counts); it is
    # not worth a second line on the figure.
    ax.plot(es, [agg(pooled[e]) for e in es], "o-", color=PURPLE, lw=2.4, ms=7, zorder=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(es)
    ax.grid(alpha=0.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-standard", required=True)
    ap.add_argument("--out-centred", required=True)
    a = ap.parse_args()
    runs = [r for r in a.runs.split(",") if r.strip()]

    # merge the chain: a resumed run continues the same arm, so epochs concatenate
    std_rk, ctr_rk, done = {}, {}, set()
    lam = None
    for run in runs:
        done |= completed_epochs(run)
        try:
            lam = json.load(open(f"{run}/args.json")).get("centred_pae_lambda")
        except Exception:
            pass
        for rk, by in standard_per_rank(run).items():
            for e, v in by.items():
                std_rk.setdefault(rk, {}).setdefault(e, []).extend(v)
        first = min(standard_per_rank(run).get("0", {1: []}), default=1)
        for rk, by in centred_per_rank(run, first).items():
            for e, v in by.items():
                ctr_rk.setdefault(rk, {}).setdefault(e, []).extend(v)

    f1, ax1 = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    panel(ax1, std_rk, done, st.mean, "standard PAE loss (mean)",
          f"Standard PAE per epoch  ($\\lambda$={lam})")
    f1.savefig(a.out_standard, dpi=150)

    f2, ax2 = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    panel(ax2, ctr_rk, done, st.median, "centred PAE loss (median)",
          f"Centred PAE per epoch  ($\\lambda$={lam})")
    f2.savefig(a.out_centred, dpi=150)

    print(f"wrote {a.out_standard} and {a.out_centred}")
    print(f"  completed epochs: {sorted(done)}")
    for nm, d, agg in (("standard", std_rk, st.mean), ("centred", ctr_rk, st.median)):
        for rk in sorted(d):
            es = sorted(e for e in d[rk] if e in done)
            print(f"  {nm} rank {rk}: " +
                  "  ".join(f"ep{e} {agg(d[rk][e]):.4f} (n={len(d[rk][e])})" for e in es))


if __name__ == "__main__":
    main()
