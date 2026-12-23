"""Does seed scaling explore more distinct epitopes than diffusion scaling?

THE QUESTION. Both selectors convert far less of the diffusion headroom than of the trunk
headroom -- DeepRank-Ab, which never sees the trunk, still takes 46.6% of what varying the seed
offers against 10.8% of what varying the pose inside one seed offers. One simple reason a
structure-based scorer would behave that way: the two kinds of diversity may not be the same
KIND of diversity. If changing the seed moves the antibody to genuinely different epitopes while
changing the diffusion noise mostly rearranges it on the same one, then the seed axis presents
large, categorical differences and the diffusion axis presents subtle ones, and a scorer good at
"is this roughly the right site" would convert the first and miss the second.

WHAT IS MEASURED. The interface set DeepRank already computes: the antigen residues that appear
as nodes in a pose's interaction graph. Node chain index 1 is the antigen -- confirmed from the
`region` one-hot, where chain 1 is entirely region 8 while chain 0 spreads over the antibody's
framework and CDR codes -- so a pose's epitope is the set of (residue number) on chain 1.

For a pool of k poses, the pool's epitope is the UNION of its members' residue sets. A pool whose
poses all sit on one site has a union barely larger than one pose; a pool spread over several
sites has a union that keeps growing with k. The curve of union size against k is therefore a
direct read-out of how much new antigen surface each added candidate reaches, which is the
quantity the hypothesis is about.

THE TWO CONDITIONS, both sets of 15 so they are directly comparable:
  SEED SCALING       one pinned pose index, swept over 15 seeds. The diffusion noise is
                     byte-identical at every seed, so only the trunk varies. Five such sets
                     exist per interface, one per pinned index, and they are averaged.
  DIFFUSION SCALING  one seed, swept over its 15 poses. The trunk is shared by all of them, so
                     only the diffusion noise varies. Fifteen such sets exist, one per seed.

NORMALISED BY THE MEAN POSE'S OWN SET SIZE, because a 40-residue epitope and a 12-residue one
cannot be averaged raw -- the curve reports "how many poses' worth of distinct surface has this
pool touched", which starts at 1.0 for every interface by construction.

ORDER IS RANDOMISED AND AVERAGED. A cumulative union depends on the order poses are added, and
the seeds are not exchangeable with the samples in any meaningful order, so each set is swept
over many random permutations rather than the arbitrary on-disk one.
"""
import argparse
import collections
import glob
import os
import re
from pathlib import Path

import sys

import numpy as np

# -I (isolated) drops the script's own directory from sys.path, and the extraction half of this
# runs under the DeepRank venv with -I because that is the only interpreter with h5py. Put the
# directory back so the shared layout check is importable from either venv.
sys.path.insert(0, str(Path(__file__).resolve().parent))

COLORS = {"Seed scaling": "#4B2E83", "Diffusion scaling": "#5FA8DC"}

N = 15
PINNED_IDS = list(range(200, 205))
FREE_IDS = [*range(5), *range(100, 110)]
PERMS = 50
POSE_KEY = re.compile(r"pose(\d+)s(\d+)$")


def epitopes(path, side="interface"):
    """{(seed, sample): frozenset of interface residues} from one graph file.

    side "interface" is the whole node set DeepRank builds -- every residue it put in the graph,
    both sides of the interface, keyed by (chain, residue number). "antigen" and "antibody"
    restrict to chain index 1 and 0 respectively, which the `region` one-hot identifies: chain 1
    is entirely region 8, chain 0 spreads over the antibody framework and CDR codes.
    """
    import h5py
    want = {"interface": None, "antibody": 0, "antigen": 1}[side]
    out = {}
    with h5py.File(path, "r") as f:
        for key in f.keys():
            m = POSE_KEY.match(key)
            if not m:
                continue
            g = f[key]
            try:
                chain = g["node_data"]["chain"][:]
                nodes = g["nodes"][:]
            except KeyError:
                continue
            res = {(ch.decode(), int(r)) for ch, r, c in zip(nodes[:, 0], nodes[:, 1], chain)
                   if want is None or c == want}
            if res:
                out[(int(m.group(1)), int(m.group(2)))] = frozenset(res)
    return out


def curve(sets, rng, n=N):
    """Mean normalised union size against pool size 1..n, averaged over PERMS orderings."""
    if len(sets) < n:
        return None
    sets = sets[:n]
    base = np.mean([len(s) for s in sets])
    if base == 0:
        return None
    acc = np.zeros(n)
    for _ in range(PERMS):
        seen = set()
        for i, j in enumerate(rng.permutation(n)):
            seen |= sets[j]
            acc[i] += len(seen)
    return acc / PERMS / base


def case(pinned_path, free_paths, rng, side="interface"):
    """(seed-scaling curve, diffusion-scaling curve) for one (pdb, antigen) case."""
    pin = epitopes(pinned_path, side)
    fre = {}
    for p in free_paths:
        fre.update(epitopes(p, side))

    seeds_p = sorted({s for s, _ in pin})[:N]
    seed_rows = []
    for samp in PINNED_IDS:                      # one pinned index, swept over seeds
        sets = [pin[(s, samp)] for s in seeds_p if (s, samp) in pin]
        c = curve(sets, rng)
        if c is not None:
            seed_rows.append(c)

    seeds_f = sorted({s for s, _ in fre})[:N]
    diff_rows = []
    for s in seeds_f:                            # one seed, swept over its poses
        sets = [fre[(s, p)] for p in FREE_IDS if (s, p) in fre]
        c = curve(sets, rng)
        if c is not None:
            diff_rows.append(c)

    if not seed_rows or not diff_rows:
        return None
    return np.mean(seed_rows, axis=0), np.mean(diff_rows, axis=0)




def plot(seed, diff, side, n_cases, stem):
    """Two panels: the union curve, and the per-case difference at the full pool.

    The curve alone can be moved by a handful of cases, so the second panel shows every case's
    own diffusion-minus-seed difference at pool 15. A claim that the two axes explore the same
    amount of interface has to survive looking at the spread, not just the means.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from layout_check import assert_clean

    k = np.arange(1, seed.shape[1] + 1)
    # Three bands rather than one figure: a title strip, the panels, and a caption strip. A
    # suptitle drawn over the axes collides with the top tick labels, which is what the layout
    # check caught here, and no amount of padding fixes it reliably across cohort sizes.
    fig = plt.figure(figsize=(11, 5.6))
    top, mid, bot = fig.subfigures(3, 1, height_ratios=[0.34, 4.0, 1.05])
    top.text(.008, .35, "Seed scaling does not explore more interface than diffusion scaling",
             fontsize=12, fontweight="bold", ha="left", va="center")
    ax1, ax2 = mid.subplots(1, 2, width_ratios=[1.25, 1])
    mid.subplots_adjust(left=.085, right=.985, top=.88, bottom=.17, wspace=.28)

    for arr, label in ((seed, "Seed scaling"), (diff, "Diffusion scaling")):
        m = arr.mean(axis=0)
        se = arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
        ax1.plot(k, m, color=COLORS[label], lw=2.4, label=label, zorder=3)
        ax1.fill_between(k, m - 1.96 * se, m + 1.96 * se, color=COLORS[label], alpha=.20, lw=0)
    ax1.set_xlabel("Candidates in the pool")
    ax1.set_ylabel("Interface set reached\n(multiples of one pose's)")
    ax1.set_title("How much interface a pool covers", loc="left", fontsize=10)
    ax1.set_xlim(1, k[-1])
    ax1.legend(frameon=False, loc="upper left", fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)

    d = diff[:, -1] - seed[:, -1]
    ax2.axvline(0, color="#888888", lw=1, zorder=1)
    ax2.hist(d, bins=40, color=COLORS["Diffusion scaling"], edgecolor="white", lw=.4, zorder=2)
    ax2.axvline(d.mean(), color=COLORS["Seed scaling"], lw=2, ls="--", zorder=3)
    ax2.set_xlabel("Diffusion minus seed, at a pool of 15")
    ax2.set_ylabel("Cases")
    ax2.set_title(f"Per case: diffusion reaches more on {(d > 0).mean():.0%}",
                  loc="left", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    # ROUND LIMITS AND EXPLICIT TICKS, rather than letting the locator choose. MaxNLocator
    # emits values past the view limit whose label artists keep a window extent outside the
    # axes, which is what collides with the title band; pinning both the limits and the ticks
    # to round numbers removes the possibility instead of filtering the symptom.
    lo = np.floor(min(seed.min(), diff.min()) * 5) / 5
    hi = np.ceil(max((seed.mean(0) + 2 * seed.std(0, ddof=1) / np.sqrt(len(seed))).max(),
                     (diff.mean(0) + 2 * diff.std(0, ddof=1) / np.sqrt(len(diff))).max()) * 5) / 5
    ax1.set_ylim(lo, hi)
    ax1.set_yticks(np.round(np.arange(lo, hi + 1e-9, 0.2), 1))
    ax1.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])

    e = np.ceil(np.abs(d).max() * 2) / 2
    ax2.set_xlim(-e, e)
    ax2.set_xticks(np.round(np.arange(-e, e + 1e-9, e / 2), 2))

    bot.text(.008, .92,
             f"DeepRank-Ab's own interface set ({side}), {n_cases} antibody-antigen cases carrying a complete 15-seed pinned arm and a complete 15-pose free arm. Seed scaling fixes one\n"
             f"pinned pose index and sweeps 15 seeds, so the diffusion noise is byte-identical and only the trunk moves; diffusion scaling fixes one seed and sweeps its 15 poses, so the trunk\n"
             f"is shared. A pool's set is the UNION of its poses' sets, normalised by one pose's own size, averaged over 50 random pool orderings, then over the 5 pinned indices or the 15 seeds,\n"
             f"then over cases with equal weight. Bands are 95% intervals of the mean. Both arms start at 1.0 by construction, so the curves are directly comparable at every pool size.",
             fontsize=7.2, ha="left", va="top")

    assert_clean(fig)
    out = Path(__file__).resolve().parent / f"{stem}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", type=Path,
                    default=Path("../extra_training/training/fold/deeprank_features"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--side", choices=["interface", "antigen", "antibody"],
                    default="interface",
                    help="which residues count as the set. Default is the whole interface set "
                         "DeepRank builds, both sides.")
    ap.add_argument("--stem", default="interface_set_diversity_scaling")
    ap.add_argument("--plot-only", action="store_true",
                    help="skip extraction and redraw from the csv. Extraction needs h5py and so "
                         "runs under the DeepRank venv; plotting needs matplotlib and the shared "
                         "layout check, which live in the other one.")
    a = ap.parse_args()

    import pandas as pd
    csv_path = Path(__file__).resolve().parent / f"{a.stem}.csv"
    if a.plot_only:
        d = pd.read_csv(csv_path)
        seed = d[[f"seed_k{k}" for k in range(1, N + 1)]].to_numpy()
        diff = d[[f"diff_k{k}" for k in range(1, N + 1)]].to_numpy()
        print(f"{len(d)} cases from {csv_path.name}")
        for k in (1, 2, 3, 5, 10, 15):
            s, dd = seed[:, k - 1].mean(), diff[:, k - 1].mean()
            print(f"{k:5d}  seed {s:.3f}  diffusion {dd:.3f}  ratio {dd / s:.3f}")
        plot(seed, diff, a.side, len(d), a.stem)
        return

    pinned = sorted(glob.glob(str(a.features / "*pinned_graph.hdf5")))
    jobs = []
    for p in pinned:
        stem = os.path.basename(p).replace("__pinned_graph.hdf5", "")
        free = sorted(glob.glob(str(a.features / f"{stem}__*_graph.hdf5")))
        free = [f for f in free if "pinned" not in os.path.basename(f)]
        if free:
            jobs.append((stem, p, free, a.side))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} (pdb, antigen) case(s) with both a pinned and a free graph; "
          f"set = {a.side}", flush=True)

    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for stem, out in zip([j[0] for j in jobs],
                             ex.map(_one, jobs, chunksize=1)):
            if out is not None:
                rows.append((stem, *out))
            if len(rows) % 50 == 0 and rows:
                print(f"  {len(rows)} cases done", flush=True)

    seed = np.array([r[1] for r in rows])
    diff = np.array([r[2] for r in rows])
    print(f"\n{len(rows)} cases with both conditions complete\n")
    print(f"{'pool':>5}  {'seed scaling':>14}  {'diffusion scaling':>18}  {'ratio':>6}")
    for k in (1, 2, 3, 5, 10, 15):
        s, d = seed[:, k - 1].mean(), diff[:, k - 1].mean()
        print(f"{k:5d}  {s:14.3f}  {d:18.3f}  {d / s:6.3f}")

    pd.DataFrame({"case": [r[0] for r in rows],
                  **{f"seed_k{k}": seed[:, k - 1] for k in range(1, N + 1)},
                  **{f"diff_k{k}": diff[:, k - 1] for k in range(1, N + 1)}}
                 ).to_csv(csv_path, index=False)
    print(f"\nwrote {a.stem}.csv")
    plot(seed, diff, a.side, len(rows), a.stem)


def _one(job):
    _, pinned_path, free_paths, side = job
    try:
        return case(pinned_path, free_paths, np.random.default_rng(0), side)
    except Exception:                                            # noqa: BLE001
        return None


if __name__ == "__main__":
    main()
