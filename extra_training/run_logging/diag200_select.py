"""The selection metrics for the epoch-10 diagnostic, offline from the ipTM the forward wrote.

Within-seed Spearman(ipTM, DockQ), mean selected DockQ and fraction acceptable. These need no GPU:
they join the per-pose ipTM to the DockQ already on disk. "Within-seed" is the whole point -- the
blueprint is fixed, so the only thing varying inside a unit is the pose, and the question is
whether the head's ipTM ranks the 30 siblings the way DockQ does.

SELECTED DockQ IS THE argmax-ipTM POSE'S DockQ, the quantity the method is ultimately judged on.
Fraction acceptable uses both published thresholds (0.23 and 0.49) rather than one.
"""
import argparse, collections, csv, glob, os


def spearman(xs, ys):
    """No scipy: rank both, Pearson on the ranks, average ties."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    a, b = rank(xs), rank(ys)
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    da = [x - ma for x in a]
    db = [y - mb for y in b]
    den = (sum(x * x for x in da) ** 0.5) * (sum(y * y for y in db) ** 0.5)
    # UNDEFINED IS REPORTED. All-tied ipTM (a head that cannot separate the siblings at all) makes
    # this undefined, and that is a finding, not a zero.
    return (sum(x * y for x, y in zip(da, db)) / den) if den > 0 else float("nan")


def load_dockq():
    d = {}
    srcs = ["training/fold/abag_all_results.csv",
            "training/fold/poses_extra/dockq_extra.csv",
            "training/fold/poses_pinned/dockq_pinned.csv",
            "training/fold/poses_pinned2/dockq_pinned.csv",
            "training/fold/pinned_all_results.csv"] + sorted(glob.glob("analysis/dockq30/dockq_*.csv"))
    for f in srcs:
        if not os.path.exists(f):
            continue
        r = csv.DictReader(open(f))
        fn = r.fieldnames or []
        kc = "structure" if "structure" in fn else ("pdb" if "pdb" in fn else None)
        pc = "pose" if "pose" in fn else ("sample" if "sample" in fn else None)
        dc = next((c for c in fn if c.lower() == "dockq"), None)
        ic = next((c for c in fn if c in ("interface", "iface")), None)
        if not (kc and pc and dc and "seed" in fn):
            continue
        for x in r:
            try:
                p, v = int(x[pc]), float(x[dc])
            except (ValueError, TypeError):
                continue
            d.setdefault((x[kc], str(x["seed"]), p, (x.get(ic) or "").strip()), v)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iptm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--require-poses", type=int, default=30,
                    help="a unit needs this many poses with DockQ to be scored at all; "
                         "0 scores whatever is present and is NOT the intended setting")
    a = ap.parse_args()

    dq = load_dockq()
    iface_of = collections.defaultdict(set)
    for (s_, sd_, p_, i_) in dq:
        if i_:
            iface_of[(s_, sd_)].add(i_)
    n_required = a.require_poses
    short = []
    rows = []
    for f in a.iptm:
        rows += list(csv.DictReader(open(f)))
    # keyed per (arm, structure, seed, interface): the pose ranking is only meaningful inside one
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["arm"], r["structure"], r["seed"], r["interface"])][int(r["pose"])] = float(r["iptm"])

    out = []
    for (arm, s, sd, ifc), pm in sorted(by.items()):
        pairs = []
        for p, iv in pm.items():
            v = dq.get((s, sd, p, ifc))
            if v is None:
                # THE INTERFACE-LESS KEY IS ONLY SAFE WHEN THERE IS ONE INTERFACE. 82% of these
                # structures have more than one, and falling back blindly gave both interfaces the
                # SAME DockQ -- a silent wrong join that looks like full coverage. Used only where
                # the structure/seed has exactly one interface anywhere in the DockQ sources.
                if len(iface_of.get((s, sd), ())) == 1:
                    v = dq.get((s, sd, p, ""))
            if v is not None:
                pairs.append((p, iv, v))
        # ALL 30 OR NOTHING, AND IT IS COUNTED. The whole point of 30 siblings is a clean
        # within-seed estimate; a rho over whichever subset happened to have DockQ on disk is a
        # different quantity per unit, and silently dropping the rest makes a short run and a
        # complete one look alike. The incomplete units are reported, not quietly skipped.
        if len(pairs) < n_required:
            short.append((arm, s, sd, ifc, len(pairs), len(pm)))
            continue
        ip = [x[1] for x in pairs]
        dv = [x[2] for x in pairs]
        sel = max(pairs, key=lambda x: x[1])[2]
        out.append(dict(arm=arm, structure=s, seed=sd, interface=ifc, n_pose=len(pairs),
                        spearman=repr(spearman(ip, dv)), selected_dockq=repr(sel),
                        best_dockq=repr(max(dv)), mean_dockq=repr(sum(dv) / len(dv)),
                        sel_acceptable_023=int(sel > 0.23), sel_acceptable_049=int(sel > 0.49)))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["arm"])
        w.writeheader()
        w.writerows(out)
    print(f"  {len(out)} (arm,structure,seed,interface) row(s) -> {a.out}")
    if short:
        import collections as _c
        byn = _c.Counter(x[4] for x in short)
        print(f"  INCOMPLETE, EXCLUDED: {len(short)} (arm,structure,seed,interface) group(s) had "
              f"fewer than {n_required} poses with DockQ. Pose counts present: "
              f"{dict(sorted(byn.items()))}")
        for x in short[:8]:
            print(f"    {x[0]} {x[1]}/{x[2]} {x[3]}: {x[4]} of {x[5]} ipTM poses had DockQ")
        _sp = a.out + ".incomplete.csv"
        with open(_sp, "w", newline="") as fh:
            _w = csv.writer(fh)
            _w.writerow(["arm", "structure", "seed", "interface", "n_dockq", "n_iptm"])
            _w.writerows(short)
        print(f"    full list -> {_sp}")
    for arm in sorted({r["arm"] for r in out}):
        g = [r for r in out if r["arm"] == arm]
        sp = [float(r["spearman"]) for r in g if float(r["spearman"]) == float(r["spearman"])]
        print(f"  {arm}: n={len(g)}  mean rho {sum(sp)/len(sp):+.4f} (n={len(sp)})  "
              f"mean selected DockQ {sum(float(r['selected_dockq']) for r in g)/len(g):.4f}  "
              f"frac>0.23 {sum(r['sel_acceptable_023'] for r in g)/len(g):.4f}  "
              f"frac>0.49 {sum(r['sel_acceptable_049'] for r in g)/len(g):.4f}")


if __name__ == "__main__":
    main()
