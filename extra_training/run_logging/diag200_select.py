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


def _role_map(path="training/fold/chain_roles_all.csv"):
    """pdb -> {ref_chain: model_chain}. The interface name is in REFERENCE chains, DockQ records
    MODEL chains, so one of these is needed to compare them. Read as ref_chain because that
    reconciles 94.15% of the 365,430 rows carrying model_chains against 81.85% for auth_chain,
    with 3,430 unmappable instead of 258,535 -- the conventions are not ambiguous at that margin.
    """
    m = collections.defaultdict(dict)
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            m[r["pdb"]][r["ref_chain"]] = r["model_chain"]
    return m


def _pair(v):
    v = (v or "").strip()
    for sep in ("+", ",", "_", "-", " "):
        if sep in v:
            p = [x.strip() for x in v.split(sep) if x.strip()]
            if len(p) == 2:
                return frozenset(p)
    return frozenset(v) if len(v) == 2 else None


def load_dockq(roles=None):
    """Keyed by (structure, seed, pose, interface), REFUSING rows whose model_chains names a
    different chain pair than the interface does.

    THE CHAIN PAIR IS PART OF THE IDENTITY, NOT METADATA. 774 rows inside this 200-complex cohort,
    across 55 interfaces, carry a model_chains that disagrees with the interface they are filed
    under; taking them would score the head's ipTM for one interface against DockQ measured on a
    different pair of chains, and it would move Spearman, selected DockQ and fraction acceptable
    without any sign that anything was wrong. A row that agrees always wins over one that does
    not, and a disagreeing row is never used as a fallback.

    abag_all_results.csv carries no model_chains column, so its rows cannot be checked this way
    and are taken as filed. That source covers the original poses, which is where this matters
    most, so the count of unverifiable rows is reported rather than left implicit.
    """
    roles = roles if roles is not None else _role_map()
    n_bad = n_ok = n_unver = 0
    bad_if = collections.Counter()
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
        mc = "model_chains" if "model_chains" in fn else None
        for x in r:
            try:
                p, v = int(x[pc]), float(x[dc])
            except (ValueError, TypeError):
                continue
            iface = (x.get(ic) or "").strip()
            ok = True
            if mc and iface:
                tag = iface.split("_", 1)[1] if "_" in iface else iface
                mm = roles.get(x[kc], {})
                exp = None
                if len(tag) == 2 and mm.get(tag[0]) and mm.get(tag[1]):
                    exp = frozenset((mm[tag[0]], mm[tag[1]]))
                got = _pair(x[mc])
                if exp is not None and got is not None:
                    ok = (exp == got)
                    if ok:
                        n_ok += 1
                    else:
                        n_bad += 1
                        bad_if[(x[kc], iface)] += 1
                else:
                    n_unver += 1
            else:
                n_unver += 1
            if not ok:
                continue          # never stored, so it cannot even act as a fallback
            d.setdefault((x[kc], str(x["seed"]), p, iface), v)
    print(f"  DockQ join: {n_ok:,} row(s) with a verified chain pair, {n_bad:,} REFUSED for naming "
          f"a different pair ({len(bad_if)} interface(s)), {n_unver:,} with no model_chains to "
          f"check (abag_all_results has no such column)")
    for k, n in bad_if.most_common(6):
        print(f"    refused: {k[0]} {k[1]} ({n} row(s))")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iptm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="analysis/diag200/plan_diag200.csv",
                    help="the FIXED plan the diagnostic is defined on; the input is checked "
                         "against it so a wholly missing blueprint cannot pass as success")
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

    # AGAINST THE PLAN, NOT AGAINST ITSELF. The incomplete report could only ever see a unit whose
    # ipTM rows were PRESENT but whose DockQ was short. Dropping an entire blueprint from the input
    # moved the result count 398 -> 396 and left the incomplete list unchanged, so a truncated or
    # OOM-skipped run looked exactly like a complete one. The plan is the only statement of what
    # the diagnostic is supposed to contain.
    missing_plan = []
    if a.plan and os.path.exists(a.plan):
        pw = collections.defaultdict(set)
        for r in csv.DictReader(open(a.plan)):
            pw[(r["structure"], str(r["seed"]), r["interface"])].add(int(r["pose"]))
        for arm in sorted({r["arm"] for r in rows}):
            for (st, sd, ifc), ps in sorted(pw.items()):
                have = by.get((arm, st, sd, ifc), {})
                if not have:
                    missing_plan.append((arm, st, sd, ifc, 0, len(ps)))
                elif len(have) < len(ps):
                    missing_plan.append((arm, st, sd, ifc, len(have), len(ps)))
        if missing_plan:
            print(f"  PLAN COVERAGE GAP: {len(missing_plan)} (arm,structure,seed,interface) "
                  f"group(s) in {a.plan} have fewer ipTM poses than planned "
                  f"({sum(1 for x in missing_plan if x[4] == 0)} entirely absent)")
            for x in missing_plan[:8]:
                print(f"    {x[0]} {x[1]}/{x[2]} {x[3]}: {x[4]} of {x[5]} planned poses present")
            _mp = a.out + ".plan_gap.csv"
            with open(_mp, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["arm", "structure", "seed", "interface", "n_iptm", "n_planned"])
                w.writerows(missing_plan)
            print(f"    full list -> {_mp}")
        else:
            print(f"  plan coverage: COMPLETE against {a.plan}")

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
