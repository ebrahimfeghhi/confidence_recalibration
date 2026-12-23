"""The selection metrics for the epoch-10 diagnostic, offline from the ipTM the forward wrote.

Within-seed Spearman(ipTM, DockQ), mean selected DockQ and fraction acceptable. These need no GPU:
they join the per-pose ipTM to the DockQ already on disk. "Within-seed" is the whole point -- the
blueprint is fixed, so the only thing varying inside a unit is the pose, and the question is
whether the head's ipTM ranks the 30 siblings the way DockQ does.

SELECTED DockQ IS THE argmax-ipTM POSE'S DockQ, the quantity the method is ultimately judged on.
Fraction acceptable uses both published thresholds (0.23 and 0.49) rather than one.
"""
import argparse, collections, csv, glob, math, os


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


def load_dockq(path, allow=("verified", "consistent_source", "rekeyed")):
    """Read the ONE consolidated table. No join, no convention guessing, no fallbacks.

    THE CHAIN PAIR WAS RESOLVED AT WRITE TIME by run_logging/build_dockq30.py, against the same
    model_pair the forward uses to index chain_pair_iptm. This function therefore reads a column
    where it used to rebuild a five-file join, which is where every DockQ bug in this diagnostic
    came from: the pair ignored; then checked against a roles lookup that disagreed with the plan
    on 1,230 rows; then refused correctly but backfilled from the one source that records no pair.
    None of those states is reachable from a single pre-resolved table.

    `allow` gates pair_status. untestable rows are OUT by default -- they are rows whose source
    named no chain pair and whose interface had no verified record to calibrate against, so
    nothing establishes they belong to the pair that was scored.
    """
    if not os.path.exists(path):
        raise SystemExit(f"STOP: {path} does not exist. Build it with "
                         f"run_logging/build_dockq30.py; this selector no longer reconstructs the "
                         f"join from the five source files, on purpose.")
    allow = set(allow)
    d, stat, dropped = {}, collections.Counter(), collections.Counter()
    for r in csv.DictReader(open(path)):
        st = r.get("pair_status", "")
        if st not in allow:
            dropped[st] += 1
            continue
        try:
            p, v = int(r["pose"]), float(r["dockq"])
        except (ValueError, TypeError):
            continue
        stat[st] += 1
        d[(r["structure"], str(r["seed"]), p, r["interface"])] = v
    print(f"  DockQ from {path}: {len(d):,} key(s)  "
          f"[{', '.join(f'{k} {n:,}' for k, n in stat.most_common())}]")
    if dropped:
        print(f"    excluded by pair_status: "
              f"{', '.join(f'{k or 'blank'} {n:,}' for k, n in dropped.most_common())}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iptm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default="analysis/diag200/plan_diag200.csv",
                    help="the FIXED plan the diagnostic is defined on; the input is checked "
                         "against it so a wholly missing blueprint cannot pass as success")
    ap.add_argument("--extra-dockq", action="append", default=[],
                    help="additional exact-pair DockQ CSV, such as diag200_recover_dockq output")
    ap.add_argument("--dockq", default="analysis/dockq30_consolidated.csv",
                    help="the ONE consolidated DockQ table from build_dockq30.py")
    ap.add_argument("--allow-status", default="verified,consistent_source,rekeyed",
                    help="which pair_status values to accept; 'untestable' is excluded by default")
    ap.add_argument("--expect-arms", default="",
                    help="comma-separated arm names that MUST be present, e.g. lam0.1,lam1.0; "
                         "absent ones are a hard stop rather than a smaller table")
    ap.add_argument("--require-poses", type=int, default=30,
                    help="a unit needs this many poses with DockQ to be scored at all; "
                         "0 scores whatever is present and is NOT the intended setting")
    a = ap.parse_args()

    if not os.path.isfile(a.plan):
        raise SystemExit(f"STOP: plan file not found: {a.plan}")
    for path in a.extra_dockq:
        if not os.path.isfile(path):
            raise SystemExit(f"STOP: additional DockQ file not found: {path}")
    allow = tuple(x.strip() for x in a.allow_status.split(",") if x.strip())
    dq = load_dockq(a.dockq, allow)
    for extra in a.extra_dockq:
        # SAME SCHEMA ONLY. These are additional consolidated tables, not the old raw sources --
        # the pair must already be resolved, because reconstructing that join is exactly what this
        # selector stopped doing.
        dq.update(load_dockq(extra, allow))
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
    if not rows:
        # EMPTY IS A FAILURE, NOT A CLEAN RUN. With nothing to iterate, every per-arm loop below is
        # a no-op and the coverage check printed COMPLETE over zero groups.
        raise SystemExit("STOP: the ipTM input is empty. Nothing was scored, so there is no "
                         "coverage to report and no metric to compute.")
    if a.plan and os.path.exists(a.plan):
        pw = collections.defaultdict(set)
        for r in csv.DictReader(open(a.plan)):
            pw[(r["structure"], str(r["seed"]), r["interface"])].add(int(r["pose"]))
        seen_arms = sorted({r["arm"] for r in rows})
        exp_arms = [x for x in (a.expect_arms or "").split(",") if x.strip()] or seen_arms
        if set(exp_arms) - set(seen_arms):
            raise SystemExit(f"STOP: expected arm(s) {sorted(set(exp_arms) - set(seen_arms))} are "
                             f"absent from the input, which holds {seen_arms}. A missing arm makes "
                             f"the comparison this table exists for impossible, and counting "
                             f"coverage only over the arms that happen to be present hides it.")
        for arm in exp_arms:
            for (st, sd, ifc), ps in sorted(pw.items()):
                have = set(by.get((arm, st, sd, ifc), {}))
                if have == ps:
                    continue
                # EXACT POSE-ID SETS, not counts. A group of 30 with one planned pose replaced by
                # an unexpected id has the right size and the wrong contents, and a count check
                # calls that complete.
                extra = sorted(have - ps)
                miss = sorted(ps - have)
                missing_plan.append((arm, st, sd, ifc, len(have), len(ps),
                                     ";".join(str(x) for x in miss[:6]),
                                     ";".join(str(x) for x in extra[:6])))
        if missing_plan:
            print(f"  PLAN COVERAGE GAP: {len(missing_plan)} (arm,structure,seed,interface) "
                  f"group(s) in {a.plan} have fewer ipTM poses than planned "
                  f"({sum(1 for x in missing_plan if x[4] == 0)} entirely absent)")
            for x in missing_plan[:8]:
                det = f"missing {x[6]}" if x[6] else ""
                det += (("  " if det else "") + f"UNPLANNED {x[7]}") if x[7] else ""
                print(f"    {x[0]} {x[1]}/{x[2]} {x[3]}: {x[4]} of {x[5]} planned poses  {det}")
            _mp = a.out + ".plan_gap.csv"
            with open(_mp, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["arm", "structure", "seed", "interface", "n_iptm",
                            "n_planned", "missing_poses", "unplanned_poses"])
                w.writerows(missing_plan)
            print(f"    full list -> {_mp}")
        else:
            print(f"  plan coverage: COMPLETE against {a.plan}")

    out = []
    for (arm, s, sd, ifc), pm in sorted(by.items()):
        pairs = []
        for p, iv in pm.items():
            v = dq.get((s, sd, p, ifc))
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
