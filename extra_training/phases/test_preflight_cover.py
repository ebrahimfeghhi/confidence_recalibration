"""The alignment guard must accept a marker that covers this run's STRUCTURES, and nothing less.

Run: python -I phases/test_preflight_cover.py

WHY THIS EXISTS. The marker records its claim as a digest over the (structure, seed) unit list, but
phase_k_alignment_preflight.py reads ONE trunk per structure: atom order is a property of the
molecule, not of the seed that produced a pose. So the digest refused runs whose structures were all
checked -- four launches on 2026-11-19, for training/full_train/structures_bylabel.csv, the same 488
structures as training/full_train/structures.csv with per-structure seed depths of 15 and 1 instead
of a flat range of 10. The guard now asks phase_k_preflight_cover.marker_cover which STRUCTURES the
marker vouches for.

That change can only be trusted if it still refuses. A test that asserted the acceptance alone would
pass while the guard had become a no-op, so every refusal case is asserted too: a structure outside
the marker, a selection csv that no longer reproduces the marker's digest, an incomplete marker, and
a marker that found a mismatch. The recurring bug class here is the SILENT PASS -- review round 5
found a --limit marker authorising all 491 structures -- so each refusal is checked for the right
reason, by matching the text that names it, not merely for raising.

It runs the REAL region, extracted from phase_k_train.py by its first and last lines and dedented,
so a future edit to the guard that breaks these cases fails here rather than at a launch. Nothing
is written outside a fresh temp directory.
"""
import csv
import json
import os
import sys
import tempfile
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "phases"))
import phase_k_preflight_cover as _PFC                                          # noqa: E402

SRC = os.path.join(ROOT, "phases", "phase_k_train.py")
FIRST = "_pf = json.load(open(a.alignment_preflight))"
LAST = '+ ", so it says nothing about the rest. Re-run the preflight without --limit.")'

PARENT_SEL = os.path.join(ROOT, "training", "full_train", "structures.csv")
CHILD_SEL = os.path.join(ROOT, "training", "full_train", "structures_bylabel.csv")
MARKER = os.path.join(ROOT, "training", "full_train", "alignment_preflight.json")
SKIP = "9mx1,9q5m,9dzf,9b9j,9e7x,9q5v,9q7b,8vba,9bbn,9dc3"


def region():
    lines = open(SRC).read().splitlines()
    lo = next(i for i, ln in enumerate(lines) if ln.strip() == FIRST)
    hi = next(i for i, ln in enumerate(lines) if ln.strip() == LAST)
    return textwrap.dedent("\n".join(lines[lo:hi + 1]))


CODE = compile(region(), "<guard>", "exec")


class Args:
    def __init__(self, marker, selection, skip=SKIP):
        self.alignment_preflight = marker
        self.manifest_selection = selection
        self.manifest_skip = skip


def run_guard(marker, selection, pdbs, seeds_of, skip=SKIP):
    """(ok, message) -- the real guard's verdict for a run over these structures and seeds."""
    flat = [(p, f"/labels/{p}/free_{s}.npz", []) for p in pdbs for s in seeds_of[p]]
    units = sorted(f"{p}/{os.path.basename(lp)}" for p, lp, _c in flat)
    import hashlib
    env = {"a": Args(marker, selection, skip), "flat": flat, "os": os, "json": json,
           "_PFC": _PFC, "print": lambda *x, **k: None,
           "_manifest_digest": hashlib.sha256("\n".join(units).encode()).hexdigest()[:16]}
    try:
        exec(CODE, env)
        return True, ""
    except SystemExit as e:
        return False, str(e)


def load(selection, skip=SKIP):
    rows = [r for r in csv.DictReader(open(selection))
            if str(r.get("tokens", "")).strip().isdigit()
            and r["pdb"].strip().lower() not in _PFC.skipset(skip)]
    pdbs = sorted({r["pdb"].strip() for r in rows})
    seeds_of = {}
    for r in rows:
        t = str(r.get("seeds", "") or "").strip()
        seeds_of[r["pdb"].strip()] = (sorted(_PFC.parse_seed_field(t)) if t
                                      else list(range(500000, 500010)))
    return pdbs, seeds_of


def main():
    fails = []

    def want(cond, what):
        print(("  ok   " if cond else "  FAIL ") + what)
        if not cond:
            fails.append(what)

    par = json.load(open(MARKER))
    print(f"marker {MARKER}: digest {par['manifest_digest']}, n_structures "
          f"{par['n_structures']}, checked list: {'yes' if par.get('checked') else 'no'}")

    # 1. THE CASE THAT COST FOUR LAUNCHES.
    c_pdbs, c_seeds = load(CHILD_SEL)
    cover, how = _PFC.marker_cover(par, MARKER)
    want(cover is not None and len(cover) == 488, f"the marker's cover is 488 structure(s): {how}")
    ok, msg = run_guard(MARKER, CHILD_SEL, c_pdbs, c_seeds)
    want(ok, f"structures_bylabel.csv ({len(c_pdbs)} structures, "
             f"{sum(len(v) for v in c_seeds.values())} units) is ACCEPTED: {msg[:120]}")

    # 2. SAME STRUCTURES, A THIRD SEED DEPTH. The seed list is not what was checked, so it is not
    #    what authorisation may depend on.
    one = {p: [500000] for p in c_pdbs}
    ok, msg = run_guard(MARKER, CHILD_SEL, c_pdbs, one)
    want(ok, f"the same 488 structures at one seed each is ACCEPTED: {msg[:120]}")

    # 3. A SUBSET IS STILL ACCEPTED, which is what the derive tool existed for.
    ok, msg = run_guard(MARKER, CHILD_SEL, c_pdbs[:3], c_seeds)
    want(ok, f"a 3-structure probe is ACCEPTED: {msg[:120]}")

    # 4. AND A STRUCTURE THE MARKER NEVER SAW IS REFUSED, BY NAME. This is the whole point.
    ok, msg = run_guard(MARKER, CHILD_SEL, c_pdbs[:3] + ["1abc"], {**c_seeds, "1abc": [500000]})
    want(not ok and "1abc" in msg,
         f"an unchecked structure is REFUSED and named: {msg.splitlines()[-1][:120] if msg else ''}")

    with tempfile.TemporaryDirectory() as td:
        # 5. A SELECTION CSV THAT NO LONGER REPRODUCES THE MARKER'S DIGEST. The recomputation is
        #    evidence only because of this: a rewritten csv makes the marker's set UNKNOWN, and an
        #    unknown set authorises nothing even though every name in the run happens to be in it.
        tampered = os.path.join(td, "structures.csv")
        rows = list(csv.DictReader(open(PARENT_SEL)))
        with open(tampered, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows[:400])
        m = dict(par, manifest_selection=tampered)
        m.pop("checked", None)
        mp = os.path.join(td, "tampered.json")
        json.dump(m, open(mp, "w"))
        ok, msg = run_guard(mp, CHILD_SEL, c_pdbs[:3], c_seeds)
        want(not ok and "does NOT reproduce" in msg,
             "a selection csv rewritten since the marker is REFUSED as unknown")

        # 6. INCOMPLETE, the shape review round 5 reproduced: the whole population's digest over a
        #    slice of the structures. It must not become a cover.
        m2 = dict(par, complete=False, limit=1, n_structures=1)
        m2.pop("checked", None)
        mp2 = os.path.join(td, "incomplete.json")
        json.dump(m2, open(mp2, "w"))
        ok, msg = run_guard(mp2, CHILD_SEL, c_pdbs[:3], c_seeds)
        want(not ok, "an incomplete marker is REFUSED")

        # 7. A MARKER THAT FOUND A PROBLEM authorises nothing, however well it covers the names.
        m3 = dict(par, mismatches=[{"pdb": c_pdbs[0], "error": "AssertionError: atom order"}])
        mp3 = os.path.join(td, "mismatch.json")
        json.dump(m3, open(mp3, "w"))
        ok, msg = run_guard(mp3, CHILD_SEL, c_pdbs[:3], c_seeds)
        want(not ok, "a marker recording a mismatch is REFUSED")

        # 8. THE DERIVE TOOL HONOURS THE `seeds` COLUMN. It reported 4,880 units (488 x 10) for a
        #    csv declaring 4,534, so the child marker carried the parent's digest and the trainer
        #    refused the derived marker too.
        out = os.path.join(td, "child.json")
        rc = os.system(f"{sys.executable} -I "
                       f"{os.path.join(ROOT, 'phases', 'phase_k_derive_preflight_subset.py')} "
                       f"--parent {MARKER} --selection {CHILD_SEL} "
                       f"--manifest-skip '{SKIP}' --out {out} >/dev/null 2>&1")
        child = json.load(open(out)) if os.path.exists(out) else {}
        want(rc == 0 and child.get("n_units") == 4534,
             f"the derive tool reports 4534 unit(s), not 4880: {child.get('n_units')}")
        want(bool(child.get("checked")) and len(child["checked"]) == 488,
             "the derived marker carries all 488 structure names in `checked`")
        ok, msg = run_guard(out, CHILD_SEL, c_pdbs, c_seeds)
        want(ok, f"the derived marker ACCEPTS the run it was derived for: {msg[:120]}")

    print(("FAILED: " + "; ".join(fails)) if fails else "all cases pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
