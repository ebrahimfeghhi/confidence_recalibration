"""WHAT AN ALIGNMENT MARKER VOUCHES FOR: a SET OF STRUCTURES, not a unit list.

WHY THIS EXISTS. phase_k_alignment_preflight.py proves one thing per structure -- that this
structure's cached trunk features agree atom for atom with the dataset's, which is what stops a
pose being paired with another molecule's label. It reads ONE trunk per structure to do it, and it
has always done so: `check_seed` picks seed `lo`, or the first seed the selection declares, and
every other seed of that structure is covered by the same evidence. Atom order is a property of the
molecule, not of the diffusion seed that produced a pose.

The marker nevertheless recorded its claim as a digest over the full UNIT list -- "<pdb>/free_<seed>
.npz" for every (structure, seed) pair -- and phase_k_train refused any run whose unit list hashed
differently. So the marker simultaneously claimed MORE than the preflight checked (per-seed, when
only one seed per structure was ever read) and authorised LESS than it proved (refusing a run over
the same 488 structures at a different seed depth). That asymmetry is pure tax: on 2026-11-19 it
cost four launches in a row, for training/full_train/structures_bylabel.csv -- the same 488
structures as training/full_train/structures.csv, re-declared with per-structure seed depths of 15
and 1 instead of a flat range of 10.

WHAT THIS MODULE DOES. It answers one question -- which structures does this marker vouch for? --
and it answers it from EVIDENCE, never from assertion. Two ways, in this order:

  1. the marker's own `checked` list, which the preflight writes by name. Direct evidence: those
     are the structures a worker reported having actually run check_alignment on.
  2. for an older marker with no `checked` list, by RECOMPUTING the marker's population from the
     selection csv the marker names, under the skip list and seeds the marker records, and
     requiring the recomputed digest to equal the digest the marker carries. A match proves the
     marker describes that exact set of structures, because the digest is a sha256 over their unit
     strings; a mismatch means the selection csv has changed since, or is not the file the marker
     came from, and then the marker's structure set is UNKNOWN and this returns None.

THE CHECK KEEPS ITS POWER. A structure the marker does not cover is still refused loudly: the
caller compares its own structure set against what this returns and names the ones outside it.
Nothing here reads a trunk or a label, so a marker that has gone stale -- trunks rebuilt since --
stays stale, exactly as before. Re-run phase_k_alignment_preflight.py in that case.
"""
import csv
import hashlib
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: "500000-500009" as the preflight and the trainer both write it into a marker's `seeds`.
_FLAT = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")


def parse_seed_field(txt, who=""):
    """'500000-500014' or '500000,500003' or a mix -> a set of ints.

    THE SAME GRAMMAR as phase_k_train._parse_seed_field and the preflight's `_ps`, kept identical
    on purpose: a digest only reproduces if every reader expands the column the same way, and the
    bug this module exists to remove was exactly two readers disagreeing about it -- the subset
    tool ignored the column and crossed 488 structures with a flat range of 10. The trainer and
    the subset tool now share this one copy; the preflight keeps its own because it also refuses a
    PARTIAL declaration, which is a check about the csv rather than about the grammar.
    """
    out = set()
    for part in str(txt).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part.lstrip("-"):
            lo, hi = (int(x) for x in part.split("-"))
            if hi < lo:
                raise ValueError(f"{who} seed range {part!r} runs backwards")
            out |= set(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def population(selection, skip, lo, hi, use_seed_column=True):
    """(pdbs, units, digest) exactly as phase_k_alignment_preflight and phase_k_train compute them.

    The row filter is theirs: a row whose `tokens` is not a digit is not a unit, and the skip list
    is matched lowercased. `pdb` is taken RAW, because the digest was hashed over the raw strings.

    use_seed_column=False forces the flat lo-hi cross product even when the csv declares `seeds`,
    which is what lets a caller reproduce a digest written before the column existed.
    """
    rows = [r for r in csv.DictReader(open(selection))
            if str(r.get("tokens", "")).strip().isdigit() and r["pdb"].strip().lower() not in skip]
    pdbs = sorted({r["pdb"].strip() for r in rows})
    seeds_of = {}
    if use_seed_column:
        for r in rows:
            t = str(r.get("seeds", "") or "").strip()
            if t:
                seeds_of[r["pdb"].strip()] = sorted(parse_seed_field(t, f"{selection}:{r['pdb']}"))
    units = sorted(f"{p}/free_{s}.npz" for p in pdbs
                   for s in (seeds_of.get(p) or range(lo, hi + 1)))
    return pdbs, units, hashlib.sha256("\n".join(units).encode()).hexdigest()[:16]


def resolve(path):
    """A marker records its selection as a repo-relative path; the caller's cwd may be elsewhere."""
    for cand in (path, os.path.join(ROOT, path)):
        if cand and os.path.exists(cand):
            return cand
    return None


def skipset(txt):
    return {x.strip().lower() for x in (txt or "").split(",") if x.strip()}


def marker_cover(marker, marker_path=""):
    """(set of lowercased pdbs this marker vouches for, how it was established) or (None, why not).

    The second element is phrased to follow the word "it", so a caller can drop it into either an
    acceptance line or a refusal without reformatting: "it names 488 structure(s) in its `checked`
    list", "it records no `checked` list, and recomputing ... does NOT reproduce its digest".

    `complete` is a precondition, not a detail: an incomplete marker carries the whole
    population's digest over a slice of the structures -- the false-authorisation shape review
    round 5 reproduced -- so neither route below may be taken for one. The caller still reads `ok`
    itself, because a marker can be complete and failing.
    """
    if not marker.get("complete"):
        return None, (f"does not record complete=true (checked "
                      f"{marker.get('n_structures')} of "
                      f"{marker.get('n_manifest_structures', '?')} structure(s))")

    checked = marker.get("checked") or []
    if checked:
        return ({str(p).strip().lower() for p in checked},
                f"names {len(checked)} structure(s) in its `checked` list")

    # NO `checked` LIST, so the structure set has to be recomputed and then PROVEN by the digest.
    sel = marker.get("manifest_selection") or ""
    recorded = marker.get("manifest_digest")
    if not sel or not recorded:
        return None, ("records no `checked` list and no manifest_selection/manifest_digest pair "
                      "to recompute one from")
    path = resolve(sel)
    if path is None:
        return None, (f"records no `checked` list and its manifest_selection {sel!r} is not on "
                      f"disk, so its structure set cannot be recomputed")

    skip = skipset(marker.get("manifest_skip"))
    seeds_txt = str(marker.get("seeds") or "")
    m = _FLAT.match(seeds_txt)
    lo, hi = (int(m.group(1)), int(m.group(2))) if m else (0, -1)
    # BOTH SEED GRAMMARS ARE TRIED AND THE DIGEST DECIDES WHICH WAS RIGHT. A marker written before
    # the `seeds` column existed records a flat range over a csv that now carries the column, and a
    # marker written after records "per-structure via <csv>". Guessing from the string alone would
    # refuse one of those two; guessing wrong here cannot pass anything, because the only thing
    # that makes the recomputation count is reproducing the recorded sha256 over the unit strings.
    # A flat range is only a candidate when the marker recorded one -- "per-structure via <csv>"
    # leaves no lo-hi to use.
    for use_col in ([False, True] if m else [True]):
        try:
            pdbs, units, digest = population(path, skip, lo, hi, use_seed_column=use_col)
        except (ValueError, KeyError, OSError):
            continue
        if digest == recorded:
            return ({p.strip().lower() for p in pdbs},
                    f"vouches for the {len(pdbs)} structure(s) of {sel} -- recomputing that csv "
                    f"under the marker's own skip list and seeds"
                    + ("" if use_col else " (a flat range)")
                    + f" reproduces its digest {digest} over {len(units)} unit(s)")
    return None, (f"records no `checked` list, and recomputing {sel} under its own skip list "
                  f"and seeds {seeds_txt!r} does NOT reproduce its digest {recorded}, so the set "
                  f"of structures it checked is unknown -- the selection csv has changed since the "
                  f"marker was written, or is not the file it came from"
                  + (f" ({marker_path})" if marker_path else ""))
