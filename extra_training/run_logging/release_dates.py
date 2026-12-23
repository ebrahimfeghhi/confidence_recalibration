"""structure -> release date, for the whole cohort. Two sources, because neither covers it alone.

training/prep/indices.csv carries real dates; all857_indices.csv, both job_indices.csv and
val83_indices.csv carry the placeholder 9999-12-31 for EVERY cohort row, so a date read from the
file the label build uses would be empty. The rest come from the local mmCIF: the initial
deposition date, or revision 1 where that field is absent. A deposition date precedes public
release, so a structure near the cutoff may be classed pre- when it was released just after.
"""
import csv, glob, os, re

R = "/home/ebrahim/confidence_recalibration/extra_training"
DIRS = ["data/rcsb_training_cifs", "SAbDab2_data/rcsb_training_cifs",
        "SAbDab2_data/rcsb_validation_cifs", "SAbDab2_data/rcsb_test180_cifs",
        "training/refs", "validation/refs", "training/prep/job_cifs", "validation/prep/job_cifs"]
DEP = re.compile(r"_pdbx_database_status\.recvd_initial_deposition_date\s+(\S+)")
REV = re.compile(r"^\s*1\s+.*?(\d{4}-\d{2}-\d{2})", re.M)


def cohort():
    s = set()
    for root in ("training", "validation"):
        for d in glob.glob(f"{R}/{root}/fold/trunks/*"):
            if os.path.isdir(d):
                s.add(os.path.basename(d))
    return s


def from_cif(pdb):
    for d in DIRS:
        for name in (f"{pdb}.cif", f"{pdb}.relabelled.cif"):
            p = os.path.join(R, d, name)
            if not os.path.exists(p):
                continue
            try:
                with open(p, errors="ignore") as fh:
                    head = fh.read(400_000)
            except Exception:
                continue
            # REVISION 1 IS THE RELEASE DATE, deposition only a fallback. _pdbx_audit_revision_history
            # ordinal 1 is the date the entry first went public (1a3r: 1998-04-29), which is what a
            # training cutoff is stated against; recvd_initial_deposition_date precedes it, often by
            # months, so preferring deposition misclassifies entries deposited before and released
            # after a cutoff. Using release removes that bias instead of bounding it.
            b = head.find("_pdbx_audit_revision_history")
            if b != -1:
                m2 = REV.search(head[b:b + 20000])
                if m2:
                    return m2.group(1), "cif:release"
            m = DEP.search(head)
            if m and re.match(r"\d{4}-\d{2}-\d{2}", m.group(1)):
                return m.group(1), "cif:deposition"
    return None, None


def dates(want=None):
    want = want or cohort()
    out = {}
    for p in (f"{R}/training/prep/indices.csv",
              f"{R}/protenix_assets/indices/recentPDB_low_homology_maxtoken1536.csv"):
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            for r in csv.DictReader(fh):
                k = (r.get("pdb_id") or "").strip().lower()
                d = (r.get("release_date") or "").strip()
                if k in want and d and d != "9999-12-31":
                    out.setdefault(k, (d, "indices"))
    for pdb in want - set(out):
        d, src = from_cif(pdb)
        if d:
            out[pdb] = (d, src)
    return out


if __name__ == "__main__":
    d = dates()
    with open(f"{R}/analysis/release_dates.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["structure", "release_date", "source"])
        for k in sorted(d):
            w.writerow([k, d[k][0], d[k][1]])
    print(f"{len(d)} structure(s) dated -> analysis/release_dates.csv")
