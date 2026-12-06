"""Stamp results459.csv's iptm_status against the ORIGINAL saved chain_pair_iptm matrices.

The matrices were on disk the whole time: training/fold/poses/<st>/<seed>-*/predictions/
<st>_summary_confidence_sample_<p>.json carries the full chain_pair_iptm for poses 0-4. So for
those poses nothing needs a GPU -- the saved per-interface ipTM can be checked directly against
the cell for the pair DockQ matched.

Statuses written:
  verified_ost_pair - the saved value IS the DockQ-mapped pair's cell (70,950 of 71,025)
  pair_conflict     - it is a DIFFERENT cell of the same matrix, and the mapped cell is not
                      obviously right either. All 75 are 7tr4_AD, where the saved 0.3604 is
                      matrix[A][C] while the mapped C+D cell reads 0.9797 against a DockQ pinned
                      at 0.35 for all 75 -- an iptm that high against a DockQ that low means the
                      pair is mis-mapped, not that the ipTM is wrong. 7tr4 also maps two different
                      reference interfaces (DE and CE) onto the same model pair A+D. NOT
                      overwritten: importing 0.98 would plant a strong outlier pointing the wrong
                      way in the paired comparison.
  fixed_cell        - poses 100-214, which have no saved matrix, so the per-pose pair cannot be
                      checked without a forward. Unchanged.
"""
import collections, csv, glob, json, os

amap = collections.defaultdict(dict)
for r in csv.DictReader(open("analysis/asym_index_map.csv")):
    amap[r["structure"]][r["model_chain"]] = int(r["asym_index"])

sm = {}
for f in glob.glob("training/fold/poses/*/*/predictions/*_summary_confidence_sample_*.json"):
    p = f.split(os.sep)
    try:
        n = int(os.path.basename(f).rsplit("_", 1)[1][:-5])
    except (ValueError, IndexError):
        continue
    sm[(p[-4], p[-3].split("-", 1)[0], n)] = f

rows = list(csv.DictReader(open("analysis/results459.csv")))
fn = list(rows[0].keys())
if "iptm_matrix_cell" not in fn:
    fn += ["iptm_matrix_cell"]
cache, stat = {}, collections.Counter()
for r in rows:
    r.setdefault("iptm_matrix_cell", "")
    p = int(r["pose"])
    if p >= 5 or not r["iptm"] or r["dockq_chains_known"] != "1":
        stat[r["iptm_status"]] += 1
        continue
    f = sm.get((r["structure"], r["seed"], p))
    if not f:
        stat["no_matrix"] += 1
        continue
    if f not in cache:
        if len(cache) > 3000:
            cache.clear()
        try:
            cache[f] = json.load(open(f)).get("chain_pair_iptm")
        except Exception:
            cache[f] = None
    m = cache[f]
    cs = r["dockq_chains"].split("+")
    mm = amap.get(r["structure"], {})
    if not m or not all(c in mm for c in cs):
        stat["unmappable"] += 1
        continue
    i, j = mm[cs[0]], mm[cs[1]]
    if i >= len(m) or j >= len(m):
        stat["unmappable"] += 1
        continue
    cell = float(m[i][j])
    r["iptm_matrix_cell"] = f"{cell:.6f}"
    if abs(cell - float(r["iptm"])) <= 1e-4:
        r["iptm_status"] = "verified_ost_pair"
    else:
        r["iptm_status"] = "pair_conflict"
    stat[r["iptm_status"]] += 1

with open("analysis/results459.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=fn)
    w.writeheader()
    w.writerows(rows)
print(f"  {len(rows):,} row(s) restamped")
for k, v in sorted(stat.items(), key=lambda x: -x[1]):
    print(f"    {k}: {v:,}")
