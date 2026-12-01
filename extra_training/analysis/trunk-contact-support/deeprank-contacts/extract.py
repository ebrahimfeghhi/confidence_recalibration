"""Read unique antibody–antigen residue pairs from the archived DeepRank-Ab atom edges."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
FOLDERS = {"train": "training", "val83": "validation"}


def load_roles(fold, split):
    roles = defaultdict(dict)
    path = fold / ("chain_roles_all.csv" if split == "train" else "chain_roles_all83.csv")
    with path.open() as file:
        for row in csv.DictReader(file):
            roles[row["pdb"]][row["model_chain"]] = row["role"]
    return roles


def collapsed_edges(graph):
    nodes = graph["nodes"][:].astype(str)
    u, v = graph["edge_index"][:].T
    d = graph["edge_data/dist"][:]
    assert (graph["edge_data/type"][:] == b"interface").all()
    assert np.all(d <= 5.00001) and not np.any(nodes[u, 0] == nodes[v, 0])
    forward = (nodes[u, 0] == "A") & (nodes[v, 0] == "B")
    assert set(zip(u[forward], v[forward])) == set(zip(v[~forward], u[~forward]))
    assert len(d) == 2 * forward.sum()
    counts = defaultdict(int)
    for i, j in zip(u[forward], v[forward]):
        counts[int(nodes[i, 1]), nodes[i, 2], int(nodes[j, 1]), nodes[j, 2]] += 1
    return [list(key) + [n] for key, n in sorted(counts.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--roster", type=Path, default=HERE.parent / "poses.csv")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.roster.open() as f:
        roster = list(csv.DictReader(f))
    jobs = defaultdict(list)
    for split, folder in FOLDERS.items():
        fold = args.data_root / folder / "fold"
        roles = load_roles(fold, split)
        for r in [r for r in roster if r["split"] == split]:
            pdb = r["structure"]
            chains = r["model_pair"].split("+")
            [ab] = [c for c in chains if roles[pdb][c] in {"H", "L"}]
            [ag] = [c for c in chains if roles[pdb][c].startswith("ag")]
            [heavy] = [c for c, role in roles[pdb].items() if role == "H"]
            light = [c for c, role in roles[pdb].items() if role == "L"]
            tag = "105-109" if int(r["pose"]) >= 105 else "0-4_100-104"
            archive = fold / "deeprank_features" / f"{pdb}_{ag}__{tag}_graph.hdf5"
            jobs[archive].append(dict(**r, antibody=ab, antigen=ag, heavy=heavy, light=next(iter(light), None)))
    with args.output.open("w") as out:
        for archive, rows in jobs.items():
            with h5py.File(archive) as f:
                for r in rows:
                    key = f"pose{r['seed']}s{r['pose']}"
                    if key not in f:
                        raise KeyError(f"Missing graph {archive.name}/{key}")
                    r["merged_chain_contacts"] = collapsed_edges(f[key])
                    out.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
