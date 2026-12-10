"""Record reference chain IDs for the Oxford train and test examples."""

import csv
from pathlib import Path
import sys

import gemmi


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, records):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def inspect_reference(path):
    block = gemmi.cif.read(str(path)).sole_block()
    pairs = {
        tuple(row) for row in block.find("_atom_site.", ["auth_asym_id", "label_asym_id"])
    }
    if not pairs:
        raise ValueError(f"No chains in {path}")
    return pairs


def main(release):
    report = []
    for split in ("train", "test"):
        folder = release / f"protein_{split}_preflight"
        structures = {
            row["instance"]: release / "splits_final" / row["cif_file"]
            for row in rows(folder / "structures.csv")
        }
        references = {instance: inspect_reference(path) for instance, path in structures.items()}
        for chain in rows(folder / "chain_queries.csv"):
            instance, auth = chain["instance"], chain["chain"]
            pairs = references[instance]
            labels = sorted(label for a, label in pairs if a == auth)
            if len(labels) == 1:
                shared = sum(l == labels[0] for _, l in pairs) > 1
                status = "shared_label" if shared else "verified"
            else:
                status = "missing_auth" if not labels else "multiple_labels"
            report.append({
                "split": split, "instance": instance, "role": chain["role"],
                "reference_auth_chain": auth, "reference_label_chains": "|".join(labels),
                "status": status,
            })
    write_rows(release / "fold_preflight" / "reference_chain_audit.csv", report)
    for status in sorted({row["status"] for row in report}):
        selected = [row for row in report if row["status"] == status]
        print(status, len(selected), "chain rows", len({r["instance"] for r in selected}), "instances")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
