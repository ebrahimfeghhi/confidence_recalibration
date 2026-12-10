"""Prepare unambiguous scoring-chain labels and verify all affected coordinates."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import gemmi

from audit_reference_chains import rows, write_rows


def atom_identity(structure):
    for model in structure:
        for chain in model:
            for residue in chain:
                for atom in residue:
                    yield (
                        chain.name, residue.seqid.num, residue.seqid.icode, residue.name,
                        atom.name, atom.altloc, atom.element.name, atom.pos.x, atom.pos.y, atom.pos.z,
                    )


def relabel_unique(source, destination):
    """Assign a unique label_asym_id per auth chain and preserve the atom coordinates."""
    structure = gemmi.read_structure(str(source))
    structure.setup_entities()
    labels = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    for chain in structure[0]:
        label = next(labels)
        for residue in chain:
            residue.subchain = label
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    structure.make_mmcif_document().write_file(str(destination))
    return destination


def main(release):
    prep = release / "fold_preflight"
    destination = prep / "scoring_references"
    if destination.exists():
        raise FileExistsError(destination)
    annotations = {}
    for row in rows(prep / "reference_chain_audit.csv"):
        annotations.setdefault(row["instance"], []).append(row)

    with TemporaryDirectory(prefix=".scoring-references-", dir=prep) as temp:
        output = Path(temp) / destination.name
        new = output / "normalized"
        new.mkdir(parents=True)
        chain_records, references = [], []
        for split in ("train", "test"):
            cohort = release / f"protein_{split}_preflight" / "structures.csv"
            for record in rows(cohort):
                instance = record["instance"]
                source = release / "splits_final" / record["cif_file"]
                scoring_cif = source
                entries = annotations[instance]
                status = {row["status"] for row in entries}
                if not status <= {"verified", "shared_label"}:
                    raise ValueError(f"Unmapped reference chain in {instance}: {status}")
                needs_relabel = "shared_label" in status
                if needs_relabel:
                    staged = new / source.name
                    original = gemmi.read_structure(str(source))
                    if len(original) != 1:
                        raise ValueError(f"Expected a single reference model for {instance}")
                    relabel_unique(str(source), str(staged))
                    relabelled = gemmi.read_structure(str(staged))
                    for before, after in zip(atom_identity(original), atom_identity(relabelled), strict=True):
                        if before[:7] != after[:7] or any(abs(a - b) > 1e-5 for a, b in zip(before[7:], after[7:])):
                            raise ValueError(f"Reference atoms changed during relabeling in {instance}")
                    block = gemmi.cif.read(str(staged)).sole_block()
                    pairs = {tuple(r) for r in block.find("_atom_site.", ["auth_asym_id", "label_asym_id"])}
                    auth_to_label = dict(pairs)
                    if len(pairs) != len(auth_to_label) or len(set(auth_to_label.values())) != len(pairs):
                        raise ValueError(f"Scoring reference still has ambiguous labels for {instance}")
                    scoring_cif = destination / "normalized" / source.name
                else:
                    auth_to_label = {
                        row["reference_auth_chain"]: row["reference_label_chains"] for row in entries
                    }
                references.append({
                    "instance": instance, "split": split, "source_cif": str(source),
                    "scoring_cif": str(scoring_cif), "normalized": needs_relabel,
                })
                chain_records.extend({
                    "instance": instance, "role": row["role"],
                    "reference_auth_chain": row["reference_auth_chain"],
                    "reference_label_chain": auth_to_label[row["reference_auth_chain"]],
                } for row in entries)
        write_rows(output / "instances.csv", references)
        write_rows(output / "chains.csv", chain_records)
        output.rename(destination)
    print(f"{len(references)} references, {sum(r['normalized'] for r in references)} relabelled copies")
    print(f"{len(chain_records)} mapped reference chains")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
