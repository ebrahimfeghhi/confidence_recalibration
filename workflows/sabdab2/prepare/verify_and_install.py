"""Verify the prepared MSAs and publish the two instance-to-MSA manifests."""

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_query(path):
    with path.open() as stream:
        header = stream.readline()
        sequence = []
        for line in stream:
            if line.startswith(">"):
                break
            sequence.append(line.strip())
    if not header.startswith(">") or not sequence:
        raise ValueError(f"Missing query in {path}")
    return "".join(sequence)


def verify_pair(paired, unpaired, query_id, length):
    query = read_query(paired)
    if (
        len(query) != length
        or hashlib.sha256(query.encode("ascii")).hexdigest()[:24] != query_id
        or query != read_query(unpaired)
    ):
        raise ValueError(f"MSA query mismatch for {query_id}: {paired}, {unpaired}")


def check_install_space(release, alignments):
    files = list(alignments.glob("*/*.a3m"))
    required = sum((p.stat().st_size + 4095) // 4096 * 4096 for p in files)
    required += 8 * 1024**3
    filesystem = subprocess.check_output(
        ["findmnt", "-T", str(release), "-n", "-o", "SOURCE"], text=True
    ).strip()
    quota = subprocess.check_output(["quota", "-w", "-p"], text=True)
    entry = next(line.split() for line in quota.splitlines() if line.split()[:1] == [filesystem])
    used, hard = int(entry[1].rstrip("*")), int(entry[3])
    remaining = min((hard - used) * 1024, shutil.disk_usage(release).free)
    if remaining < required:
        raise RuntimeError(
            f"Home quota has {remaining / 1024**3:.1f} GiB free. "
            f"Installing the final alignments needs {required / 1024**3:.1f} GiB "
            "including an 8 GiB reserve. Outputs are still on scratch."
        )


def main(release, alignments):
    data = release.parent
    destination = release / "msa_ready"
    if destination.exists():
        raise FileExistsError(destination)
    check_install_space(release, alignments)

    with TemporaryDirectory(prefix=".msa-install-", dir=release) as temp:
        staging = Path(temp) / destination.name
        new = staging / "alignments"
        new.mkdir(parents=True)
        inventory = {}
        summary = {}
        searched_ids = {p.name for p in alignments.iterdir() if p.is_dir()}
        for split, expected_structures in (("train", 4180), ("test", 822)):
            source = release / f"protein_{split}_preflight"
            structures = {
                row["instance"]: int(row["chain_inputs"])
                for row in read_csv(source / "structures.csv")
            }
            if len(structures) != expected_structures or min(structures.values()) < 2:
                raise ValueError(f"Unexpected structure coverage for {split}")
            split_inventory = {}
            for row in read_csv(source / "msa_inventory.csv"):
                query_id = row["query_id"]
                length = int(row["length"])
                if query_id in inventory:
                    raise ValueError(f"Unexpected repeated query {query_id}")
                if row["status"] == "exact_cached_pair":
                    paths = {key: data / row[key] for key in ("paired_msa", "unpaired_msa")}
                    verify_pair(*paths.values(), query_id, length)
                elif row["status"] == "needs_msa" and query_id in searched_ids:
                    folder = alignments / query_id
                    paired, unpaired = folder / "pairing.a3m", folder / "non_pairing.a3m"
                    verify_pair(paired, unpaired, query_id, length)
                    (new / query_id).mkdir()
                    paths = {}
                    for key, file in (("paired_msa", paired), ("unpaired_msa", unpaired)):
                        shutil.copyfile(file, new / query_id / file.name)
                        paths[key] = destination / "alignments" / query_id / file.name
                else:
                    raise ValueError(f"Missing or unexpected alignment for {query_id}")
                record = {
                    "query_id": query_id,
                    "length": length,
                    "source": "cached" if row["status"] == "exact_cached_pair" else "new",
                    **{key: str(file.relative_to(data)) for key, file in paths.items()},
                }
                inventory[query_id] = record
                split_inventory[query_id] = record
            chains = read_csv(source / "chain_queries.csv")
            seen = set()
            for row in chains:
                key = (row["instance"], row["chain"])
                if key in seen:
                    raise ValueError(f"Duplicate chain in {split}: {key}")
                seen.add(key)
                structures[row["instance"]] -= 1
                alignment = split_inventory[row["query_id"]]
                row.update({key: alignment[key] for key in ("paired_msa", "unpaired_msa")})
            if any(structures.values()):
                raise ValueError(f"Incomplete chain manifest for {split}")
            write_csv(staging / f"{split}_chain_msas.csv", chains)
            summary[split] = {
                "structures": len(structures),
                "chains": len(chains),
                "cached_unique_msas": sum(r["source"] == "cached" for r in split_inventory.values()),
                "new_unique_msas": sum(r["source"] == "new" for r in split_inventory.values()),
            }
        if searched_ids != {key for key, record in inventory.items() if record["source"] == "new"}:
            raise ValueError("Search outputs differ from the combined train and test inventory.")
        write_csv(staging / "msa_inventory.csv", list(inventory.values()))
        (staging / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(destination)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
