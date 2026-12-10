"""Build MSA-backed Protenix jobs and keep model inputs separate from references."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import string
from tempfile import TemporaryDirectory

from verify_and_install import read_query


def csv_rows(file):
    with file.open(newline="") as stream:
        yield from csv.DictReader(stream)


def write_csv(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_split(release, split, pilot, read_query):
    preflight = release / f"protein_{split}_preflight"
    structures = {row["instance"]: row for row in csv_rows(preflight / "structures.csv")}
    paths = {}
    if pilot:
        table = preflight / "msa_inventory.csv"
        for row in csv_rows(table):
            if row["status"] == "exact_cached_pair":
                paths[row["query_id"]] = (row["paired_msa"], row["unpaired_msa"])
        chain_table = preflight / "chain_queries.csv"
    else:
        chain_table = release / "msa_ready" / f"{split}_chain_msas.csv"
    chains = defaultdict(list)
    sequences = {}
    for row in csv_rows(chain_table):
        key = row["query_id"]
        if not pilot or key in paths:
            paired, unpaired = (
                paths[key] if pilot else (row["paired_msa"], row["unpaired_msa"])
            )
            aligned = tuple(str((release.parent / path).resolve(strict=True)) for path in (paired, unpaired))
            if key not in sequences:
                query = read_query(Path(aligned[0]))
                if (
                    query != read_query(Path(aligned[1]))
                    or hashlib.sha256(query.encode("ascii")).hexdigest()[:24] != key
                ):
                    raise ValueError(f"MSA query mismatch for {key}")
                sequences[key] = (query, aligned)
            query, expected = sequences[key]
            if aligned != expected:
                raise ValueError(f"Different alignment files for the same query {key}")
            chains[row["instance"]].append((row["chain"], row["role"], query, *aligned))
    inputs = []
    for instance, structure in structures.items():
        chain_rows = chains[instance]
        if len(chain_rows) != int(structure["chain_inputs"]):
            if pilot:
                continue
            raise ValueError(f"Missing chains for {instance}")
        if not 2 <= len(chain_rows) <= len(string.ascii_uppercase):
            raise ValueError(f"Unexpected chain count for {instance}")
        reference = (release / "splits_final" / structure["cif_file"]).resolve(strict=True)
        inputs.append((structure, reference, chain_rows))
    return inputs


def select_pilot(inputs):
    """Span sequence lengths and include a multi-antigen case using train entries."""
    length = lambda item: sum(len(chain[2]) for chain in item[2])
    ordered = sorted(inputs, key=lambda item: (length(item), item[0]["instance"]))
    cases = [ordered[min(len(ordered) - 1, int(len(ordered) * p))]
             for p in (0.10, 0.35, 0.50, 0.70, 0.90)]
    multi = [item for item in ordered if sum(chain[1] == "antigen" for chain in item[2]) > 1]
    if multi:
        cases.append(multi[len(multi) // 2])
    return list({item[0]["instance"]: item for item in cases}.values())


def build(release, pilot):

    prep = release / "fold_preflight"
    destination = prep / ("cached_pilot" if pilot else "msa_only_jobs")
    if destination.exists():
        raise FileExistsError(destination)
    splits = ("train",) if pilot else ("train", "test")
    if not pilot and not (release / "msa_ready" / "summary.json").is_file():
        raise FileNotFoundError("Paired and unpaired MSAs have not passed final verification.")
    if pilot:
        scoring_references = {}
        scoring_labels = {}
    else:
        scoring = prep / "scoring_references"
        scoring_references = {
            row["instance"]: row for row in csv_rows(scoring / "instances.csv")
        }
        scoring_labels = {
            (row["instance"], row["reference_auth_chain"]): row["reference_label_chain"]
            for row in csv_rows(scoring / "chains.csv")
        }
    jobs = {}
    instance_rows, chain_rows = [], []
    for split in splits:
        inputs = load_split(release, split, pilot, read_query)
        if pilot:
            inputs = select_pilot(inputs)
        elif len(inputs) != {"train": 4180, "test": 822}[split]:
            raise ValueError(f"Wrong number of published {split} examples")
        for structure, reference, chains in inputs:
            seqs = []
            instance = structure["instance"]
            for i, (_ref_chain, _role, seq, paired, unpaired) in enumerate(chains):
                seqs.append({"proteinChain": {
                    "sequence": seq, "count": 1, "id": [string.ascii_uppercase[i]],
                    "pairedMsaPath": paired, "unpairedMsaPath": unpaired,
                }})
            payload = json.dumps(seqs, sort_keys=True, separators=(",", ":"))
            fingerprint = hashlib.sha256(payload.encode("ascii")).hexdigest()
            input_id = "msa_" + fingerprint[:24]
            job = (split, seqs, fingerprint)
            previous = jobs.setdefault(input_id, job)
            if previous != job:
                raise ValueError(f"Ambiguous model input {input_id} across the published splits")
            scoring_cif = ""
            if not pilot:
                scoring_record = scoring_references[instance]
                if scoring_record["split"] != split or Path(scoring_record["source_cif"]) != reference:
                    raise ValueError(f"Mismatched verified reference for {instance}")
                scoring_cif = str(Path(scoring_record["scoring_cif"]).resolve(strict=True))
            instance_rows.append({
                "split": split, "instance": instance, "pdb_id": structure["pdb_id"],
                "ab_ag_cluster": structure["ab_ag_cluster"], "reference_cif": str(reference),
                "scoring_reference_cif": scoring_cif,
                "input_id": input_id, "tokens_nominal": sum(len(chain[2]) for chain in chains),
            })
            for seq, (ref_chain, role, *_features) in zip(seqs, chains, strict=True):
                chain_rows.append({
                    "instance": instance, "input_id": input_id, "role": role,
                    "reference_annotated_chain": ref_chain,
                    "reference_label_chain": "" if pilot else scoring_labels[(instance, ref_chain)],
                    "model_chain": seq["proteinChain"]["id"][0],
                })
    with TemporaryDirectory(prefix=".fold-inputs-", dir=prep) as temp:
        output = Path(temp) / destination.name
        directory = output / "protenix"
        directory.mkdir(parents=True)
        for input_id, (split, seqs, fingerprint) in jobs.items():
            name = f"{input_id}-final-updated.json"
            (directory / name).write_text(json.dumps([{"name": input_id, "sequences": seqs}]) + "\n")
        write_csv(output / "instances.csv", instance_rows)
        write_csv(output / "chain_roles.csv", chain_rows)
        write_csv(output / "model_inputs.csv", [
            {"split": split, "input_id": key, "model_input_sha256": fingerprint,
             "protenix_job": f"protenix/{key}-final-updated.json"}
            for key, (split, _, fingerprint) in jobs.items()
        ])
        stats = {
            split: {"reference_instances": sum(row["split"] == split for row in instance_rows),
                    "unique_msa_only_model_inputs": sum(job[0] == split for job in jobs.values())}
            for split in splits
        }
        (output / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        output.rename(destination)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--pilot", action="store_true", help="use a few already cached train cases")
    args = parser.parse_args()
    build(args.release.resolve(), args.pilot)
