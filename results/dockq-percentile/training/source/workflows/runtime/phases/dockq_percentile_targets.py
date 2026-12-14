"""Read pose-specific interface targets for the confidence head."""

from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InterfaceTarget:
    reference_interface: str
    chain_indices: tuple[int, int]
    percentile: float


def load_targets(scores: Path, asym_map: Path, side: str):
    """Index scored interfaces by the pipeline's actual structure, seed, and sample IDs."""
    with asym_map.open(newline="") as stream:
        indices = {
            (row["structure"], row["model_chain"]): int(row["asym_index"])
            for row in csv.DictReader(stream)
        }
    targets = defaultdict(list)
    reference_keys = set()
    pair_keys = set()
    with scores.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["side"] != side:
                continue
            key = row["structure"], int(row["seed"]), int(row["pose"])
            interface = row["interface"]
            reference_key = (*key, interface)
            if reference_key in reference_keys:
                raise ValueError(f"Duplicate percentile label row {reference_key}")
            reference_keys.add(reference_key)
            if row["iptm_status"] == "no_native_interface":
                if row["dockq"] or row["dockq_percentile"]:
                    raise ValueError(f"Excluded interface has a label at {reference_key}")
                continue
            percentile = float(row["dockq_percentile"])
            if not (0 <= percentile <= 1):
                raise ValueError(f"Percentile outside [0, 1] at {reference_key}")
            chains = row["dockq_chains"].split("+")
            if len(chains) != 2 or chains[0] == chains[1]:
                raise ValueError(f"Invalid DockQ chain pair at {reference_key}")
            first, second = sorted(indices[key[0], chain] for chain in chains)
            pair = first, second
            model_key = (*key, pair)
            if model_key in pair_keys:
                raise ValueError(f"Multiple interfaces label the same predicted pair at {model_key}")
            pair_keys.add(model_key)
            targets[key].append(InterfaceTarget(interface, pair, percentile))
    if not targets:
        raise ValueError(f"Found no valid DockQ percentile labels on split {side!r}")
    return {key: tuple(group) for key, group in targets.items()}
