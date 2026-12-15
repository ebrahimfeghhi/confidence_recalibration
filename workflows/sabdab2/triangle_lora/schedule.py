"""Deterministic 30-input updates with exact epoch coverage."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import random

POSES_PER_SEED = 30
POSES_PER_GROUP = 10
INPUTS_PER_UPDATE = 30
UPDATES_PER_EPOCH = 1068
POSES_PER_EPOCH = 320250


def rng(*parts):
    return random.Random(sha256(json.dumps(parts).encode()).digest())


def group_key(group):
    return group["input_id"], str(group["seed"])


def make_schedule(groups, epoch, *, expected_inputs=2135):
    by_input = defaultdict(list)
    for group in groups:
        by_input[group["input_id"]].append(group)
    if len(by_input) != expected_inputs or any(
        len(seeds) != 5 or len({group_key(group) for group in seeds}) != 5
        for seeds in by_input.values()
    ):
        raise ValueError("Expected five distinct seeds for every frozen Train input")
    inputs = sorted(by_input)
    rng("inputs", epoch).shuffle(inputs)
    for input_id in inputs:
        by_input[input_id].sort(key=group_key)
        rng("seeds", epoch, input_id).shuffle(by_input[input_id])

    bundles = []
    for seed_slot in range(5):
        for input_id in inputs:
            group = by_input[input_id][seed_slot]
            if len(group["instances"]) != 1:
                raise ValueError("Each training seed must have exactly one rotating reference")
            poses = list(range(POSES_PER_SEED))
            rng("poses", epoch, *group_key(group)).shuffle(poses)
            bundles.append((group, poses))
    window_count, remainder = divmod(len(bundles), INPUTS_PER_UPDATE)
    batches = []
    for window in range(window_count + bool(remainder)):
        start = window * INPUTS_PER_UPDATE
        bundles_in_window = bundles[start:start + INPUTS_PER_UPDATE]
        groups_in_window = [
            {**group, "samples": poses[offset:offset + POSES_PER_GROUP]}
            for offset in range(0, POSES_PER_SEED, POSES_PER_GROUP)
            for group, poses in bundles_in_window
        ]
        # Each complete window holds three groups of poses for each distinct
        # input and seed. The last window merges any leftover bundles below.
        if len(bundles_in_window) == INPUTS_PER_UPDATE:
            batches.extend((window, groups_in_window[i:i + INPUTS_PER_UPDATE])
                           for i in range(0, len(groups_in_window), INPUTS_PER_UPDATE))
        else:
            # Carry this tail up to the final full window when fewer than 30
            # distinct inputs remain. Rechunk both windows together.
            tail_start = start - INPUTS_PER_UPDATE
            tail_bundles = bundles[tail_start:]
            tail_groups = [
                {**group, "samples": poses[offset:offset + POSES_PER_GROUP]}
                for offset in range(0, POSES_PER_SEED, POSES_PER_GROUP)
                for group, poses in tail_bundles
            ]
            batches[-3:] = [(window - 1, tail_groups[i:i + INPUTS_PER_UPDATE])
                            for i in range(0, len(tail_groups), INPUTS_PER_UPDATE)]

    coverage = Counter()
    for _, batch in batches:
        if len({row["input_id"] for row in batch}) != len(batch):
            raise ValueError("An optimizer update repeats a model input")
        for row in batch:
            coverage.update((*group_key(row), pose) for pose in row["samples"])
    expected = {(*group_key(group), pose) for group in groups for pose in range(POSES_PER_SEED)}
    if coverage.keys() != expected or any(count != 1 for count in coverage.values()):
        raise ValueError("Training schedule must cover each input/seed/pose exactly once")
    if expected_inputs == 2135 and (
        len(batches) != UPDATES_PER_EPOCH or len(coverage) != POSES_PER_EPOCH
        or [len(batch) for _, batch in batches] != [30] * 1067 + [15]
    ):
        raise ValueError("Unexpected full or partial update counts")
    return batches


def schedule_digest(batches):
    ordered = [[window, [[*group_key(row), row["instances"][0], row["samples"]] for row in batch]]
               for window, batch in batches]
    return sha256(json.dumps(ordered, separators=(",", ":")).encode()).hexdigest()


def full_head_schedule(groups, epoch, global_batches):
    """Keep the full-head control's ten complete seed bundles per update."""
    batches = [
        (window, [{**row, "samples": list(range(POSES_PER_SEED))} for row in batch])
        for window, (batch, _) in enumerate(global_batches(groups, epoch))
    ]
    expected = {group_key(row) for row in groups}
    assigned = [group_key(row) for _, batch in batches for row in batch]
    counts = [sum(len(row["samples"]) for row in batch) for _, batch in batches]
    if (len(expected) * POSES_PER_SEED != POSES_PER_EPOCH or set(assigned) != expected
            or len(assigned) != len(expected) or counts != [300] * 1067 + [150]):
        raise ValueError("Full-head schedule does not cover every seed bundle exactly once")
    return batches
