"""Balanced ten-epoch coverage passes for the DockQ percentile objective."""

from collections import defaultdict
from pathlib import Path
import random
from typing import NamedTuple

from epoch_plan import split_global_step

STRUCTURES_PER_STEP = 6
POSES_PER_GROUP = 10
SEEDS = tuple(range(500000, 500015))
POSE_IDS = (*range(5), *range(100, 110), *range(200, 215))
SEEDS_PER_EPOCH = (4, 5) * 5
MAX_STEP_POSES = STRUCTURES_PER_STEP * max(SEEDS_PER_EPOCH) * POSES_PER_GROUP


class SeedGroup(NamedTuple):
    pdb: str
    label: str
    trunks: list[str]
    pose_ids: tuple[int, ...]


def make_pool(flat):
    """Index the declared cache units and require the full 15-seed pool."""
    pool = defaultdict(dict)
    for pdb, label, trunks in flat:
        seed = int(Path(label).stem.removeprefix("free_"))
        if seed in pool[pdb]:
            raise ValueError(f"Duplicate DockQ blueprint for {pdb}/{seed}")
        pool[pdb][seed] = (label, trunks)
    if not pool or any(set(units) != set(SEEDS) for units in pool.values()):
        bad = [pdb for pdb, units in pool.items() if set(units) != set(SEEDS)]
        raise ValueError(f"DockQ coverage needs the 15 saved seeds for every structure; incomplete: {bad[:8]}")
    return dict(pool)


def select_groups(pdb, units, seed, coverage_pass, start, n_seeds):
    """Visit each seed three times across a pass, consuming a distinct pose chunk per visit."""
    order = list(SEEDS)
    random.Random(f"dockq-seeds/{seed}/{pdb}/{coverage_pass}").shuffle(order)
    groups = []
    for slot in range(start, start + n_seeds):
        visit, index = divmod(slot, len(order))
        selected_seed = order[index]
        poses = list(POSE_IDS)
        random.Random(f"dockq-poses/{seed}/{pdb}/{selected_seed}/{coverage_pass}").shuffle(poses)
        offset = visit * POSES_PER_GROUP
        label, trunks = units[selected_seed]
        groups.append(SeedGroup(pdb, label, trunks, tuple(poses[offset:offset + POSES_PER_GROUP])))
    return groups


def epoch_steps(pool, seed, epoch, world, rank_cost):
    """Yield each update's exact global pose count and the whole seed groups assigned to ranks."""
    coverage_pass, epoch_in_pass = divmod(epoch, len(SEEDS_PER_EPOCH))
    offset = sum(SEEDS_PER_EPOCH[:epoch_in_pass])
    n_seeds = SEEDS_PER_EPOCH[epoch_in_pass]
    structures = sorted(pool)
    random.Random(f"dockq-structures/{seed}/{epoch}").shuffle(structures)
    for step, start in enumerate(range(0, len(structures), STRUCTURES_PER_STEP)):
        groups = [group for pdb in structures[start:start + STRUCTURES_PER_STEP]
                  for group in select_groups(pdb, pool[pdb], seed, coverage_pass, offset, n_seeds)]
        count = len(groups) * POSES_PER_GROUP
        yield count, split_global_step(groups, world, (step + epoch) % world, rank_cost)


def rows_for_samples(saved_ids, selected_ids):
    """Translate planned sample IDs to the cache's original row order."""
    if len(saved_ids) != len(POSE_IDS) or set(saved_ids) != set(POSE_IDS):
        raise ValueError("DockQ coverage requires all 30 saved sample IDs in each blueprint")
    if len(selected_ids) != POSES_PER_GROUP or len(set(selected_ids)) != POSES_PER_GROUP:
        raise ValueError("DockQ coverage needs ten distinct sample IDs per seed group")
    row_by_id = {sample: row for row, sample in enumerate(saved_ids)}
    try:
        return [row_by_id[sample] for sample in selected_ids]
    except KeyError as exc:
        raise ValueError(f"Scheduled pose {exc.args[0]} does not exist in the cached blueprint") from exc


def choose_scorable_crop(rows, allowed, epoch, asym_ids, pose_patterns):
    """Maximize visible targets with at least one per pose, breaking ties by crop rotation."""
    start = epoch % len(allowed)
    pairs = {pair for options in pose_patterns for pair in options}
    n_targets = sum(len(options) * count for options, count in pose_patterns.items())
    best_crop = None
    best_score = -1
    for offset in range(len(allowed)):
        crop = int(allowed[(start + offset) % len(allowed)])
        chains = set(asym_ids[rows[crop]])
        visible = {pair for pair in pairs if all(chain in chains for chain in pair)}
        if visible == pairs:
            return crop
        covered = [(sum(pair in visible for pair in options), count)
                   for options, count in pose_patterns.items()]
        if covered and min(n for n, _ in covered) > 0:
            score = sum(n * count for n, count in covered)
            if score > best_score:
                best_crop, best_score = crop, score
    if best_crop is None:
        raise ValueError("No allowed crop covers at least one scored interface for every scheduled pose")
    return best_crop
