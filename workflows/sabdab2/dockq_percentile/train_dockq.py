"""Fine-tune the active native confidence pair stack with raw DockQ percentile MSE."""

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from paths import BUNDLE, COHORT, LIBRARY, RUN, SHIPPED, WORKFLOW

SOURCE = Path(__file__).resolve().parent
REPOSITORY = SOURCE.parents[2]
sys.path.insert(1, str(WORKFLOW))
sys.path.insert(2, str(REPOSITORY / "results/dockq-percentile/training/source/workflows/runtime/phases"))

import numpy as np
import torch
import torch.distributed as dist

from build_targets import MANIFEST, TARGETS, INTERFACE, POSES, SEEDS
from dockq_percentile_readout import DockQPercentileReadout
from native_cached_pae import NativeCachedPAE
from report import summarize, write_summary
from train import (ADAMW, GRAD_CLIP, WARMUP, assign_ranks, evaluation_output, file_sha256,
                   global_batches, inventories, load_batch, prefetch, training_groups_for_epoch)

CROP = 768
HEAD_LR = .0001
READOUT_LR = .001
MODEL_INPUTS = ("s_inputs", "single", "pair", "positions")
COLUMNS = ("input_id", *INTERFACE, "seed", "sample_id", "model_chain1", "model_chain2",
           "dockq", "dockq_percentile", "shipped_iptm", "predicted_percentile")


def read_targets(input_id):
    with np.load(TARGETS / f"{input_id}.npz", allow_pickle=False) as file:
        return dict(zip(map(tuple, file["keys"]), file["values"], strict=True))


def requests_for_case(case, values):
    posed = [[] for _ in range(POSES)]
    seed_index = SEEDS.index(case["seed"])
    for row in case["scores"]:
        if row["status"] != "scored":
            continue
        sample = int(row["sample_id"])
        key = tuple(row[name] for name in INTERFACE)
        pair = tuple(sorted((int(case["chain_axes"][row["model_chain1"]]),
                             int(case["chain_axes"][row["model_chain2"]]))))
        if pair[0] == pair[1]:
            raise ValueError(f"Scored interface uses the same model chain twice: {key}")
        posed[sample].append((pair, float(values[key][seed_index, sample]), row))
    return posed


def schedule_crop_samples(cases, pose_order):
    """Pair the original sample ID used by the targets with its position within the crop."""
    if len({(case["instance"], case["seed"]) for case in cases}) != 1:
        raise ValueError("An optimizer group must contain one reference and seed")
    locations = {}
    for index, case in enumerate(cases):
        poses = case.get("pose_indices", range(POSES))
        if len(poses) != len(case["positions"]):
            raise ValueError("Mapped crop has the wrong number of pose coordinates")
        for local, pose in enumerate(poses):
            if pose in locations:
                raise ValueError(f"Pose {pose} appears in multiple crop groups")
            locations[pose] = (index, local)
    if locations.keys() != set(range(POSES)):
        raise ValueError("Mapped crops must partition all 30 scheduled poses")
    scheduled = [[] for _ in cases]
    for pose in pose_order:
        index, local = locations[pose]
        scheduled[index].append((pose, local))
    return scheduled


def to_device(case, device):
    out = {name: case[name].to(device) for name in MODEL_INPUTS}
    out["features"] = {name: case["features"][name].to(device)
                       for name in ("asym_id", "distogram_rep_atom_mask")}
    return out


class PairSelection:
    def __init__(self, host, device):
        asym = np.asarray(host["features"]["asym_id"])
        self.tokens = len(asym)
        self.chains = {int(chain): torch.from_numpy(np.flatnonzero(asym == chain)).to(device)
                       for chain in np.unique(asym)}
        self.indices = {}

    def pair_indices(self, pair):
        if pair not in self.indices:
            first, second = (self.chains.get(chain) for chain in pair)
            indices = None
            if first is not None and second is not None:
                edges = first[:, None] * self.tokens + second
                reverse = second[:, None] * self.tokens + first
                indices = torch.cat((edges.flatten(), reverse.flatten()))
            self.indices[pair] = indices
        return self.indices[pair]

    def score(self, output, readout, requests):
        indices = [self.pair_indices(pair) for pair, _, _ in requests]
        blocks = output.flatten(0, 2).index_select(0, torch.cat(indices))
        return torch.stack([readout(block) for block in blocks.split([len(index) for index in indices])])


class Arm:
    def __init__(self, device):
        self.device = device
        checkpoint = torch.load(SHIPPED, weights_only=True, map_location="cpu", mmap=True)
        checkpoint = checkpoint.get("model", checkpoint)
        required = {"linear_no_bias_d", "linear_no_bias_d_wo_onehot", "pae_ln", "linear_no_bias_pae"}
        named = {name.removeprefix("module.").removeprefix("confidence_head."): value.float()
                 for name, value in checkpoint.items()
                 if name.removeprefix("module.").startswith("confidence_head.")
                 and name.rsplit(".", 2)[-2] in required}
        del checkpoint
        self.native = NativeCachedPAE(LIBRARY, BUNDLE, named, torch.cuda.current_stream(),
                                      train_full=True, pair_features=True)
        self.weights, self.gradient, self.layout = self.native.bind_training(device)
        if any("paeLogits" in name for name, _ in self.layout):
            raise ValueError("The unused PAE projection remains in the percentile parameter layout")
        torch.manual_seed(20261209)
        self.readout = DockQPercentileReadout(self.native.dimensions[0]).to(device)
        self.parameters = (self.weights, *self.readout.parameters())
        self.optimizer = torch.optim.AdamW(
            [{"params": [self.weights], "peak_lr": HEAD_LR, "lr": HEAD_LR},
             {"params": list(self.readout.parameters()), "peak_lr": READOUT_LR, "lr": READOUT_LR}],
            fused=True, **ADAMW,
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.weights.grad = self.gradient
        self.step = 0

    def batch_backward(self, cases, values, total, sample_limit=POSES):
        first = cases[0]
        request_lists = requests_for_case(first, values)
        seed = f"{first['instance']}/{first['seed']}/0".encode()
        rng_seed = int.from_bytes(hashlib.sha256(seed).digest()[:8], "little")
        pose_order = np.random.default_rng(rng_seed).permutation(POSES)[:sample_limit]
        schedule = schedule_crop_samples(cases, pose_order)
        eligible = sum(len(request_lists[pose]) for pose in pose_order)
        visible = missing_poses = 0
        local_loss = torch.zeros((), device=self.device)
        for host, crop_schedule in zip(cases, schedule, strict=True):
            if not crop_schedule:
                continue
            selector = PairSelection(host, self.device)
            visible_samples = []
            for pose, local in crop_schedule:
                labels = request_lists[pose]
                requests = [entry for entry in labels if selector.pair_indices(entry[0]) is not None]
                visible += len(requests)
                missing_poses += bool(labels) and not requests
                if requests:
                    visible_samples.append((local, requests))
            if not visible_samples:
                continue
            batch = to_device(host, self.device)
            for local, requests in visible_samples:
                pair_features = self.native(None, None, batch, batch["positions"][local:local+1])
                with torch.enable_grad():
                    pair_features.requires_grad_(True)
                    predictions = selector.score(pair_features, self.readout, requests)
                    expected = predictions.new_tensor([target for _, target, _ in requests])
                    loss = (predictions - expected).square().sum()
                    (loss / total).backward()
                self.native.backward(pair_features.grad)
                local_loss += loss.detach()
        counts = torch.tensor([visible, eligible, missing_poses], device=self.device, dtype=torch.float32)
        return torch.cat((local_loss.reshape(1), counts))

    def update(self, statistics, scheduled_poses, world):
        gradients = [self.gradient, *(param.grad if param.grad is not None else torch.zeros_like(param)
                                      for param in self.readout.parameters())]
        lengths = [grad.numel() for grad in gradients]
        buffer = torch.cat((statistics, *(grad.reshape(-1) for grad in gradients))).cpu()
        if world > 1:
            dist.all_reduce(buffer)
        loss, visible, eligible, missing = buffer[:4].tolist()
        if visible <= 0:
            raise ValueError("Optimizer update received zero visible DockQ targets")
        for parameter, grad, view in zip(self.parameters, gradients, buffer[4:].split(lengths), strict=True):
            grad.copy_(view.view_as(grad))
            grad.mul_(scheduled_poses / visible)
            parameter.grad = grad
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, GRAD_CLIP, error_if_nonfinite=True)
        warmup_scale = min(1.0, (self.step + 1) / WARMUP)
        for group in self.optimizer.param_groups:
            group["lr"] = group["peak_lr"] * warmup_scale
        self.optimizer.step()
        self.step += 1
        self.optimizer.zero_grad(set_to_none=True)
        self.gradient.zero_()
        self.weights.grad = self.gradient
        return [loss, visible, eligible, missing], float(norm)


def write_rows(path, arm, release, labels, roles, groups):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        for index, group in enumerate(groups, 1):
            cases = load_batch(release, labels, roles, group, 0, None)
            values = read_targets(group["input_id"])
            batch = to_device(cases[0], arm.device)
            selector = PairSelection(cases[0], arm.device)
            requests = defaultdict(list)
            for case in cases:
                for sample, entries in enumerate(requests_for_case(case, values)):
                    requests[sample].extend(entries)
            for sample, posed in sorted(requests.items()):
                if not posed:
                    continue
                by_pair = {entry[0]: entry for entry in posed}
                if any(selector.pair_indices(pair) is None for pair in by_pair):
                    raise ValueError(f"Uncropped evaluation lost an assigned pair: {group['input_id']}")
                output = arm.native(None, None, batch, batch["positions"][sample:sample+1])
                predictions = dict(zip(by_pair, selector.score(output, arm.readout,
                                                               list(by_pair.values())).cpu().tolist(), strict=True))
                for pair, target, row in posed:
                    writer.writerow({**{key: row[key] for key in COLUMNS[:-3]},
                                     "dockq_percentile": target, "shipped_iptm": row["iptm"],
                                     "predicted_percentile": predictions[pair]})
            if index % 100 == 0:
                print(f"{path.stem}: {index:,}/{len(groups):,} seed caches evaluated", flush=True)


def evaluation(path, arm, release, labels, roles, entries, plans, rank, world):
    if path.with_suffix(".json").is_file():
        return
    arm.native.set_evaluation(True)
    arm.readout.eval()
    directory = TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) if rank == 0 else nullcontext()
    start = monotonic()
    with directory as temp:
        shared = [temp]
        if world > 1:
            dist.broadcast_object_list(shared, src=0)
        shards = Path(shared[0])
        local = assign_ranks(entries, world, plans, lambda _: None)[rank]
        write_rows(shards / f"rank{rank}.csv", arm, release, labels, roles, local)
        if world > 1:
            dist.barrier()
        if rank == 0:
            with evaluation_output(path) as output:
                for index in range(world):
                    with (shards / f"rank{index}.csv").open(newline="") as source:
                        header = source.readline()
                        if index == 0:
                            output.write(header)
                        elif header != ",".join(COLUMNS) + "\n":
                            raise ValueError("Evaluation shard has a different header")
                        copyfileobj(source, output)
            inputs = {group["input_id"] for group in entries}
            expected = sum(len(read_targets(ident)) for ident in inputs) * len(SEEDS) * POSES
            counts = {"distinct_inputs": len(inputs), "scored_interface_poses": expected,
                      "references": len({ref for group in entries for ref in group["instances"]})}
            summarize(path, counts)
            print(f"Uncropped {path.stem} complete in {monotonic() - start:.0f}s: {path}", flush=True)
    if world > 1:
        dist.barrier()


def checkpoint(path, arm, identity, index, totals, seconds):
    temp = path.with_suffix(".part")
    torch.save({"identity": identity, "batch": index, "totals": totals, "seconds": seconds,
                "step": arm.step, "optimizer": arm.optimizer.state_dict(),
                "weights": [tensor.detach().cpu() for tensor in arm.parameters]}, temp)
    temp.replace(path)


def run(args, rank, world, device):
    manifest_bytes = MANIFEST.read_bytes()
    sha = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes)
    cohort = json.loads(COHORT.read_text())
    target_report = json.loads((TARGETS / "coverage.json").read_text())
    if not target_report["poses_per_interface"] == 150 or not (
        sha == cohort["source_manifest_sha256"] == target_report["manifest_sha256"]
    ):
        raise ValueError("Frozen Train and Val manifest does not match the targets and evaluation subset")
    release, labels = Path(manifest["release"]), Path(manifest["labels"])
    _, roles, plans = inventories(release)
    groups = [row for row in manifest["groups"] if row["split"] == "train"]
    validation = [row for row in manifest["groups"] if row["split"] == "val"]
    selected = set(cohort["input_ids"])
    train_eval = [row for row in groups if row["input_id"] in selected]
    if (len(groups) * POSES != 320250 or len(validation) != 364 * len(SEEDS) or len(selected) != 500
            or len(train_eval) != 500 * len(SEEDS)
            or {ref for row in train_eval for ref in row["instances"]} != set(cohort["instances"])
            or manifest["reference_sampling"] != "cycle_one_reference_per_seed"):
        raise ValueError("Train/Val cohorts or rotating reference schedule changed")

    arm = Arm(device)
    rotated = training_groups_for_epoch(groups, 0, True)

    def prepare(group):
        cases = load_batch(release, labels, roles, group, 0, CROP,
                           pose_mapped_crop=args.crop_mode == "pose-mapped")
        return cases, read_targets(group["input_id"])

    if args.smoke:
        group = min((group for group in rotated if plans[group["input_id"]]["tokens"] >= CROP),
                    key=lambda group: plans[group["input_id"]]["tokens"])
        cases, values = prepare(group)
        prior = [parameter.detach().clone() for parameter in arm.parameters]
        statistics = arm.batch_backward(cases, values, 2, sample_limit=2)
        norms = [float(arm.gradient.norm()), *(float(param.grad.norm()) for param in arm.readout.parameters())]
        if not all(np.isfinite(norm) and norm > 0 for norm in norms):
            raise ValueError(f"Native pair stack and attention readout must receive gradients: {norms}")
        arm.update(statistics, 2, world)
        first_rates = [group["lr"] for group in arm.optimizer.param_groups]
        if first_rates != [peak * (1 / WARMUP) for peak in (HEAD_LR, READOUT_LR)]:
            raise ValueError(f"Warmup did not apply both learning rates: {first_rates}")
        print(f"First-update learning rates (pretrained, readout): {first_rates}", flush=True)
        if not all(bool((parameter != old).any()) for parameter, old in zip(arm.parameters, prior, strict=True)):
            raise ValueError("The smoke update did not change the native and readout weights")
        print(f"768-token smoke passed: native and readout gradient norms {norms}, "
              f"memory peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
        if rank == 0:
            # Exercise the uncropped join, all five seeds, and multiple references together.
            fixture = min((entry for entry in validation if len(entry["instances"]) > 1),
                          key=lambda entry: plans[entry["input_id"]]["tokens"])
            same_input = [entry for entry in validation if entry["input_id"] == fixture["input_id"]]
            with TemporaryDirectory(prefix=".percentile-smoke-", dir=RUN) as directory:
                path = Path(directory) / f"smoke_{fixture['input_id']}.csv"
                arm.native.set_evaluation(True)
                arm.readout.eval()
                write_rows(path, arm, release, labels, roles, same_input)
                metrics = summarize(path, {"distinct_inputs": 1,
                                          "scored_interface_poses": len(read_targets(fixture["input_id"])) * 150,
                                          "references": len(fixture["instances"])})
                if not np.isfinite(metrics["uncropped_percentile_mse"]):
                    raise RuntimeError("Uncropped smoke produced nonfinite scores")
                print(f"Uncropped five-seed smoke passed with {metrics['scored_interface_poses']} "
                      f"interface-pose scores and {metrics['references']} references.", flush=True)
        if world > 1:
            dist.barrier()
        return

    output = RUN / "checkpoints"
    output.mkdir(exist_ok=True)
    identity = {"manifest": sha, "cohort": file_sha256(COHORT),
                "shipped": file_sha256(SHIPPED), "library": file_sha256(LIBRARY),
                "world": world, "head_lr": HEAD_LR, "readout_lr": READOUT_LR, "warmup_updates": WARMUP,
                "crop": CROP, "crop_mode": args.crop_mode, "native_layout": arm.layout}
    schedule = [(assign_ranks(batch, world, plans, lambda _: CROP)[rank], count)
                for batch, count in global_batches(rotated, 0)]
    milestones = (
        ((len(schedule) + 3) // 4, output / "epoch01-quarter.pt"),
        ((len(schedule) + 1) // 2, output / "epoch01-half.pt"),
        ((3 * len(schedule) + 3) // 4, output / "epoch01-three-quarter.pt"),
    )
    intermediate = dict(milestones)
    if len(intermediate) != 3 or milestones[-1][0] >= len(schedule):
        raise ValueError("The epoch schedule is too short for distinct quarter checkpoints")
    resume_points = (*milestones, (len(schedule), output / "epoch01.pt"))
    latest = next(((batch, path) for batch, path in reversed(resume_points) if path.is_file()), None)
    index, totals, elapsed = 0, np.zeros(4), 0.0
    if latest is not None:
        expected_batch, path = latest
        state = torch.load(path, weights_only=True, map_location="cpu")
        saved_identity = {"crop_mode": "reference", **state["identity"]}
        if saved_identity != identity:
            raise ValueError(f"Checkpoint was written with a different run setup "
                             f"(saved crop mode {saved_identity['crop_mode']}, requested {args.crop_mode})")
        for parameter, value in zip(arm.parameters, state["weights"], strict=True):
            parameter.copy_(value)
        arm.optimizer.load_state_dict(state["optimizer"])
        arm.step = state["step"]
        index, totals, elapsed = state["batch"], np.asarray(state["totals"]), state["seconds"]
        if index != expected_batch or arm.step != index:
            raise ValueError(f"Checkpoint position does not match {path.name}")
        print(f"Rank {rank} resumed from {path.name} at update {arm.step:,}", flush=True)

    scheduled = sum(total for _, total in schedule[:index])
    start = monotonic() - elapsed
    print(f"Rank {rank} ready: {len(rotated) * POSES:,} Train poses, {len(schedule):,} updates, "
          f"{CROP}-token cap ({args.crop_mode}), native pair stack, "
          f"AdamW at {HEAD_LR:g} pretrained and {READOUT_LR:g} readout "
          f"after {WARMUP} warmup updates.", flush=True)

    remaining = schedule[index:]
    reading = prefetch((group for local, _ in remaining for group in local), prepare)
    for step, (local, total) in enumerate(remaining, index + 1):
        statistics = torch.zeros(4, device=device)
        for _ in local:
            cases, values = next(reading)
            statistics += arm.batch_backward(cases, values, total)
        batch_stats, norm = arm.update(statistics, total, world)
        totals += batch_stats
        scheduled += total
        elapsed = monotonic() - start
        if rank == 0 and (step in (1, 5) or step % 25 == 0 or step == len(schedule)):
            estimate = elapsed * len(schedule) / step
            head_rate, readout_rate = [group["lr"] for group in arm.optimizer.param_groups]
            print(f"Epoch 1 step {step:,}/{len(schedule):,}; poses {scheduled:,}; MSE {totals[0]/totals[1]:.6f}; "
                  f"head LR {head_rate:.2g}, readout LR {readout_rate:.2g}; "
                  f"targets {int(totals[1]):,}/{int(totals[2]):,}; gradient norm {norm:.3f}; "
                  f"elapsed {elapsed:.0f}s, projected epoch {estimate:.0f}s", flush=True)
        if rank == 0 and step in intermediate:
            path = intermediate[step]
            checkpoint(path, arm, identity, step, totals.tolist(), elapsed)
            print(f"Saved {path.name} after update {step:,}/{len(schedule):,}", flush=True)
    reading.close()
    if scheduled != len(rotated) * POSES or totals[1] <= 0 or totals[1] > totals[2]:
        raise ValueError("Epoch did not meet its pose or visible target coverage checks")
    if rank == 0:
        if index < len(schedule):
            checkpoint(output / "epoch01.pt", arm, identity, len(schedule), totals.tolist(), elapsed)
        details = {"poses": scheduled, "steps": arm.step, "seconds": elapsed,
                   "cropped_training_mse": totals[0] / totals[1], "scored_targets": int(totals[1]),
                   "available_targets": int(totals[2]), "poses_without_visible_targets": int(totals[3]),
                   "head_lr": HEAD_LR, "readout_lr": READOUT_LR, "warmup_updates": WARMUP,
                   "crop_mode": args.crop_mode}
        (output / "training.json").write_text(json.dumps(details, indent=2) + "\n")
        print(f"Epoch 1 complete: {details}", flush=True)
    if world > 1:
        dist.barrier()
    evaluation(output / "val_epoch01.csv", arm, release, labels, roles, validation, plans, rank, world)
    evaluation(output / "train_random500_epoch01.csv", arm, release, labels, roles, train_eval, plans, rank, world)
    if rank == 0:
        write_summary(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--crop-mode", choices=("pose-mapped", "reference"), default="pose-mapped",
                        help="match each crop to its pose assignment, or replay the original reference crop")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_stream(torch.cuda.Stream(device=device))
    if world > 1:
        dist.init_process_group(backend="gloo", timeout=timedelta(hours=2))
    try:
        with torch.no_grad():
            run(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
