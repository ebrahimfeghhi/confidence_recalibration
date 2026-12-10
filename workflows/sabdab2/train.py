"""Fine-tune the shipped Protenix PAE head on the SAbDab2 fixed pose cache."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import csv
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
from shutil import copyfileobj
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace


BASE_CROP = 256
LARGE_CROP = 768


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("freeze", "smoke"):
        mode = modes.add_parser(name)
        mode.add_argument("--release", type=Path, required=True)
        mode.add_argument("--labels", type=Path, required=True)
        if name == "freeze":
            mode.add_argument("--val-pdbs", type=Path, required=True)
            mode.add_argument("--manifest", type=Path, required=True)
            mode.add_argument("--max-train-tokens", type=int, metavar="TOKENS",
                              help="optional uncropped input length limit for train")
            mode.add_argument("--native-contact-only", action="store_true",
                              help="keep training examples with at least one native antibody–antigen interface")
        else:
            mode.add_argument("--checkpoint", type=Path, required=True)
            mode.add_argument("--instance")
    train = modes.add_parser("train")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--checkpoint", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--resume", type=Path)
    train.add_argument("--epochs", type=int, default=20)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--large-crop-size", type=int, default=LARGE_CROP,
                       help="crop limit for one rotating seed per example and epoch")
    train.add_argument("--val-every", type=int, default=2,
                       help="run uncropped validation every N epochs (0 disables it)")
    evaluation = modes.add_parser("eval")
    evaluation.add_argument("--manifest", type=Path, required=True)
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--trained-head", type=Path)
    evaluation.add_argument("--output", type=Path, required=True)
    evaluation.add_argument("--split", choices=("train", "val"), default="val")
    return parser.parse_args()


ARGS = options() if __name__ == "__main__" else None
if ARGS and ARGS.mode in {"freeze", "smoke"}:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("LAYERNORM_TYPE", "openfold" if ARGS and ARGS.mode in {"train", "eval"} else "torch")
os.environ.setdefault("PROTENIX_ROOT_DIR", str(Path.home()))
sys.path.insert(0, str(Path(os.environ.get("PROTENIX_CHECKOUT", Path.home() / "Protenix")).expanduser()))

import numpy as np
import torch
import torch.distributed as dist
from protenix.model.loss import PAELoss
from protenix.model.modules.confidence import ConfidenceHead
from protenix.model.sample_confidence import calculate_iptm

from data import (POSES, SEEDS, dataset_paths, freeze_manifest, inventories, load_batch,
                  pair_count, published_coverage)
from dead_ops import SHIPPED_OPS, check_training, skip_verified, verified_modules
import lean_readouts


TRAINABLE = frozenset(("linear_no_bias_d.weight", "linear_no_bias_d_wo_onehot.weight",
                       "pae_ln.weight", "pae_ln.bias", "linear_no_bias_pae.weight"))
POSE_CHUNK = 10
BATCH_POSES = 300
GRAD_CLIP = 25.0
WARMUP = 20
ADAMW = {"betas": (0.9, 0.95), "weight_decay": 0.0}


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def evaluation_output(path):
    if path.exists():
        raise FileExistsError(path)
    with NamedTemporaryFile("w", newline="", dir=path.parent, prefix=f".{path.name}-", delete=False) as stream:
        partial = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            os.link(partial, path)
        finally:
            partial.unlink(missing_ok=True)


def confidence_config(device):
    from collections.abc import Mapping
    from copy import deepcopy
    from configs.configs_base import configs as base
    from configs.configs_data import data_configs
    from configs.configs_inference import inference_configs
    from configs.configs_model_type import model_configs
    from protenix.config import parse_configs

    def merge(a, b):
        for key, value in b.items():
            if isinstance(value, Mapping) and isinstance(a.get(key), Mapping):
                merge(a[key], value)
            else:
                a[key] = deepcopy(value)

    raw = deepcopy({**base, "data": data_configs, **inference_configs})
    merge(raw, model_configs["protenix-v2"])
    config = parse_configs(configs=raw, arg_str="", fill_required_with_null=True)
    if device.type == "cpu":
        config.triangle_attention = "torch"
        config.triangle_multiplicative = "torch"
    return config


def make_head(checkpoint, device):
    config = confidence_config(device)
    head = ConfidenceHead(**config.model.confidence_head)
    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        if "mmap" not in str(exc):
            raise
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("model", saved)
    names = {key.removeprefix("module."): value for key, value in state.items()}
    head.load_state_dict({key.removeprefix("confidence_head."): value for key, value in names.items()
                         if key.startswith("confidence_head.")}, strict=True)
    del saved, state, names
    head.to(device).train()
    for name, parameter in head.named_parameters():
        parameter.requires_grad_(name in TRAINABLE)
    parameters = dict(head.named_parameters())
    if {name for name, value in parameters.items() if value.requires_grad} != TRAINABLE:
        raise ValueError("The checkpoint does not have the expected five trainable PAE tensors")
    wrapper = SimpleNamespace(confidence_head=head)
    lean_readouts.install(wrapper, pae_only=True)
    lean_readouts.drop_single_pathway(wrapper)
    head.pairformer_stack.blocks_per_ckpt = 1 if device.type == "cuda" else None
    frozen = verified_modules(head, config.triangle_multiplicative, config.triangle_attention,
                              required=SHIPPED_OPS)
    calls = skip_verified(frozen)
    return head, config, PAELoss(**config.loss.pae), frozen, calls


def to_device(batch, device):
    tensors = ("s_inputs", "single", "pair", "positions", "frames",
               "pae_rep", "true_coordinate", "coordinate_mask")
    return {**batch, **{name: batch[name].to(device) for name in tensors},
            "features": {name: tensor.to(device) for name, tensor in batch["features"].items()}}


def logits_and_losses(head, config, objective, batch, start, stop):
    pose = batch["positions"][start:stop]
    device = pose.device
    mixed = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()
    with mixed:
        logits = head(
            input_feature_dict=batch["features"], s_inputs=batch["s_inputs"], s_trunk=batch["single"],
            z_trunk=batch["pair"], pair_mask=None, x_pred_coords=pose,
            triangle_multiplicative=config.triangle_multiplicative,
            triangle_attention=config.triangle_attention, inplace_safe=False,
            chunk_size=128 if len(batch["features"]["asym_id"]) > 768 and not torch.is_grad_enabled() else None,
        )[1]
    losses = torch.stack([pose_loss(objective, logits[i:i+1], pose[i:i+1], batch, j)
                          for i, j in enumerate(range(start, stop))])
    return logits, losses


def pose_loss(objective, logits, pose, batch, index):
    coords = batch["true_coordinate"][index]
    mask = batch["coordinate_mask"][index]
    frames = batch["frames"]
    has_frame = batch["features"]["has_frame"].bool()
    rep_atom = batch["pae_rep"]
    args = dict(logits=logits.float(), pred_coordinate=pose, true_coordinate=coords,
                coordinate_mask=mask, frame_atom_index=frames, rep_atom_mask=rep_atom)
    if len(has_frame) <= 768:
        return objective(**args, has_frame=has_frame)
    valid_rows = has_frame & mask[frames].all(dim=-1)
    targets = mask[rep_atom].sum()
    numerator = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, len(valid_rows), 128):
        rows = torch.zeros_like(valid_rows)
        rows[start:start+128] = valid_rows[start:start+128]
        weight = rows.sum() * targets
        if weight.item():
            numerator += objective(**args, has_frame=rows) * (weight + objective.eps)
    return numerator / (valid_rows.sum() * targets + objective.eps)


def evaluate_rows(logits, loss, batch, objective, sample):
    probability = logits.float().softmax(dim=-1)
    values = {}
    asym = batch["features"]["asym_id"]
    for row in batch["scores"]:
        if int(row["sample_id"]) != sample:
            continue
        original = row["iptm"]
        iptm = ""
        if row["status"] == "scored":
            chains = tuple(sorted((row["model_chain1"], row["model_chain2"])))
            if chains not in values:
                a, b = (batch["chain_axes"][name] for name in chains)
                tokens = (asym == a) | (asym == b)
                values[chains] = float(calculate_iptm(
                    probability, batch["features"]["has_frame"], asym,
                    objective.min_bin, objective.max_bin, objective.no_bins, token_mask=tokens,
                ).squeeze())
            iptm = values[chains]
        yield {**row, "iptm": iptm, "cached_shipped_iptm": original, "pose_pae_loss": float(loss)}


def smoke(args):
    records, roles, plans = inventories(args.release)
    _, generation = dataset_paths(args.release)
    coverage = published_coverage(generation)
    for (instance, seed), rows in sorted(
        coverage.items(), key=lambda item: (plans[records[item[0][0]]["input_id"]]["tokens"] < BASE_CROP,
                                            plans[records[item[0][0]]["input_id"]]["tokens"]),
    ):
        if args.instance and instance != args.instance:
            continue
        ident = records[instance]["input_id"]
        if (rows == POSES * pair_count(roles[instance])
                and (args.labels / "references" / f"{instance}.npz").is_file()):
            path = generation / "cache" / f"{ident}-s{seed}" / "interface_scores.csv"
            group = {"input_id": ident, "seed": seed, "instances": [instance],
                     "score_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            break
    else:
        raise ValueError("No completed scored seed yet has a prepared reference label")
    device = torch.device("cpu")
    head, config, objective, modules, calls = make_head(args.checkpoint, device)
    batch, = load_batch(args.release, args.labels, roles, group, 0, BASE_CROP)
    for name in ("positions", "true_coordinate", "coordinate_mask"):
        if batch[name].shape[0] != POSES:
            raise ValueError(f"Expected 30 pose-aligned entries in {name}")
    _, loss = logits_and_losses(head, config, objective, batch, 0, 1)
    loss.mean().backward()
    observed = {name for name, param in head.named_parameters() if param.grad is not None}
    if observed != TRAINABLE or not torch.isfinite(loss).all() or not all(
        param.grad.isfinite().all().item() for param in head.parameters() if param.grad is not None
    ):
        raise RuntimeError(f"Wrong or nonfinite CPU gradients: {sorted(observed)}")
    check_training(modules, calls)
    parameters = [p for p in head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=0.001, **ADAMW)
    optimizer.step()
    expected = {name: p.detach().clone() for name, p in head.named_parameters() if p.requires_grad}
    with TemporaryDirectory(prefix="checkpoint-smoke-", dir=args.labels.parent) as directory:
        destination = Path(directory)
        save_checkpoint(destination, 1, 1, head, optimizer, "cpu-smoke", "cpu-base")
        state = torch.load(destination / "epoch01.pt", weights_only=True, map_location="cpu")
        with torch.no_grad():
            for param in parameters:
                param.zero_()
        load_trained_weights(head, state)
        restored = torch.optim.AdamW(parameters, lr=0.001, **ADAMW)
        restored.load_state_dict(state["optimizer"])
        assert all(torch.equal(p, expected[name]) for name, p in head.named_parameters() if p.requires_grad)
        assert state["epoch"] == state["step"] == 1 and state["manifest_sha256"] == "cpu-smoke"
        assert state["base_checkpoint_sha256"] == "cpu-base"
        assert all(torch.equal(restored.state[p]["exp_avg"], optimizer.state[p]["exp_avg"])
                   for p in parameters)
    with torch.no_grad():
        full, = load_batch(args.release, args.labels, roles, group, 0, None)
        logits, objective_values = logits_and_losses(head, config, objective, full, 0, 1)
        evaluated = list(evaluate_rows(logits, objective_values[0], full, objective, 0))
        if not evaluated or any(not np.isfinite(row["iptm"]) for row in evaluated if row["iptm"] != ""):
            raise ValueError("Uncropped scoring did not produce valid mapped iPTM")
    print(f"CPU smoke passed for {instance}/{seed}, {len(batch['features']['asym_id'])} tokens, "
          f"30 aligned poses, PAE {loss.item():.6f}, five gradient tensors and ten skipped dead ops; "
          f"checkpoint round trip and uncropped scoring on {len(full['features']['asym_id'])} tokens passed")


def global_batches(groups, epoch):
    shuffled = list(groups)
    random.Random(20261209 + epoch).shuffle(shuffled)
    batch = []
    poses = 0
    for group in shuffled:
        count = len(group["instances"]) * POSES
        if batch and poses + count > BATCH_POSES:
            yield batch, poses
            batch, poses = [], 0
        batch.append(group)
        poses += count
    if batch:
        yield batch, poses


def training_crop_limit(group, epoch, large_crop_size):
    # Stagger the rotation across model inputs so large crops are spread across updates.
    input_hash = hashlib.sha256(group["input_id"].encode()).digest()
    phase = int.from_bytes(input_hash[:8], "little") % len(SEEDS)
    large_seed = SEEDS[(phase + epoch) % len(SEEDS)]
    return large_crop_size if group["seed"] == large_seed else BASE_CROP


def assign_ranks(batch, world, plans, crop_limit):
    assignments = [[] for _ in range(world)]
    costs = [0] * world
    weighted = []
    for i, group in enumerate(batch):
        tokens = plans[group["input_id"]]["tokens"]
        limit = crop_limit(group)
        cropped = tokens if limit is None else min(tokens, limit)
        cost = tokens ** 2 + len(group["instances"]) * cropped ** 2 * 6
        weighted.append((cost, i, group))
    for cost, _, group in sorted(weighted, reverse=True):
        index = costs.index(min(costs))
        assignments[index].append(group)
        costs[index] += cost
    return assignments


def prefetch(work, prepare):
    items = iter(work)
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = deque(worker.submit(prepare, group) for _, group in zip(range(2), items))
        while pending:
            future = pending.popleft()
            next_job = next(items, None)
            if next_job is not None:
                pending.append(worker.submit(prepare, next_job))
            yield future.result()


def sum_gradients(parameters, world):
    if world == 1:
        return
    for value in parameters:
        if value.grad is None:
            value.grad = torch.zeros_like(value)
        dist.all_reduce(value.grad)


def save_checkpoint(output, epoch, step, head, optimizer, plan_hash, base_hash, large_crop_size=BASE_CROP):
    state = dict(head.named_parameters())
    payload = {"epoch": epoch, "step": step, "manifest_sha256": plan_hash, "base_checkpoint_sha256": base_hash,
               "large_crop_size": large_crop_size,
               "head": {f"confidence_head.{k}": state[k].detach().cpu() for k in sorted(TRAINABLE)},
               "optimizer": optimizer.state_dict()}
    tmp = output / f".epoch{epoch:02d}.pt.tmp"
    try:
        with tmp.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(output / f"epoch{epoch:02d}.pt")
    finally:
        tmp.unlink(missing_ok=True)


def train(args):
    content = args.manifest.read_bytes()
    plan_hash = hashlib.sha256(content).hexdigest()
    manifest = json.loads(content)
    release, labels = Path(manifest["release"]), Path(manifest["labels"])
    records, roles, plans = inventories(release)
    groups = [group for group in manifest["groups"] if group["split"] == "train"]
    validation = [group for group in manifest["groups"] if group["split"] == "val"]
    if not groups or not manifest["val_pdbs"] or args.epochs < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Expected a frozen train/validation manifest, positive epoch count and learning rate")
    if args.large_crop_size < BASE_CROP or args.val_every < 0 or (args.val_every and not validation):
        raise ValueError(f"Expected a large crop of at least {BASE_CROP} and a valid validation schedule")
    if {group["input_id"] for group in groups} & {group["input_id"] for group in validation}:
        raise ValueError("A cached input appears on both sides of the frozen split")
    if any(records[name]["pdb_id"] in set(manifest["val_pdbs"])
           for group in groups for name in group["instances"]):
        raise ValueError("A held-out PDB appears in training")
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    index = int(os.environ.get("LOCAL_RANK", "0"))
    if not 1 <= world <= 4 or not torch.cuda.is_available():
        raise RuntimeError("Launch training with one to four explicitly allocated CUDA GPUs")
    torch.cuda.set_device(index)
    device = torch.device("cuda", index)
    torch.backends.cuda.matmul.allow_tf32 = True
    if world > 1:
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=2))
    head, config, objective, modules, calls = make_head(args.checkpoint, device)
    base_hash = file_sha256(args.checkpoint)
    parameters = [value for value in head.parameters() if value.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, **ADAMW)
    first = step = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != plan_hash:
            raise ValueError("Cannot resume against a different training/validation manifest")
        if state.get("base_checkpoint_sha256") != base_hash:
            raise ValueError("Cannot resume against a different shipped checkpoint")
        if state.get("large_crop_size", BASE_CROP) != args.large_crop_size:
            raise ValueError("Use the checkpoint's large-crop limit when resuming")
        load_trained_weights(head, state)
        optimizer.load_state_dict(state["optimizer"])
        first, step = state["epoch"], state["step"]
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
        print(f"Training on {sum(len(g['instances']) * POSES for g in groups):,} pose visits per epoch",
              flush=True)
        print(f"Crops: {BASE_CROP} tokens on four seeds, up to {args.large_crop_size} on one rotating seed. "
              f"Uncropped validation interval: {args.val_every} (0 disables it).", flush=True)
    if world > 1:
        dist.barrier()

    def validate(epoch):
        if epoch > 0 and args.val_every and epoch % args.val_every == 0:
            path = args.output / f"val_epoch{epoch:02d}.csv"
            if not path.exists():
                validate_checkpoint(path, head, config, objective, release, labels, roles, validation, plans,
                                    device, world, rank)

    validate(first)
    for epoch in range(first, args.epochs):
        crop_limit = lambda group: training_crop_limit(group, epoch, args.large_crop_size)
        schedule = [(assign_ranks(batch, world, plans, crop_limit)[rank], count)
                    for batch, count in global_batches(groups, epoch)]
        prepare = lambda group: load_batch(release, labels, roles, group, epoch, crop_limit(group))
        reading = prefetch((group for batch, _ in schedule for group in batch), prepare)
        loss_total = 0.0
        n_poses = 0
        for local, total in schedule:
            optimizer.zero_grad(set_to_none=True)
            local_sum = torch.zeros((), device=device)
            for _ in local:
                for case in next(reading):
                    batch = to_device(case, device)
                    order = np.random.default_rng(int.from_bytes(hashlib.sha256(
                        f"{batch['instance']}/{batch['seed']}/{epoch}".encode()).digest()[:8], "little"))
                    # The pose list is fully covered, with a fresh order each epoch.
                    slots = torch.as_tensor(order.permutation(POSES), device=device)
                    for name in ("positions", "true_coordinate", "coordinate_mask"):
                        batch[name] = batch[name][slots]
                    tokens = len(batch["features"]["asym_id"])
                    # Keep the total pair activations per forward near the 256-token budget.
                    chunk = max(1, min(POSE_CHUNK, POSE_CHUNK * BASE_CROP ** 2 // tokens ** 2))
                    for offset in range(0, POSES, chunk):
                        _, loss = logits_and_losses(head, config, objective, batch, offset, offset + chunk)
                        (loss.sum() / total).backward()
                        local_sum += loss.detach().sum()
            sum_gradients(parameters, world)
            torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP, error_if_nonfinite=True)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * min(1.0, (step + 1) / WARMUP)
            optimizer.step()
            step += 1
            if world > 1:
                dist.all_reduce(local_sum)
            loss_total += float(local_sum)
            n_poses += total
            if rank == 0 and step % 25 == 0:
                print(f"epoch {epoch + 1} step {step} poses {n_poses} PAE {loss_total / n_poses:.6f}", flush=True)
        reading.close()
        if calls and any(calls.values()):
            check_training(modules, calls)
        if rank == 0:
            save_checkpoint(args.output, epoch + 1, step, head, optimizer, plan_hash, base_hash, args.large_crop_size)
            print(f"epoch {epoch + 1} complete, {n_poses} poses, mean PAE {loss_total / n_poses:.6f}", flush=True)
        if world > 1:
            dist.barrier()
        validate(epoch + 1)
    if world > 1:
        dist.destroy_process_group()


def load_trained_weights(head, state):
    tensors = {key.removeprefix("confidence_head."): value for key, value in state["head"].items()}
    if tensors.keys() != TRAINABLE:
        raise ValueError("Checkpoint does not carry exactly the five PAE readout tensors")
    head.load_state_dict(tensors, strict=False)


def write_evaluation_rows(stream, head, config, objective, release, labels, roles, groups, device):
    writer = None
    was_training = head.training
    head.eval()
    try:
        with torch.no_grad():
            for group in groups:
                for case in load_batch(release, labels, roles, group, 0, None):
                    batch = to_device(case, device)
                    for sample in range(POSES):
                        logits, values = logits_and_losses(head, config, objective, batch, sample, sample + 1)
                        for row in evaluate_rows(logits, values[0], batch, objective, sample):
                            if writer is None:
                                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                                writer.writeheader()
                            writer.writerow(row)
    finally:
        head.train(was_training)
    if groups and writer is None:
        raise ValueError("Evaluation produced no score rows")


def validate_checkpoint(path, head, config, objective, release, labels, roles, groups, plans, device, world, rank):
    local = assign_ranks(groups, world, plans, lambda _: None)[rank]
    temp = TemporaryDirectory(prefix=f".{path.stem}-", dir=path.parent) if rank == 0 else nullcontext()
    with temp as directory:
        shared = [directory]
        if world > 1:
            dist.broadcast_object_list(shared, src=0)
        shards = Path(shared[0])
        with (shards / f"rank{rank}.csv").open("w", newline="") as stream:
            write_evaluation_rows(stream, head, config, objective, release, labels, roles, local, device)
        if world > 1:
            dist.barrier()
        if rank == 0:
            with evaluation_output(path) as combined:
                header = ""
                for index in range(world):
                    with (shards / f"rank{index}.csv").open(newline="") as stream:
                        first = stream.readline()
                        if not first:
                            continue
                        if not header:
                            header = first
                            combined.write(header)
                        if first != header:
                            raise ValueError("Validation ranks produced different CSV columns")
                        copyfileobj(stream, combined)
                if not header:
                    raise ValueError("Validation produced no score rows")
            print(f"Uncropped validation complete: {path}", flush=True)
    if world > 1:
        dist.barrier()


def evaluate(args):
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Run one evaluation worker per explicitly assigned CUDA device")
    device = torch.device("cuda", 0)
    manifest = json.loads(args.manifest.read_text())
    release, labels = Path(manifest["release"]), Path(manifest["labels"])
    _, roles, _ = inventories(release)
    groups = [row for row in manifest["groups"] if row["split"] == args.split]
    if not groups:
        raise ValueError(f"The frozen manifest has no {args.split} groups")
    head, config, objective, _, _ = make_head(args.checkpoint, device)
    if args.trained_head:
        state = torch.load(args.trained_head, map_location="cpu", weights_only=True)
        if state["manifest_sha256"] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
            raise ValueError("Evaluation manifest differs from the checkpoint history")
        if state.get("base_checkpoint_sha256") != file_sha256(args.checkpoint):
            raise ValueError("The trained weights require a different shipped checkpoint")
        load_trained_weights(head, state)
    with evaluation_output(args.output) as stream:
        write_evaluation_rows(stream, head, config, objective, release, labels, roles, groups, device)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if ARGS.mode == "freeze":
        selected = [line.strip().lower() for line in ARGS.val_pdbs.read_text().splitlines() if line.strip()]
        frozen = freeze_manifest(ARGS.release.resolve(), ARGS.labels.resolve(), selected, ARGS.manifest,
                                 ARGS.max_train_tokens, ARGS.native_contact_only)
        print(f"Froze {len(frozen['groups'])} groups; excluded {len(frozen['train_aliases_excluded'])} train aliases")
    elif ARGS.mode == "smoke":
        smoke(ARGS)
    elif ARGS.mode == "eval":
        evaluate(ARGS)
    else:
        train(ARGS)
