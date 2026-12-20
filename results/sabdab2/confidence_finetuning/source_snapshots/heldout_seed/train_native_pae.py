"""Train the Protenix PAE confidence path on cached SAbDab2 poses."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
import sys
from tempfile import NamedTemporaryFile
from time import monotonic


def save_atomic(path, write):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workflow", "manifest", "shipped", "native-bundle", "library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--previous-library", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--crop-size", type=int, help="maximum number of tokens in each training crop")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--backend", choices=("native", "pytorch"), default="native")
    parser.add_argument("--train-scope", choices=("full", "pose-readout"), default="full")
    args = parser.parse_args()
    if args.crop_size is not None and args.crop_size < 1:
        parser.error("Training crop size must be positive")
    if args.epochs != 1 or args.backend != "native" or args.train_scope != "full":
        parser.error("This held-out seed experiment runs one epoch of full-head native training")
    sys.path.insert(0, str(args.workflow))

    import numpy as np
    import torch
    import torch.distributed as dist
    import train as shared_train
    from native_cached_pae import NativeCachedPAE
    from dead_ops import CANDIDATES, SHIPPED_OPS
    from eval_metrics import summarize
    from train import (ADAMW, BASE_CROP, GRAD_CLIP, LONG_EPOCH_SECONDS, PAELoss, POSES, POSE_CHUNK,
                       WARMUP, assign_ranks, confidence_config, file_sha256,
                       global_batches, inventories, load_batch, logits_and_losses, make_head,
                       pose_loss, prefetch, to_device, training_groups_for_epoch, validate_checkpoint)

    crop_size = BASE_CROP if args.crop_size is None else args.crop_size
    torch.set_num_threads(1)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if world > 1:
        dist.init_process_group(backend="gloo", timeout=timedelta(hours=2))
    torch.cuda.set_stream(torch.cuda.Stream(device=device))
    stream = torch.cuda.current_stream()

    def barrier():
        if world > 1:
            dist.barrier()

    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    release, labels = Path(manifest["release"]), Path(manifest["labels"])
    _, roles, plans = inventories(release)
    groups = [row for row in manifest["groups"] if row["split"] == "train"]
    from collections import Counter

    heldout = [row for row in manifest["groups"] if row["split"] == "heldout_seed"]
    train_keys = {(row["input_id"], row["seed"]) for row in groups}
    heldout_keys = {(row["input_id"], row["seed"]) for row in heldout}
    train_counts = Counter(key[0] for key in train_keys)
    heldout_counts = Counter(key[0] for key in heldout_keys)
    if (train_keys & heldout_keys or len(train_keys) != len(groups)
            or len(heldout_keys) != len(heldout) or len(train_counts) != 2135
            or heldout_counts != dict.fromkeys(train_counts, 1)
            or train_counts != dict.fromkeys(heldout_counts, 4)
            or manifest.get("reference_sampling") != "cycle_one_reference_per_seed"):
        raise ValueError("Expected four training seeds and one disjoint held-out seed per input")
    heldout_coverage = (len(heldout), len({name for row in heldout for name in row["instances"]}),
                        sum(len(row["instances"]) * POSES for row in heldout))

    use_native = args.backend == "native"
    with torch.no_grad():
        if use_native:
            source = torch.load(args.shipped, weights_only=True, map_location="cpu", mmap=True)
            source = source.get("model", source)
            readouts = {key.removeprefix("module.").removeprefix("confidence_head."): value.float()
                        for key, value in source.items()
                        if key.removeprefix("module.").startswith("confidence_head.")
                        and key.rsplit(".", 2)[-2] in {"linear_no_bias_d", "linear_no_bias_d_wo_onehot",
                                                       "pae_ln", "linear_no_bias_pae"}}
            del source
            native = NativeCachedPAE(args.library, args.native_bundle, readouts, stream, train_full=True,
                                     pose_readout_only=args.train_scope == "pose-readout")
            weights, gradient, layout = native.bind_training(device)
            parameters = (weights,)
            config = confidence_config(device)
            objective = PAELoss(**config.loss.pae)
        else:
            head, config, objective, _, _ = make_head(args.shipped, device)
            head.pairformer_stack.blocks_per_ckpt = None
            input_modules = {"linear_no_bias_s1", "linear_no_bias_s2", "linear_no_bias_d",
                             "linear_no_bias_d_wo_onehot", "pae_ln", "linear_no_bias_pae"}
            selected = []
            for name, parameter in head.named_parameters():
                parts = name.split(".")
                module = ".".join(parts[:4])
                active = (parts[0] in input_modules or (parts[0] == "pairformer_stack" and len(parts) > 4
                          and parts[3] in CANDIDATES and module not in SHIPPED_OPS))
                parameter.requires_grad_(active)
                if active:
                    selected.append((name, parameter))
            layout = [(name, parameter.numel()) for name, parameter in selected]
            parameters = tuple(parameter for _, parameter in selected)
            if len(parameters) <= 5:
                raise ValueError("PyTorch training did not find the full PAE parameter set")
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, fused=True, **ADAMW)

    identity = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume or args.smoke_only))
        identity = {"manifest": hashlib.sha256(manifest_bytes).hexdigest(), "backend": args.backend,
                    "library": file_sha256(args.library) if use_native else None, "shipped": file_sha256(args.shipped),
                    "native_bundle": file_sha256(next(args.native_bundle.glob("*.bin.zst"))) if use_native else None,
                    "parameter_layout": layout, "crop": crop_size, "lr": args.lr, "reduction": "cpu_gloo"}
        print(f"{args.backend} PAE trainable tensors: {len(layout)} ({sum(size for _, size in layout):,} elements), "
              f"{args.train_scope} scope. Train {len(groups) * POSES:,} poses in one epoch, "
              f"max crop {crop_size}, {world} GPUs. "
              f"Uncropped held-out seed evaluation on {len(heldout) * POSES:,} poses and "
              f"{heldout_coverage[2]:,} pose/reference rows.", flush=True)

    class NativeEvaluationHead:
        training = True

        def train(self, mode=True):
            self.training = mode
            native.set_evaluation(not mode)

        def eval(self):
            self.train(False)

    if use_native:
        shared_train.forward_pae = native
        evaluation_head = NativeEvaluationHead()
    else:
        evaluation_head = head

    def native_backward(batch, pose_index, scale, timings=None):
        pose = batch["positions"][pose_index:pose_index + 1]
        if timings is not None:
            events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
        logits = native(None, None, batch, pose)
        if timings is not None:
            events[1].record()
        with torch.enable_grad():
            logits.requires_grad_(True)
            loss = pose_loss(objective, logits, pose, batch, pose_index)
            (cotangent,) = torch.autograd.grad(loss * scale, logits)
        if timings is not None:
            events[2].record()
        native.backward(cotangent.detach())
        if timings is not None:
            events[3].record()
            timings.append(events)
        return loss.detach()

    def smoke():
        eligible = [row for row in groups if plans[row["input_id"]]["tokens"] >= crop_size]
        group = min(eligible or groups, key=lambda row: abs(plans[row["input_id"]]["tokens"] - crop_size))
        selected = {**group, "instances": group["instances"][:1]}
        (host,) = load_batch(release, labels, roles, selected, 0, crop_size)
        batch = to_device(host, device)
        original = weights.detach().clone()
        gradient.zero_()
        previous = torch.stack([native_backward(batch, index, 0.5) for index in (0, 1)]).mean()
        norms = torch.stack([chunk.norm() for chunk in gradient.split([count for _, count in layout])]).cpu()
        if not torch.isfinite(norms).all() or bool((norms == 0).any()):
            missing = [name for (name, _), norm in zip(layout, norms) if not torch.isfinite(norm) or norm == 0]
            raise RuntimeError(f"Native full-head smoke has invalid gradients: {missing}")
        probe = torch.optim.AdamW((weights,), lr=args.lr, fused=True, **ADAMW)
        weights.grad = gradient
        torch.nn.utils.clip_grad_norm_((weights,), GRAD_CLIP, error_if_nonfinite=True)
        probe.step()
        updated = (weights - original).abs().max()
        final = []
        for index in (0, 1):
            pose = batch["positions"][index:index + 1]
            final.append(pose_loss(objective, native(None, None, batch, pose), pose, batch, index))
        current = torch.stack(final).mean()
        if not torch.isfinite(current) or not float(updated):
            raise RuntimeError("Native full-head smoke did not produce a finite optimizer update")
        print(f"Native {args.train_scope} smoke: {len(batch['features']['asym_id'])} tokens, "
              f"{len(layout)} nonzero gradients, two-pose PAE "
              f"{float(previous):.6f} to {float(current):.6f}, max update {float(updated):.6g}", flush=True)
        weights.copy_(original)
        gradient.zero_()
        weights.grad = None

    first_epoch = step = 0
    cursor = None
    previous_seconds = 0.0
    with torch.no_grad():
        if args.resume:
            state = torch.load(args.resume, weights_only=True, map_location="cpu")
            if rank == 0 and state["identity"] != identity:
                prior = {**identity, "library": file_sha256(args.previous_library)} if args.previous_library else None
                if not use_native or state["identity"] != prior:
                    raise ValueError("Native checkpoint and run configuration differ")
                print("Resuming exact optimizer state with the updated native evaluation workspace.", flush=True)
            for parameter, value in zip(parameters, state["weights"], strict=True):
                parameter.copy_(value)
            optimizer.load_state_dict(state["optimizer"])
            first_epoch, step = state["epoch"], state["step"]
            cursor = state["cursor"]
            previous_seconds = state["epoch_seconds"]
            if rank == 0:
                print(f"Resumed {args.backend} checkpoint at epoch {first_epoch}, optimizer step {step}", flush=True)
        elif rank == 0 and use_native:
            smoke()
        barrier()
        if world > 1:
            for parameter in parameters:
                host_weights = parameter.detach().cpu()
                dist.broadcast(host_weights, src=0)
                parameter.copy_(host_weights)
        if rank == 0:
            print("GPU workers synchronized. Forward and backward stay on GPU; gradient sums use CPU Gloo.",
                  flush=True)
        if args.smoke_only:
            if world > 1:
                dist.destroy_process_group()
            return
        if use_native:
            weights.grad = gradient
        packed = None if use_native or world == 1 else torch.empty(sum(size for _, size in layout), device=device)
        packed_views = () if packed is None else packed.split([size for _, size in layout])

        def checkpoint(epoch, *, progress=None):
            label = f"epoch{epoch + 1:02d}-half.pt" if progress else f"epoch{epoch:02d}.pt"
            state = {"epoch": epoch, "step": step, "cursor": progress, "identity": identity,
                     "epoch_seconds": previous_seconds, "weights": [value.detach().cpu() for value in parameters],
                     "optimizer": optimizer.state_dict()}
            save_atomic(args.output / label, lambda stream: torch.save(state, stream))

        def evaluate(epoch):
            if epoch != 1:
                return
            path = args.output / "heldout_seed_epoch01.csv"
            if not path.exists():
                validate_checkpoint(path, evaluation_head, config, objective, release, labels, roles,
                                    heldout, plans, device, world, rank)
            if rank == 0:
                from eval_metrics import read_scores

                keys = ["input_id", "instance", "seed", "sample_id"]
                poses = read_scores(path, keys).drop_duplicates()
                counts = poses.groupby(keys[:-1], sort=False).size()
                expected = {(row["input_id"], reference, row["seed"])
                            for row in heldout for reference in row["instances"]}
                if (set(counts.index) != expected or not counts.eq(POSES).all()
                        or not poses["sample_id"].isin(range(POSES)).all()):
                    raise ValueError("Held-out evaluation did not cover the exact seed and pose keys")
                summarize(path, refresh=True)
                report = path.with_suffix(".json")
                result = json.loads(report.read_text())
                actual = tuple(result[field] for field in ("distinct_inputs", "examples", "pose_rows"))
                if actual != heldout_coverage or not np.isfinite(result["mean_pae_loss"]):
                    raise ValueError(f"Incomplete held-out seed evaluation: {actual}")
                for section in (result, result.get("multiple_references", {})):
                    for model in ("fine_tuned", "shipped"):
                        if model in section:
                            metrics = section[model]
                            metrics["spearman_within_heldout_seed"] = metrics.pop("spearman_across_seeds")
                save_atomic(report, lambda out: out.write(json.dumps(result, indent=2).encode() + b"\n"))
                print(f"Uncropped held-out seed PAE {result['mean_pae_loss']:.6f}. "
                      f"Verified {len(poses):,} pose/reference keys.", flush=True)
            barrier()

        if first_epoch == 1 and cursor is None:
            evaluate(first_epoch)
        for epoch in range(first_epoch, args.epochs):
            rotated = training_groups_for_epoch(groups, epoch, True)
            schedule = [(assign_ranks(batch, world, plans, lambda _: crop_size)[rank], count)
                        for batch, count in global_batches(rotated, epoch)]
            first_batch = cursor["batches"] if cursor else 0
            loss_total = cursor["loss"] if cursor else 0.0
            pose_count = cursor["poses"] if cursor else 0
            elapsed = cursor["seconds"] if cursor else 0.0
            if pose_count != sum(count for _, count in schedule[:first_batch]):
                raise ValueError("Native checkpoint position disagrees with the batch schedule")
            saved_half = cursor is not None
            cursor = None
            started = monotonic() - elapsed
            remaining = schedule[first_batch:]
            reading = prefetch((group for local, _ in remaining for group in local),
                               lambda group: load_batch(release, labels, roles, group, epoch, crop_size))
            for index, (local, total) in enumerate(remaining, first_batch + 1):
                if use_native:
                    gradient.zero_()
                else:
                    optimizer.zero_grad(set_to_none=True)
                local_loss = torch.zeros((), device=device)
                timings = [] if use_native and rank == 0 and step == 24 else None
                host_wait = 0.0
                for _ in local:
                    wait_start = monotonic()
                    (case,) = next(reading)
                    host_wait += monotonic() - wait_start
                    batch = to_device(case, device)
                    seed = f"{batch['instance']}/{batch['seed']}/{epoch}".encode()
                    order = np.random.default_rng(int.from_bytes(hashlib.sha256(seed).digest()[:8], "little"))
                    slots = order.permutation(POSES)
                    if use_native:
                        for pose_index in slots:
                            local_loss += native_backward(batch, int(pose_index), 1 / total, timings)
                    else:
                        slots = torch.as_tensor(slots, device=device)
                        for name in ("positions", "true_coordinate", "coordinate_mask"):
                            batch[name] = batch[name][slots]
                        chunk = min(POSE_CHUNK, max(1, POSE_CHUNK * BASE_CROP ** 2 // len(batch["features"]["asym_id"]) ** 2))
                        for offset in range(0, POSES, chunk):
                            with torch.enable_grad():
                                _, values = logits_and_losses(head, config, objective, batch, offset,
                                                               min(offset + chunk, POSES))
                                (values.sum() / total).backward()
                            local_loss += values.detach().sum()
                if world > 1:
                    if use_native:
                        host_gradient = gradient.cpu()
                        dist.all_reduce(host_gradient)
                        gradient.copy_(host_gradient)
                    else:
                        for param, view in zip(parameters, packed_views):
                            if param.grad is None:
                                view.zero_()
                            else:
                                view.copy_(param.grad.reshape(-1))
                        host_gradient = packed.cpu()
                        dist.all_reduce(host_gradient)
                        packed.copy_(host_gradient)
                        for param, view in zip(parameters, packed_views):
                            param.grad = view.view_as(param)
                    local_loss = local_loss.cpu()
                    dist.all_reduce(local_loss)
                torch.nn.utils.clip_grad_norm_(parameters, GRAD_CLIP, error_if_nonfinite=True)
                optimizer.param_groups[0]["lr"] = args.lr * min(1.0, (step + 1) / WARMUP)
                optimizer.step()
                step += 1
                loss_total += float(local_loss)
                if timings:
                    times = [mean(events[i].elapsed_time(events[i + 1]) for events in timings)
                             for i in range(3)]
                    print(f"Rank 0 timing at step {step}, {len(timings)} poses: "
                          f"native forward {times[0]:.2f}ms/pose, PAE target and gradient {times[1]:.2f}ms/pose, "
                          f"native backward {times[2]:.2f}ms/pose, CPU data wait {host_wait:.3f}s/batch", flush=True)
                pose_count += total
                elapsed = monotonic() - started
                estimate = elapsed * len(schedule) / index
                if rank == 0 and (step % 25 == 0 or epoch == 0 and index in (1, 5)):
                    print(f"epoch {epoch + 1} step {step} poses {pose_count} PAE {loss_total / pose_count:.6f} "
                          f"elapsed {elapsed:.0f}s projected epoch {estimate:.0f}s", flush=True)
                if (rank == 0 and not saved_half and estimate >= LONG_EPOCH_SECONDS
                        and (len(schedule) + 1) // 2 <= index < len(schedule)):
                    checkpoint(epoch, progress={"batches": index, "poses": pose_count,
                                                "loss": loss_total, "seconds": elapsed})
                    saved_half = True
            reading.close()
            previous_seconds = monotonic() - started
            if pose_count != len(rotated) * POSES:
                raise ValueError("Native training epoch did not cover every scheduled pose")
            if rank == 0:
                checkpoint(epoch + 1)
                print(f"epoch {epoch + 1} complete, {pose_count} poses, mean PAE {loss_total / pose_count:.6f}, "
                      f"{previous_seconds:.0f}s", flush=True)
            barrier()
            evaluate(epoch + 1)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
