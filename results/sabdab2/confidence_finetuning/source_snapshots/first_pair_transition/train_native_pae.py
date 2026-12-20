"""Train the Protenix PAE confidence path on cached SAbDab2 poses."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfileobj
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
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--crop-size", type=int, help="maximum number of tokens in each training crop")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--backend", choices=("native", "pytorch"), default="native")
    parser.add_argument("--train-scope", choices=("full", "pose-readout-first-transition"), default="full")
    parser.add_argument("--half-epoch", action="store_true")
    parser.add_argument("--val-every-half-epoch", action="store_true")
    parser.add_argument("--train-on-half-resume", action="store_true")
    parser.add_argument("--train-eval-cohort", type=Path,
                        help="fixed random Train evaluation cohort from the frozen training manifest")
    parser.add_argument("--train-eval-from", type=int, default=1,
                        help="first full epoch eligible for Train evaluation")
    parser.add_argument("--full-train-eval-epochs", type=int, nargs="+", default=())
    parser.add_argument("--eval-epochs", type=int, nargs="+", default=(5, 10))
    args = parser.parse_args()
    if args.crop_size is not None and args.crop_size < 1:
        parser.error("Training crop size must be positive")
    if args.train_eval_from < 1:
        parser.error("The first full Train evaluation epoch must be positive")
    if args.train_scope != "full" and args.backend != "native":
        parser.error("The pose/readout option is implemented for the native trainer")
    if args.val_every_half_epoch and (args.half_epoch or args.smoke_only):
        parser.error("Mid-epoch Val is unavailable in timing and smoke modes")
    if args.train_on_half_resume and (not args.resume or args.half_epoch or args.smoke_only):
        parser.error("Mid-epoch Train evaluation requires resuming a halfway checkpoint")
    if args.full_train_eval_epochs and (not args.resume or args.half_epoch or args.smoke_only):
        parser.error("Full Train evaluation requires resuming from a completed checkpoint")
    if len(set(args.full_train_eval_epochs)) != len(args.full_train_eval_epochs):
        parser.error("Each requested full Train evaluation epoch must appear once")
    if any(not 1 <= epoch <= args.epochs for epoch in args.eval_epochs):
        parser.error("Each evaluation checkpoint must fall within the requested training run")
    sys.path.insert(0, str(args.workflow))

    import numpy as np
    import torch
    import torch.distributed as dist
    import train as shared_train
    from native_cached_pae import NativeCachedPAE
    from dead_ops import CANDIDATES, SHIPPED_OPS
    from eval_metrics import summarize
    from train import (ADAMW, BASE_CROP, GRAD_CLIP, LONG_EPOCH_SECONDS, PAELoss, POSES, POSE_CHUNK,
                       WARMUP, assign_ranks, confidence_config, evaluation_output, file_sha256,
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
    subset = manifest["train_eval_subset"]
    train_prefix = "train"
    if args.train_eval_cohort:
        subset = json.loads(args.train_eval_cohort.read_text())
        if subset.get("source_manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError("The random Train evaluation cohort belongs to a different training manifest")
        train_prefix = "train_random500"
    subset_inputs = set(subset["input_ids"])
    subset_refs = set(subset["instances"])
    evaluation = [row for row in groups if row["input_id"] in subset_inputs]
    validation = [row for row in manifest["groups"] if row["split"] == "val"]
    if (not groups or {row["input_id"] for row in evaluation} != subset_inputs
            or {name for row in evaluation for name in row["instances"]} != subset_refs
            or len(subset_inputs) != 500
            or len(groups) * POSES != 320250):
        raise ValueError("Training and evaluation groups disagree with the frozen SAbDab2 cohort")
    train_coverage = (len(subset_inputs), len(subset_refs),
                      sum(len(row["instances"]) * POSES for row in evaluation))
    if not args.train_eval_cohort and train_coverage != (500, 913, 136950):
        raise ValueError("The headroom-selected Train evaluation cohort changed")
    if manifest.get("reference_sampling") != "cycle_one_reference_per_seed":
        raise ValueError("Expected one rotating training reference per seed")
    if (len({row["input_id"] for row in validation}) != 364
            or len({name for row in validation for name in row["instances"]}) != 502):
        raise ValueError("Validation groups disagree with the frozen SAbDab2 cohort")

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
                                     pose_readout_first_transition=args.train_scope == "pose-readout-first-transition")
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
              f"{args.train_scope} scope. "
              f"Train {len(groups) * POSES:,} poses per epoch, max crop {crop_size}, {world} GPUs. "
              f"Uncropped Train and Val evaluations at epochs {', '.join(map(str, args.eval_epochs))}.", flush=True)
        if args.train_eval_cohort:
            print(f"Random Train evaluation: {train_coverage[0]} inputs, {train_coverage[1]} references, "
                  f"{train_coverage[2]} pose/reference rows from {args.train_eval_cohort}.", flush=True)
        if args.val_every_half_epoch:
            print("Uncropped Val also runs at each halfway checkpoint.", flush=True)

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

        def evaluate_split(split, entries, counts, epoch, *, half=False):
            suffix = "-half" if half else ""
            path = args.output / f"{split}_epoch{epoch:02d}{suffix}.csv"
            report = path.with_suffix(".json")
            if not path.exists():
                validate_checkpoint(path, evaluation_head, config, objective, release, labels, roles,
                                    entries, plans, device, world, rank)
            if rank == 0:
                summarize(path)
                result = json.loads(report.read_text())
                actual = tuple(result[field] for field in ("distinct_inputs", "examples", "pose_rows"))
                if actual != counts or not np.isfinite(result["mean_pae_loss"]):
                    raise ValueError(f"Incomplete {split} evaluation at epoch {epoch}{suffix}: {actual}")
                print(f"Uncropped {split} epoch {epoch}{suffix} PAE {result['mean_pae_loss']:.6f}", flush=True)
            barrier()

        def evaluate(epoch):
            if epoch in args.eval_epochs:
                evaluate_split("val", validation, (364, 502, 75300), epoch)
                if epoch >= args.train_eval_from:
                    evaluate_split(train_prefix, evaluation, train_coverage, epoch)

        def evaluate_full_train(epoch):
            import pandas as pd

            path = args.output / f"train_full_epoch{epoch:02d}.csv"
            prior = args.output / f"{train_prefix}_epoch{epoch:02d}.csv"
            prior_report = prior.with_suffix(".json")
            remainder = args.output / f".train_full_epoch{epoch:02d}_remaining.csv"
            if not prior.is_file() or not prior_report.is_file():
                raise ValueError("The matched Train subset evaluation must finish before the full evaluation")
            outstanding = [row for row in groups if row["input_id"] not in subset_inputs]
            if not path.is_file() and not remainder.is_file():
                validate_checkpoint(remainder, evaluation_head, config, objective, release, labels, roles,
                                    outstanding, plans, device, world, rank)
            if rank == 0:
                if not path.is_file():
                    with evaluation_output(path) as combined, prior.open(newline="") as subset_rows, \
                            remainder.open(newline="") as new_rows:
                        header = subset_rows.readline()
                        if not header or header != new_rows.readline():
                            raise ValueError("The full and subset Train evaluation CSV columns differ")
                        combined.write(header)
                        copyfileobj(subset_rows, combined)
                        copyfileobj(new_rows, combined)
                keys = ["input_id", "instance", "seed", "sample_id"]
                poses = pd.read_csv(path, usecols=keys, dtype={"seed": str}).drop_duplicates()
                expected = {(row["input_id"], ref, str(row["seed"])) for row in groups for ref in row["instances"]}
                counts = poses.groupby(keys[:-1], sort=False).size()
                if (set(counts.index) != expected or not counts.eq(POSES).all()
                        or not poses["sample_id"].between(0, POSES - 1).all()):
                    raise ValueError("The full Train evaluation does not cover the frozen pose/reference keys")
                summarize(path)
                result = json.loads(path.with_suffix(".json").read_text())
                if result["pose_rows"] != len(expected) * POSES or not np.isfinite(result["mean_pae_loss"]):
                    raise ValueError("The full Train evaluation report is incomplete")
                remainder.unlink(missing_ok=True)
                print(f"Uncropped full Train epoch {epoch} PAE {result['mean_pae_loss']:.6f}, "
                      f"{result['distinct_inputs']} inputs and {result['pose_rows']} pose/reference rows.",
                      flush=True)
            barrier()

        if args.full_train_eval_epochs and (cursor is not None
                or any(not 1 <= epoch <= first_epoch for epoch in args.full_train_eval_epochs)):
            raise ValueError("Full Train evaluations require completed checkpoints at or before the resume epoch")
        if args.train_on_half_resume and cursor is None:
            raise ValueError("Mid-epoch Train evaluation requires a saved halfway checkpoint")
        if cursor is None:
            evaluate(first_epoch)
        elif args.val_every_half_epoch:
            evaluate_split("val", validation, (364, 502, 75300), first_epoch + 1, half=True)
        if args.train_on_half_resume:
            evaluate_split(train_prefix, evaluation, train_coverage, first_epoch + 1, half=True)
        for epoch in args.full_train_eval_epochs:
            source = state
            if epoch != first_epoch:
                source = torch.load(args.output / f"epoch{epoch:02d}.pt", weights_only=True, map_location="cpu")
                if source["epoch"] != epoch or source["cursor"] is not None or source["identity"] != state["identity"]:
                    raise ValueError(f"Full Train evaluation checkpoint at epoch {epoch} differs from the resumed run")
            for parameter, value in zip(parameters, source["weights"], strict=True):
                parameter.copy_(value)
            if rank == 0:
                print(f"Evaluating full uncropped Train at checkpoint epoch {epoch}.", flush=True)
            evaluate_full_train(epoch)
        if args.full_train_eval_epochs:
            for parameter, value in zip(parameters, state["weights"], strict=True):
                parameter.copy_(value)
            if rank == 0:
                print(f"Continuing training from epoch {first_epoch}, optimizer step {step}, "
                      "after full Train evaluations.", flush=True)
        if args.half_epoch and (first_epoch or cursor is not None):
            raise ValueError("The speed check must start at shipped epoch 0")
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
                if args.half_epoch and index == (len(schedule) + 1) // 2:
                    if rank == 0:
                        checkpoint(epoch, progress={"batches": index, "poses": pose_count,
                                                    "loss": loss_total, "seconds": elapsed})
                        result = {"backend": args.backend, "steps": index, "poses": pose_count,
                                  "seconds": elapsed, "mean_pae_loss": loss_total / pose_count,
                                  "gpus": world, "parameter_elements": sum(size for _, size in layout)}
                        save_atomic(args.output / "half_epoch.json",
                                    lambda out: out.write(json.dumps(result, indent=2).encode() + b"\n"))
                        print(f"{args.backend} half epoch complete, {pose_count} poses, {elapsed:.0f}s", flush=True)
                    reading.close()
                    barrier()
                    if world > 1:
                        dist.destroy_process_group()
                    return
                save_half = args.val_every_half_epoch or (
                    rank == 0 and max(estimate, previous_seconds) >= LONG_EPOCH_SECONDS
                )
                if save_half and not saved_half and (len(schedule) + 1) // 2 <= index < len(schedule):
                    if rank == 0:
                        checkpoint(epoch, progress={"batches": index, "poses": pose_count,
                                                    "loss": loss_total, "seconds": elapsed})
                    saved_half = True
                    if args.val_every_half_epoch:
                        evaluation_started = monotonic()
                        barrier()
                        evaluate_split("val", validation, (364, 502, 75300), epoch + 1, half=True)
                        started += monotonic() - evaluation_started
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
