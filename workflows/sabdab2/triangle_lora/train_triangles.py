"""Train native Protenix PAE with corrected 768-token crops and 30-by-10 Adam updates."""

import argparse
import hashlib
import json
import math
import os
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import torch
import torch.distributed as dist

from schedule import POSES_PER_EPOCH, UPDATES_PER_EPOCH, group_key, make_schedule, schedule_digest

CROP = 768
WARMUP = 20
MAX_EPOCH = 4
ISSUE18_EPOCH2_TRAINER = "fdeeb23b1d519e588fe9ebb340cba884b6dae95c89473b12555b566df5b02af6"


def atomic_write(path, write):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as out:
        pending = Path(out.name)
        try:
            write(out)
            out.flush()
            os.fsync(out.fileno())
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_write(path, lambda out: out.write((json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()))


def readouts(checkpoint):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
    names = {"linear_no_bias_d", "linear_no_bias_d_wo_onehot", "pae_ln", "linear_no_bias_pae"}
    result = {}
    for key, weight in state.get("model", state).items():
        key = key.removeprefix("module.")
        if key.startswith("confidence_head.") and key.rsplit(".", 2)[-2] in names:
            result[key.removeprefix("confidence_head.")] = weight.float()
    if len(result) != 5:
        raise ValueError("Expected five shipped pose-injection and PAE tensors")
    return result


def cohorts(manifest_path, train_cohort):
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    subset = json.loads(train_cohort.read_text())
    digest = hashlib.sha256(raw).hexdigest()
    if subset.get("source_manifest_sha256") != digest:
        raise ValueError("Random Train 500 cohort and frozen manifest differ")
    if manifest.get("reference_sampling") != "cycle_one_reference_per_seed":
        raise ValueError("Expected the control's rotating training references")
    groups = [row for row in manifest["groups"] if row["split"] == "train"]
    validation = [row for row in manifest["groups"] if row["split"] == "val"]
    subset_inputs = set(subset["input_ids"])
    evaluation = [row for row in groups if row["input_id"] in subset_inputs]
    if {row["input_id"] for row in evaluation} != subset_inputs or {
        ref for row in evaluation for ref in row["instances"]
    } != set(subset["instances"]):
        raise ValueError("The frozen random Train 500 inputs or references differ")
    counts = {}
    for split, rows, expected_inputs, expected_refs in (
        ("val", validation, 364, 502), ("train_random500", evaluation, 500, len(subset["instances"])),
    ):
        input_ids = {row["input_id"] for row in rows}
        references = {ref for row in rows for ref in row["instances"]}
        if (len(input_ids), len(references), len(rows)) != (expected_inputs, expected_refs, 5 * expected_inputs):
            raise ValueError(f"Unexpected frozen {split} coverage")
        counts[split] = (expected_inputs, expected_refs, 150 * expected_refs)
    if {row["input_id"] for row in groups} & {row["input_id"] for row in validation}:
        raise ValueError("A frozen model input is shared by Train and Val")
    if len(groups) != 10675:
        raise ValueError("Expected 2,135 Train model inputs, each with five seeds")
    return manifest, digest, groups, validation, evaluation, counts


class EvaluationHead:
    def __init__(self, native):
        self.native = native
        self.training = True

    def train(self, mode=True):
        self.training = mode
        self.native.set_evaluation(not mode)

    def eval(self):
        self.train(False)


def native_backward(native, objective, pose_loss, batch, index, scale):
    pose = batch["positions"][index:index + 1]
    logits = native(None, None, batch, pose)
    with torch.enable_grad():
        logits.requires_grad_(True)
        loss = pose_loss(objective, logits, pose, batch, index)
        (cotangent,) = torch.autograd.grad(loss * scale, logits)
    native.backward(cotangent.detach())
    return loss.detach()


def training_schedule(runtime, groups, epoch):
    return make_schedule(runtime.training_groups_for_epoch(groups, epoch, True), epoch)


def batch_pose_count(batch):
    return sum(len(row["samples"]) for row in batch)


def smoke_full_head(args, runtime, native, parameters, objective, cases, group, device):
    weights, = parameters.parameters
    original = weights.detach().clone()
    parameters.materialize()
    losses = []
    for case in cases:
        indices = [i for i, pose in enumerate(case.get("pose_indices", range(30))) if pose in (0, 1)]
        if indices:
            batch = runtime.to_device(case, device)
            for index in indices:
                losses.append(native_backward(native, objective, runtime.pose_loss, batch, index, .5))
    if len(losses) != 2:
        raise ValueError("The full-head preflight must cover two distinct poses")
    loss = torch.stack(losses).mean()
    parameters.project_gradient()
    chunks = weights.grad.split([count for _, count in parameters.layout])
    missing = [name for (name, _), chunk in zip(parameters.layout, chunks, strict=True)
               if not torch.isfinite(chunk).all() or not chunk.abs().max().item()]
    if missing or not torch.isfinite(loss):
        raise RuntimeError(f"Invalid full-head PAE preflight gradients: {missing}")
    optimizer = parameters.optimizer()
    optimizer.param_groups[0]["lr"] = parameters.peak_rates[0] / WARMUP
    torch.nn.utils.clip_grad_norm_(parameters.parameters, 25, error_if_nonfinite=True)
    optimizer.step()
    if torch.equal(original, weights):
        raise RuntimeError("Full-head Adam preflight did not update the native weights")
    write_json(args.output / "gpu-preflight.json", {
        "scope": "full-head", "input_id": group["input_id"], "seed": group["seed"],
        "reference": group["instances"][0], "sample_ids": [0, 1], "tokens": len(batch["features"]["asym_id"]),
        "trainable_parameters": weights.numel(), "training_pae_loss": float(loss),
        "native_tensors_with_finite_nonzero_gradient": len(chunks), "optimizer": "Adam",
        "weight_decay": optimizer.defaults["weight_decay"], "peak_lr": parameters.peak_rates[0],
    })
    print(f"Full-head GPU preflight passed for {len(chunks)} tensors and {weights.numel():,} parameters.",
          flush=True)


def smoke(args, runtime, native, adapters, config, objective, groups, release, labels, roles, plans, device):
    # Use a real training crop at the maximum supported size for both programs.
    original = min(groups, key=lambda g: (abs(plans[g["input_id"]]["tokens"] - CROP),
                                          group_key(g)))
    group = runtime.training_groups_for_epoch([original], 0, True)[0]
    cases = runtime.load_batch(release, labels, roles, group, 0, CROP, pose_mapped_crop=True)
    if args.scope == "full-head":
        smoke_full_head(args, runtime, native, adapters, objective, cases, group, device)
        return
    case = next(case for case in cases if 0 in case.get("pose_indices", range(30)))
    index = list(case.get("pose_indices", range(30))).index(0)
    batch = runtime.to_device(case, device)
    pose = batch["positions"][index:index + 1]
    if adapters is not None:
        adapters.materialize()
    native.set_evaluation(True)
    logits = native(None, None, batch, pose).cpu()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite shipped or initial LoRA logits")
    if args.smoke == "baseline":
        atomic_write(args.smoke_logits, lambda out: torch.save(logits, out))
        return
    baseline = torch.load(args.smoke_logits, weights_only=True, map_location="cpu")
    torch.testing.assert_close(logits, baseline, rtol=1e-4, atol=1e-4)
    parity = (logits - baseline).abs().max().item()
    native.set_evaluation(False)
    optimizer = adapters.optimizer()
    all_b = [b for _, b in adapters.adapters.values()]
    all_a = [a for a, _ in adapters.adapters.values()]
    frozen = {name: original.clone() for name, original in adapters.base.items()}
    previous = [p.detach().clone() for p in adapters.parameters]
    for step in range(2):
        adapters.materialize()
        loss = native_backward(native, objective, runtime.pose_loss, batch, index, 1.0)
        adapters.project_gradient()
        if step == 0 and any(torch.count_nonzero(p.grad).item() for p in all_a):
            raise RuntimeError("A gradients must be zero while B is zero")
        expected = all_b + adapters.native_parameters + (all_a if step else [])
        if not torch.isfinite(loss) or any(
            not torch.isfinite(p.grad).all() or not p.grad.abs().max().item() for p in expected
        ):
            raise RuntimeError("An active adapter or native readout lacked finite nonzero gradients")
        torch.nn.utils.clip_grad_norm_(adapters.parameters, 25, error_if_nonfinite=True)
        for settings, lr in zip(optimizer.param_groups, adapters.peak_rates, strict=True):
            settings["lr"] = lr * (step + 1) / WARMUP
        optimizer.step()
    if any(torch.equal(old, p) for old, p in zip(previous, adapters.parameters, strict=True)):
        raise RuntimeError("At least one intended trainable tensor did not change")
    if any(not torch.equal(value, adapters.base[name]) for name, value in frozen.items()):
        raise RuntimeError("A frozen native triangle matrix changed")
    write_json(args.output / "gpu-preflight.json", {
        "input_id": group["input_id"], "seed": group["seed"], "reference": group["instances"][0],
        "sample_id": 0, "tokens": len(batch["features"]["asym_id"]), "max_abs_logit_difference": parity,
        "trainable_parameters": sum(p.numel() for p in adapters.parameters),
        "all_adapters_and_readouts_verified": True,
    })
    print(f"LoRA GPU preflight passed. Max absolute shipped-logit difference {parity:.6g}.", flush=True)


def resume_identity_matches(checkpoint, identity):
    if checkpoint["identity"] == identity:
        return True
    # Only the issued full-head epoch-2 checkpoint may bridge the change that
    # extends the epoch limit. The manifest, data, library, and all other code
    # hashes must still match.
    if identity["scope"] != "full-head" or checkpoint["step"] != 2 * UPDATES_PER_EPOCH:
        return False
    previous = {**identity, "code": {
        **identity["code"], "train_triangles.py": ISSUE18_EPOCH2_TRAINER,
    }}
    return checkpoint["identity"] == previous


def run_training(args, runtime, native, adapters, config, objective, groups, validation, evaluation,
                 counts, release, labels, roles, plans, device, rank, world, identity):
    from report import summarize_checkpoint

    optimizer = adapters.optimizer()
    parameters = adapters.parameters
    runtime.forward_pae = native
    head = EvaluationHead(native)

    def barrier():
        if world > 1:
            dist.barrier()

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    barrier()

    state = None if args.resume is None else torch.load(args.resume, map_location="cpu", weights_only=True)
    step = 0
    totals = {"loss": 0.0, "poses": 0, "seconds": 0.0}
    if state is not None:
        if not resume_identity_matches(state, identity):
            raise ValueError("Checkpoint inputs, code, native library or optimizer layout changed")
        step = state["step"]
        if step <= 0 or step % (UPDATES_PER_EPOCH // 2):
            raise ValueError("Expected a full-epoch or half-epoch checkpoint")
        if step > args.through_epoch * UPDATES_PER_EPOCH:
            raise ValueError("Checkpoint is past the requested final epoch")
        for p, value in zip(parameters, state["parameters"], strict=True):
            p.copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        if step % UPDATES_PER_EPOCH:
            totals.update(state["totals"])

    def evaluate(epoch):
        adapters.materialize()
        for name, entries in (("val", validation), ("train_random500", evaluation)):
            path = args.output / f"{name}_epoch{epoch:02d}.csv"
            exists = [path.is_file()] if rank == 0 else [None]
            if world > 1:
                dist.broadcast_object_list(exists, src=0)
            if not exists[0]:
                runtime.validate_checkpoint(path, head, config, objective, release, labels, roles,
                                            entries, plans, device, world, rank)
            if rank == 0:
                report = summarize_checkpoint(path, counts[name])
                print(f"{name} epoch {epoch} uncropped PAE {report['mean_pae_loss']:.6f}, "
                      f"pooled top-1 DockQ {report['fine_tuned']['selected_mean_dockq']:.6f}", flush=True)
            barrier()

    if step and step % UPDATES_PER_EPOCH == 0:
        evaluate(step // UPDATES_PER_EPOCH)

    for epoch in range(step // UPDATES_PER_EPOCH, args.through_epoch):
        offset = step % UPDATES_PER_EPOCH
        schedule = training_schedule(runtime, groups, epoch)
        digest = schedule_digest(schedule)
        if offset and (state["schedule_digest"] != digest
                       or totals["poses"] != sum(batch_pose_count(batch) for _, batch in schedule[:offset])):
            raise ValueError("Resumed optimizer cursor and pose schedule differ")
        identity_step_start = step
        local = [(window, runtime.assign_ranks(batch, world, plans, lambda _: CROP)[rank], batch_pose_count(batch))
                 for window, batch in schedule[offset:]]
        reads = {}
        for window, batch, _ in local:
            for group in batch:
                reads.setdefault((window, *group_key(group)), group)

        def load(group):
            start = monotonic()
            cases = runtime.load_batch(release, labels, roles, group, epoch, CROP, pose_mapped_crop=True)
            samples = [sample for case in cases for sample in case.get("pose_indices", range(30))]
            if sorted(samples) != list(range(30)):
                raise ValueError(f"Mapped crops do not cover the 30 unique poses of {group_key(group)}")
            return cases, monotonic() - start

        window_cases = {}
        current_window = None
        started = monotonic() - totals["seconds"]
        load_seconds = wait_seconds = 0.0
        loaded = 0
        with_prefetch = runtime.prefetch(iter(reads.values()), load)
        try:
            for index, (window, batch, count) in enumerate(local, offset + 1):
                if current_window != window:
                    window_cases.clear()
                    current_window = window
                adapters.materialize()
                local_loss = torch.zeros((), device=device)
                for group in batch:
                    key = group_key(group)
                    if key not in window_cases:
                        t0 = monotonic()
                        window_cases[key], seconds = next(with_prefetch)
                        load_seconds += seconds
                        wait_seconds += monotonic() - t0
                        loaded += 1
                    requested = set(group["samples"])
                    for case in window_cases[key]:
                        indices = [i for i, sample in enumerate(case.get("pose_indices", range(30)))
                                   if sample in requested]
                        if indices:
                            device_case = runtime.to_device(case, device)
                            for pose in indices:
                                local_loss += native_backward(native, objective, runtime.pose_loss,
                                                              device_case, pose, 1 / count)
                adapters.project_gradient()
                # Reduce optimizer gradients. LoRA's effective native matrix
                # gradients have already been projected into the adapters.
                gradients = [p.grad.flatten() for p in parameters]
                packed = (gradients[0] if len(gradients) == 1 else torch.cat(gradients)).cpu()
                loss = local_loss.cpu()
                if world > 1:
                    dist.all_reduce(packed)
                    dist.all_reduce(loss)
                packed = packed.to(device)
                for p, grad in zip(parameters, packed.split([p.numel() for p in parameters]), strict=True):
                    p.grad = grad.view_as(p)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 25, error_if_nonfinite=True)
                for settings, rate in zip(optimizer.param_groups, adapters.peak_rates, strict=True):
                    settings["lr"] = rate * min(1.0, (step + 1) / WARMUP)
                optimizer.step()
                step += 1
                totals["loss"] += float(loss)
                totals["poses"] += count
                totals["seconds"] = monotonic() - started
                if not math.isfinite(totals["loss"]):
                    raise RuntimeError("Nonfinite training PAE")
                if step % 25 == 0 or step - identity_step_start in (1, 5) or index == UPDATES_PER_EPOCH:
                    timings = torch.tensor([load_seconds, wait_seconds, loaded], dtype=torch.float64)
                    if world > 1:
                        dist.all_reduce(timings)
                    if rank == 0:
                        elapsed = totals["seconds"]
                        print(f"epoch {epoch + 1} update {index}/{UPDATES_PER_EPOCH} global {step} "
                              f"poses {totals['poses']} PAE {totals['loss'] / totals['poses']:.6f} "
                              f"gradient norm {float(norm):.3f} elapsed {elapsed:.0f}s "
                              f"projected {elapsed * UPDATES_PER_EPOCH / index:.0f}s "
                              f"trunk/crop {float(timings[0]) / max(1, float(timings[2])):.3f}s/bundle "
                              f"rank-average data wait {float(timings[1]) / world:.1f}s", flush=True)
                if index in (534, UPDATES_PER_EPOCH):
                    if rank == 0:
                        suffix = "-half" if index == 534 else ""
                        checkpoint = {"identity": identity, "step": step, "schedule_digest": digest,
                                      "totals": dict(totals), "parameters": [p.detach().cpu() for p in parameters],
                                      "optimizer": optimizer.state_dict()}
                        atomic_write(args.output / f"epoch{epoch + 1:02d}{suffix}.pt",
                                     lambda out: torch.save(checkpoint, out))
                    barrier()
        finally:
            with_prefetch.close()
        if totals["poses"] != POSES_PER_EPOCH:
            raise ValueError("Epoch did not include exactly 320,250 distinct training poses")
        if rank == 0:
            write_json(args.output / f"training_epoch{epoch + 1:02d}.json", totals)
        totals = {"loss": 0.0, "poses": 0, "seconds": 0.0}
        evaluate(epoch + 1)


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workflow", "manifest", "train-cohort", "shipped", "native-bundle", "library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--scope", choices=("triangle-lora", "full-head"), default="triangle-lora")
    parser.add_argument("--through-epoch", type=int, choices=range(1, MAX_EPOCH + 1), default=2,
                        help="finish training and both evaluations through this epoch")
    parser.add_argument("--check-schedule", action="store_true")
    parser.add_argument("--smoke", choices=("baseline", "lora", "full-head"))
    parser.add_argument("--smoke-logits", type=Path)
    args = parser.parse_args()
    if args.smoke == "full-head" and args.scope != "full-head":
        parser.error("Full-head smoke requires --scope full-head")
    if args.scope == "full-head" and args.smoke not in (None, "full-head"):
        parser.error("Full-head scope accepts only --smoke full-head")
    sys.path.insert(0, str(args.workflow))
    import train as runtime
    from adapters import FullHeadParameters, TriangleAdapters
    from native_cached_pae import NativeCachedPAE

    torch.set_num_threads(1)
    manifest, digest, groups, validation, evaluation, counts = cohorts(args.manifest, args.train_cohort)
    if args.check_schedule:
        for epoch in range(args.through_epoch):
            batches = training_schedule(runtime, groups, epoch)
            if schedule_digest(batches) != schedule_digest(training_schedule(runtime, list(reversed(groups)), epoch)):
                raise ValueError("Fixed epoch schedule is not reproducible")
            print(f"Epoch {epoch + 1} has {len(batches):,} updates covering {POSES_PER_EPOCH:,} poses. "
                  f"Schedule {schedule_digest(batches)}")
        return

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    # Compute LoRA matrix products in FP32. The native kernels have their own
    # established BF16/TF32 policy for confidence forward and backward.
    torch.set_float32_matmul_precision("highest")
    if world > 1:
        dist.init_process_group("gloo", timeout=timedelta(hours=2))
    torch.cuda.set_stream(torch.cuda.Stream(device=device))
    release, labels = Path(manifest["release"]), Path(manifest["labels"])
    _, roles, plans = runtime.inventories(release)
    with torch.no_grad():
        native = NativeCachedPAE(args.library, args.native_bundle, readouts(args.shipped),
                                 torch.cuda.current_stream(), train_full=True,
                                 triangle_lora=args.scope == "triangle-lora" and args.smoke != "baseline")
        effective, gradient, layout = native.bind_training(device)
        config = runtime.confidence_config(device)
        objective = runtime.PAELoss(**config.loss.pae)
        adapters = None
        if args.smoke != "baseline":
            parameterization = TriangleAdapters if args.scope == "triangle-lora" else FullHeadParameters
            adapters = parameterization(effective, gradient, layout)
        if args.smoke:
            args.output.mkdir(parents=True, exist_ok=True)
            smoke(args, runtime, native, adapters, config, objective, groups, release, labels,
                  roles, plans, device)
            return
        identity = [None]
        if rank == 0:
            package = Path(__file__).resolve().parent
            files = [package / name for name in ("train_triangles.py", "schedule.py", "adapters.py",
                                                "native_cached_pae.py", "report.py")]
            binary = sorted(args.native_bundle.glob("*.bin.zst"))
            if len(binary) != 1:
                raise ValueError("Expected exactly one native shipped weights bundle")
            identity[0] = {"manifest": digest, "cohort": runtime.file_sha256(args.train_cohort),
                           "library": runtime.file_sha256(args.library),
                           "shipped": runtime.file_sha256(args.shipped),
                           "bundle": runtime.file_sha256(binary[0]), "layout": layout, "scope": args.scope,
                           "code": {path.name: runtime.file_sha256(path) for path in files},
                           "workflow": {name: runtime.file_sha256(args.workflow / name) for name in
                                        ("train.py", "data.py", "eval_metrics.py")}}
            count = sum(parameter.numel() for parameter in adapters.parameters)
            print(f"Training {count:,} {args.scope} parameters with plain Adam across {world} GPUs, "
                  f"peak learning rates {adapters.peak_rates}.", flush=True)
        if world > 1:
            dist.broadcast_object_list(identity, src=0)
        run_training(args, runtime, native, adapters, config, objective, groups, validation, evaluation,
                     counts, release, labels, roles, plans, device, rank, world, identity[0])
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
