"""Train a DockQ percentile run with periodic uncropped validation and train evaluation."""

import argparse
from collections import defaultdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from dockq_checkpoint_reports import publish_checkpoint_report
from dockq_percentile_eval import merge_rows, plot_history, summarize, write_table
from recompute_results459_iptm import MANIFESTS, csv_rows


def card_check(data, cards):
    helper = HERE / "runtime/run_logging/cards_busy.py"
    command = [sys.executable, "-BI", helper, ",".join(cards), "--holder-file",
               str(data / "training/runs/gpu_holder_pids")]
    deadline = time.monotonic() + 30
    while True:
        if subprocess.check_output(command, text=True).strip() == "0":
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPUs {', '.join(cards)} have active jobs")
        time.sleep(2)


def prepare_shards(rows, cards):
    sizes = {row["pdb"]: int(row["tokens"]) for row in csv_rows(
        MANIFESTS / "cache_train_structures_extended.csv")}
    units = defaultdict(list)
    for row in rows:
        units[row["structure"], row["seed"]].append(row)
    parts, costs = [[] for _ in cards], [0 for _ in cards]
    for (pdb, _), group in sorted(units.items(), key=lambda item: -sizes.get(item[0][0], 600)):
        dest = min(range(len(cards)), key=costs.__getitem__)
        parts[dest].extend(group)
        costs[dest] += sizes.get(pdb, 600)**2
    if any(not part for part in parts):
        raise ValueError("Evaluation cohort has too few blueprints for the requested cards")
    return parts


def run_eval(data, cards, checkpoint, work, rows, split, epoch, cadence):
    destination = work / f"ep{epoch:02d}" / split
    destination.mkdir(parents=True, exist_ok=True)
    summary = destination / "metrics.json"
    if not summary.is_file():
        card_check(data, cards)
        jobs = []
        for card, group in zip(cards, prepare_shards(rows, cards), strict=True):
            inputs = destination / f"plan_gpu{card}.csv"
            output = destination / f"scores_gpu{card}.csv"
            if not output.is_file():
                write_table(inputs, group)
                command = [sys.executable, "-BI", HERE / "dockq_percentile_eval.py",
                           "--data-root", data, "--checkpoint", checkpoint,
                           "--rows", inputs, "--out", output]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=card, LAYERNORM_TYPE="openfold",
                           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
                with (destination / f"gpu{card}.log").open("a") as log:
                    job = subprocess.Popen(command, cwd=data, env=env, stdout=log, stderr=subprocess.STDOUT)
                jobs.append((card, job))
        failed = [card for card, job in jobs if job.wait()]
        if failed:
            raise RuntimeError(f"{split} epoch {epoch} evaluation failed on GPU(s) {failed}")
        predictions = [row for card in cards for row in csv_rows(destination / f"scores_gpu{card}.csv")]

        def identity(row):
            return tuple(str(row[k]) for k in ("structure", "seed", "pose", "interface", "a", "b"))

        expected = {identity(row): row for row in rows}
        found = {identity(row): float(row["predicted"]) for row in predictions}
        if (len(found) != len(predictions) or found.keys() != expected.keys()
                or not all(map(math.isfinite, found.values()))):
            raise ValueError(f"Invalid or incomplete score rows for {split} epoch {epoch}")
        scored = [{**row, "predicted": found[key]} for key, row in expected.items()]
        write_table(destination / "scores.csv", scored)
        temporary = summary.with_suffix(".tmp")
        temporary.write_text(json.dumps(summarize(scored), indent=2, allow_nan=False) + "\n")
        temporary.replace(summary)
    if not (destination / "checkpoint_report.json").is_file():
        publish_checkpoint_report(data, destination / f"scores_gpu{cards[0]}.csv", summarize)
    history = [(ep, json.loads(path.read_text())) for ep in range(cadence, epoch + 1, cadence)
               if (path := work / f"ep{ep:02d}" / split / "metrics.json").is_file()]
    plot_history(history, work / f"{split}_selection", split)
    print(f"Epoch {epoch} {split} report ready at {destination}", flush=True)


def run_train(data, cards, scores, work, epoch, previous, run_id, lr, readout_only, suffix=""):
    tag = f"{run_id}-e{epoch:03d}{suffix}"
    run = data / "training/runs" / tag
    if not run.exists():
        card_check(data, cards)
        argv = [sys.executable, "-BI", HERE / "train.py", "pae", "--data-root", data,
                "--cards", ",".join(cards), "--run-id", tag, "--epochs", str(epoch), "--lr", str(lr),
                "--dockq-percentile-csv", scores, "--dockq-percentile-weight", "1", "--execute"]
        if readout_only:
            argv.append("--dockq-readout-only")
        if previous is not None:
            argv.extend(("--resume", previous))
        print(f"Training DockQ percentile through epoch {epoch} on GPUs {', '.join(cards)}", flush=True)
        with (work / f"train_ep{epoch:02d}.log").open("a") as log:
            subprocess.run(argv, cwd=data, stdout=log, stderr=subprocess.STDOUT, check=True)
    status = json.loads((run / "status.json").read_text())
    if status["exit_code"] != 0:
        raise RuntimeError(f"Training did not finish successfully under {run}")
    resume = run / f"resume_ep{epoch}.pt"
    checkpoints = sorted(run.glob(f"head_ep{epoch}_step*.pt"))
    if not resume.is_file() or len(checkpoints) != 1:
        raise ValueError(f"Expected one complete epoch {epoch} checkpoint in {run}")
    return resume, checkpoints[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cards", default="1,4,7")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--run-id", default="dockq-percentile-coverage")
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="completed milestone to resume before the first requested evaluation")
    parser.add_argument("--eval-resume-train", action="store_true",
                        help="run missing train evaluation on the resume checkpoint before training")
    parser.add_argument("--readout-only", action="store_true")
    parser.add_argument("--train-eval-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    data, scores, plans, work = (path.resolve() for path in
                                  (args.data_root, args.scores, args.plans, args.work))
    cards = args.cards.split(",")
    if len(set(cards)) != len(cards) or any(not card.isdigit() for card in cards):
        parser.error("GPU IDs must be distinct nonnegative integers")
    if args.eval_every <= 0 or args.epochs <= 0 or args.epochs % args.eval_every:
        parser.error("--epochs must be a positive multiple of --eval-every")
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".", ".."):
        parser.error("--run-id must be a single directory name")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    previous = None
    resume_for_eval = None
    first_epoch = args.eval_every
    first_suffix = ""
    if args.resume_checkpoint:
        previous = args.resume_checkpoint.resolve(strict=True)
        match = re.fullmatch(r"resume_ep(\d+)\.pt", previous.name)
        initial_epoch = int(match[1]) if match else 0
        if not previous.is_file() or not 0 < initial_epoch < args.epochs:
            parser.error("--resume-checkpoint must identify an earlier completed epoch")
        first_epoch = (initial_epoch // args.eval_every + 1) * args.eval_every
        if initial_epoch % args.eval_every:
            first_suffix = f"-from{initial_epoch:03d}"
        print(f"Resuming from epoch {initial_epoch}; first requested evaluation at epoch {first_epoch}",
              flush=True)
    if args.eval_resume_train:
        if previous is None:
            parser.error("--eval-resume-train requires --resume-checkpoint")
        heads = sorted(previous.parent.glob(f"head_ep{initial_epoch}_step*.pt"))
        if len(heads) != 1:
            parser.error("Expected exactly one saved evaluation head beside the resume checkpoint")
        resume_for_eval = heads[0]
        print(f"Completing train evaluation at epoch {initial_epoch} before training", flush=True)
    splits = ("train",) if args.train_eval_only else ("holdout", "train")
    rows = {split: merge_rows(plans / split, scores) for split in splits}
    print(f"Verified matched evaluation cohorts: {', '.join(f'{name} {len(group):,} rows' for name, group in rows.items())}",
          flush=True)
    if not args.execute:
        return
    work.mkdir(parents=True, exist_ok=True)
    with (work / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume_for_eval is not None:
            run_eval(data, cards, resume_for_eval, work, rows["train"], "train",
                     initial_epoch, args.eval_every)
        for epoch in range(first_epoch, args.epochs + 1, args.eval_every):
            previous, checkpoint = run_train(
                data, cards, scores, work, epoch, previous, args.run_id, args.lr, args.readout_only,
                suffix=first_suffix if epoch == first_epoch else "")
            for split in splits:
                run_eval(data, cards, checkpoint, work, rows[split], split, epoch, args.eval_every)


if __name__ == "__main__":
    main()
