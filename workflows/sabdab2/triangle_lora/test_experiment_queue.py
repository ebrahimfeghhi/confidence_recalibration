"""Exercise the ordered queue and the live-worker park on CPU fixtures."""

from decimal import Decimal
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

import torch

from experiment_queue import (ARMS, COHORTS, FULL, LORA, METRICS, PEAK, STEPS, AlderaanQueue,
                              run_order, selection, write_json)


def report(split, top=0.5, pooled=0.12, within=0.078):
    inputs, references, poses = COHORTS[split]
    return {
        "distinct_inputs": inputs, "examples": references, "pose_rows": poses, "mean_pae_loss": 2.1,
        "fine_tuned": {"selected_mean_dockq": top, "spearman_across_seeds": pooled},
        "within_seed": {"fine_tuned": {"within_seed_spearman": within}},
    }


class FixtureQueue(AlderaanQueue):
    def __init__(self, directory, winner):
        super().__init__(directory, directory / "state", sys.executable)
        self.state.mkdir()
        self.winner = winner
        self.executed = []

    def emit_artifacts(self, arm, epoch):
        path = self.checkpoints[arm]
        path.mkdir(parents=True, exist_ok=True)
        for suffix in ("-half", ""):
            step = epoch * STEPS - (STEPS // 2 if suffix else 0)
            torch.save({"step": step, "optimizer": {
                "param_groups": [{"lr": rate} for rate in PEAK[arm]], "state": {0: {"step": torch.tensor(step)}},
            }}, path / f"epoch{epoch:02d}{suffix}.pt")
        for split in COHORTS:
            result = self.report_path(arm, split, epoch)
            result.with_suffix(".csv").write_text("input_id,pose\nexample,0\n")
            write_json(result, report(split, top=0.501 if arm == self.winner else 0.5))

    def finish_live_lora_epoch1(self):
        self.executed.append((LORA, 1))
        self.emit_artifacts(LORA, 1)

    def start_stage(self, arm, epoch):
        self.executed.append((arm, epoch))
        if epoch == 2:
            self.validate_stage(arm, 1)
        self.emit_artifacts(arm, epoch)


class ExperimentQueueTest(unittest.TestCase):
    def test_full_precision_and_all_tiebreakers(self):
        baseline = report("val")
        full_results = [
            (report("val", top=Decimal("0.50000000000000001"), pooled=.01), FULL, METRICS[0]),
            (report("val", pooled=.121, within=.01), FULL, METRICS[1]),
            (report("val", within=.079), FULL, METRICS[2]),
            (report("val"), LORA, "exact_tie_prioritize_lora"),
        ]
        for full, expected, basis in full_results:
            with self.subTest(basis=basis):
                result = selection({LORA: baseline, FULL: full})
                self.assertEqual(result["winner"], expected)
                self.assertEqual(result["decided_by"], basis)
        with self.assertRaises(ValueError):
            selection({LORA: baseline, FULL: report("val", top=float("nan"))})

    def test_all_four_stages_and_eight_reports_for_either_winner(self):
        for winner in ARMS:
            with self.subTest(winner=winner), TemporaryDirectory() as directory:
                queue = FixtureQueue(Path(directory), winner)
                decision = run_order(queue.stage, queue.comparison_report, queue.record)
                self.assertEqual(queue.executed, [(LORA, 1), (FULL, 1), (winner, 2), (decision["remaining"], 2)])
                self.assertTrue((queue.state / "epoch1-selection.json").exists())
                for arm in ARMS:
                    for epoch in (1, 2):
                        queue.validate_stage(arm, epoch)
                        self.assertTrue((queue.state / f"{arm}-epoch{epoch}.json").exists())
                run_order(queue.stage, queue.comparison_report, queue.record)
                self.assertEqual(len(queue.executed), 4)

    def test_stop_after_a_failed_stage(self):
        calls = []
        def stage(arm, epoch):
            calls.append((arm, epoch))
            if arm == FULL and epoch == 1:
                raise RuntimeError("evaluation failed")
        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            run_order(stage, lambda _: self.fail("Comparison started"), lambda _: self.fail("Selection recorded"))
        self.assertEqual(calls, [(LORA, 1), (FULL, 1)])

    @unittest.skipUnless(hasattr(os, "pidfd_open"), "Linux pidfd required")
    def test_live_worker_parks_before_final_report(self):
        with TemporaryDirectory() as directory:
            queue = FixtureQueue(Path(directory), FULL)
            queue.emit_artifacts(LORA, 1)
            path = queue.report_path(LORA, "train_random500", 1)
            base = report("train_random500")
            base.pop("within_seed")
            write_json(path, base)
            worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            observed_stopped = []
            def finish_report():
                deadline = monotonic() + 5
                while monotonic() < deadline:
                    if "\nState:\tT" in Path(f"/proc/{worker.pid}/status").read_text():
                        observed_stopped.append(True)
                        break
                    sleep(.01)
                sleep(.05)
                write_json(path, report("train_random500"))

            def stop(*args, **kwargs):
                self.assertEqual(args[0], "stop")
                self.assertTrue(observed_stopped)
                worker.kill()
                worker.wait(timeout=5)
            thread = Thread(target=finish_report)
            thread.start()
            try:
                with patch.object(queue, "lora_worker_pidfd", side_effect=lambda: os.pidfd_open(worker.pid)), \
                     patch("experiment_queue.systemd", side_effect=stop), \
                     patch("experiment_queue.info", return_value={"ActiveState": "active"}), \
                     patch.object(queue, "observed_lora_epoch2", return_value=False):
                    AlderaanQueue.finish_live_lora_epoch1(queue)
                self.assertTrue((queue.state / "original-lora-epoch1-handoff.json").exists())
            finally:
                thread.join(timeout=6)
                if worker.poll() is None:
                    worker.kill()
                    worker.wait(timeout=5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
