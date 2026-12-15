"""Verify the strictly greater than 30-minute holder-only recovery rule."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiment_queue import FULL, LORA, write_json
from gpu_watchdog import IDLE_SECONDS, PRIMARY, UNIT_LORA, IdleWindow, launch_fallback, recover
from test_experiment_queue import FixtureQueue

FREE = {"3": [], "4": [], "7": []}


class WatchdogTest(unittest.TestCase):
    def test_every_card_has_to_stay_free_past_thirty_minutes(self):
        idle = IdleWindow()
        for tick in range(0, IDLE_SECONDS + 1, 10):
            idle.observe(tick, FREE)
            self.assertFalse(idle.eligible(tick))
        idle.observe(IDLE_SECONDS + 10, FREE)
        self.assertTrue(idle.eligible(IDLE_SECONDS + 10))
        idle.observe(IDLE_SECONDS + 20, {**FREE, "4": [123]})
        self.assertFalse(idle.eligible(IDLE_SECONDS + 20))
        idle.observe(IDLE_SECONDS + 30, FREE)
        self.assertFalse(idle.eligible(IDLE_SECONDS + 30))

    def test_sampling_gap_does_not_count_as_observed_idle(self):
        idle = IdleWindow()
        idle.observe(0, FREE)
        idle.observe(2 * IDLE_SECONDS, FREE)
        self.assertFalse(idle.eligible(2 * IDLE_SECONDS))

    def test_prelaunch_recheck_aborts_if_a_gpu_client_appears(self):
        with TemporaryDirectory() as directory:
            queue = FixtureQueue(Path(directory), LORA)
            with patch("gpu_watchdog.clients_on_group", return_value={**FREE, "7": [123]}), \
                 patch("gpu_watchdog.systemd") as control, patch("gpu_watchdog.subprocess.run") as start:
                self.assertFalse(launch_fallback(queue, {}, IDLE_SECONDS + 10))
                control.assert_not_called()
                start.assert_not_called()

    def test_handoff_stops_its_own_waiting_services_before_fallback(self):
        with TemporaryDirectory() as directory:
            queue = FixtureQueue(Path(directory), LORA)
            with patch("gpu_watchdog.clients_on_group", return_value=FREE), \
                 patch("gpu_watchdog.recoverable", return_value=None), \
                 patch("gpu_watchdog.info", return_value={"ActiveState": "active"}), \
                 patch("gpu_watchdog.systemd") as control, \
                 patch("gpu_watchdog.subprocess.run",
                       return_value=subprocess.CompletedProcess([], 0, "", "")) as start:
                self.assertTrue(launch_fallback(queue, {}, IDLE_SECONDS + 10))
                self.assertEqual([call.args[1] for call in control.call_args_list], [PRIMARY, UNIT_LORA])
                self.assertIn("--recover", start.call_args.args[0])
                self.assertTrue((queue.state / "watchdog-fallback-request.json").is_file())

    def test_recovery_finishes_lora_first_and_preserves_full_head_progress(self):
        class RecoveryFixture(FixtureQueue):
            def start_stage(self, arm, epoch, *, recover_lora=False):
                if recover_lora:
                    self.validate_stage(LORA, 1)
                super().start_stage(arm, epoch)
        with TemporaryDirectory() as directory:
            queue = RecoveryFixture(Path(directory), LORA)
            queue.emit_artifacts(LORA, 1)
            queue.emit_artifacts(FULL, 1)
            write_json(queue.state / "watchdog-fallback-request.json", {"reason": "fixture"})
            with patch.object(queue, "preflight"), patch("gpu_watchdog.info", return_value={"ActiveState": "inactive"}):
                recover(queue)
            self.assertEqual(queue.executed, [(LORA, 2), (FULL, 2)])
            self.assertTrue((queue.state / "complete.json").is_file())


if __name__ == "__main__":
    unittest.main()
