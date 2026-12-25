"""Whole runs against the fake services, including SIGKILL at every stage."""
from __future__ import annotations

import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))

import demo  # noqa: E402
from demo import Playground, wait_for  # noqa: E402
from fake_services import call  # noqa: E402

from apple_silicon_media_arbiter.lockfile import SwitchLockCoordinator  # noqa: E402


class ServiceCase(unittest.TestCase):
    delay = 0.1

    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.play = Playground(Path(holder.name), self.delay)
        self.configure(self.play.config)
        self.play.__enter__()
        self.addCleanup(self.play.__exit__)
        self.state = Path(self.play.config["state_dir"])

    def configure(self, config: dict) -> None:
        pass

    def yield_state(self):
        try:
            return json.loads((self.state / "yield.json").read_text())["state"]
        except FileNotFoundError:
            return None

    def assert_clean(self) -> None:
        _, state = self.play.cli("status")
        self.assertTrue(self.play.llm_healthy())
        self.assertFalse(state["llm_restart_owed"] or state["lock_held"], state)
        self.assertNotIn("running", state["jobs"])

    def kill_run_when(self, what: str, condition, command=None) -> None:
        with tempfile.TemporaryFile() as output:
            victim = subprocess.Popen(command or self.play.command("run"),
                                      stdout=output, stderr=output)

            def reached() -> bool:
                if victim.poll() is None:
                    return condition()
                output.seek(0)
                self.fail(f"run ended before {what}: {output.read().decode()}")
            try:
                wait_for(what, reached)
            finally:
                victim.kill()
                victim.wait()


class KillTests(ServiceCase):
    delay = 1.5  # wide enough to hit the stop and the start of the model server

    def kill_in_state(self, state: str) -> None:
        self.play.enqueue(seconds=0.1)
        self.kill_run_when(state, lambda: self.yield_state() == state)
        code, report = self.play.cli("run")
        self.assertEqual(code, 0, report)
        self.assert_clean()
        events = self.play.events()
        self.assertEqual(events.count("llm started") - events.count("llm stopped"), 1, events)
        self.assertIn("workflow success", events)

    def test_killed_while_stopping_the_model_server(self) -> None:
        self.kill_in_state("stopping")

    def test_killed_while_the_model_server_is_stopped(self) -> None:
        self.kill_in_state("yielded")

    def test_killed_while_starting_the_model_server(self) -> None:
        self.kill_in_state("restoring")


class KilledSwitchTests(ServiceCase):
    delay = 1.5

    def configure(self, config: dict) -> None:
        del config["comfy"]  # recovery works without one

    def test_recover_starts_the_profile_that_was_chosen(self) -> None:
        self.kill_run_when("the stop", lambda: self.yield_state() == "yielded", [
            sys.executable, "-m", "apple_silicon_media_arbiter.switcher", "use", "small",
            "--config", str(self.play.config_path)])
        code, report = self.play.cli("recover")
        self.assertEqual((code, report["llm"]), (0, "restored"), report)
        self.assertEqual(json.loads(self.play.config_path.read_text())["active_profile"], "small")
        self.assert_clean()


class RecoverTests(ServiceCase):
    def test_recover_restores_without_running_jobs(self) -> None:
        job = self.play.enqueue(seconds=[600, 0.1])
        self.kill_run_when("the workflow", lambda: "workflow started" in self.play.events())
        code, report = self.play.cli("recover")
        self.assertEqual((code, report["llm"], report["jobs"]), (0, "restored", []), report)
        self.assertEqual(report["recovered_jobs"], [{"id": job, "status": "queued"}])
        self.assertIn("workflow interrupted", self.play.events())
        self.assert_clean()

    def test_job_that_keeps_killing_the_arbiter_is_given_up(self) -> None:
        self.play.enqueue(seconds=600)
        for attempt in (1, 2):
            self.kill_run_when("the workflow", lambda n=attempt: self.play.events().count(
                "workflow started") == n)
        code, report = self.play.cli("run")
        self.assertEqual([job["status"] for job in report["recovered_jobs"]], ["failed"])
        self.assertEqual(code, 0, report)
        self.assert_clean()


class RunTests(ServiceCase):
    def test_sigterm_and_a_closed_terminal_restore_before_exit(self) -> None:
        self.play.enqueue(seconds=600)
        for count, number in enumerate((signal.SIGTERM, signal.SIGHUP), start=1):
            run = subprocess.Popen(
                self.play.command("run"), stdout=subprocess.DEVNULL,
                # As in a terminal, even if the tests themselves run under nohup.
                preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))
            self.addCleanup(run.kill)
            wait_for("the workflow", lambda n=count: self.play.events().count(
                "workflow started") == n)
            run.send_signal(number)
            self.assertEqual(run.wait(timeout=demo.WAIT_SEC), 128 + number)
            self.assertEqual(self.play.events().count("workflow interrupted"), count)
            self.assert_clean()

    def test_job_that_can_never_fit_does_not_stop_the_model_server(self) -> None:
        self.play.enqueue(seconds=0, need_gb=50)
        self.play.enqueue(seconds=0, need_gb=0.1)
        code, report = self.play.cli("run")
        self.assertEqual(code, 1)
        self.assertEqual([job["status"] for job in report["jobs"]], ["failed", "done"])
        self.assertEqual(report["llm"], "untouched")
        self.assertNotIn("llm stopped", self.play.events())

    def test_failed_workflow_is_reported_as_failed(self) -> None:
        self.play.enqueue(seconds=0, fail=True)
        code, report = self.play.cli("run")
        self.assertEqual((code, report["jobs"][0]["status"], report["llm"]),
                         (1, "failed", "restored"), report)
        self.assert_clean()

    def test_lock_held_by_someone_else(self) -> None:
        self.play.enqueue(seconds=0)
        with SwitchLockCoordinator(self.state / "model_switch.lock"):
            code, report = self.play.cli("run")
        self.assertEqual((code, report["busy"]), (5, True))
        self.assertNotIn("llm stopped", self.play.events())


class BusyModelServerTests(ServiceCase):
    def configure(self, config: dict) -> None:
        del config["llm"]["slots_url"]  # so nobody can tell whether it is idle

    def test_not_stopped_when_idleness_is_unknown(self) -> None:
        self.play.enqueue(seconds=0)
        code, report = self.play.cli("run")
        self.assertEqual((code, report["jobs"][0]["status"]), (1, "queued"), report)
        self.assertIn("LLM_STATE_UNKNOWN", report["reason"])
        self.assertNotIn("llm stopped", self.play.events())
        self.assert_clean()


class TightMemoryTests(ServiceCase):
    need_gb, why = 1.5, "might not fit again"

    def configure(self, config: dict) -> None:
        config["memory"].update(hard_cap_gb=3.05, soft_target_gb=3.05)

    def test_model_server_is_not_stopped_in_vain(self) -> None:
        self.play.enqueue(seconds=0, need_gb=self.need_gb)
        code, report = self.play.cli("run")
        self.assertEqual((code, report["jobs"][0]["status"]), (1, "queued"), report)
        self.assertIn(self.why, report["reason"])
        self.assertNotIn("llm stopped", self.play.events())


class UselessStopTests(TightMemoryTests):
    # Even with the 2 GB of the model server back, 1 GB is in use.
    need_gb, why = 2.5, "would free only about 2 GB"


class NotRestoredTests(ServiceCase):
    def configure(self, config: dict) -> None:
        config["memory"]["settle_sec"] = 5

    def test_reported_and_repaired_later_if_the_model_no_longer_fits(self) -> None:
        self.play.enqueue(seconds=600)
        run = subprocess.Popen(self.play.command("run"), stdout=subprocess.PIPE)
        self.addCleanup(run.stdout.close)
        wait_for("the workflow", lambda: "workflow started" in self.play.events())
        other = self.play.dir / "other_gb"
        other.write_text("1.5")
        job = json.loads(self.play.memory_path.read_text())["sample_seq"]
        wait_for("new memory data", lambda: json.loads(
            self.play.memory_path.read_text())["sample_seq"] > job + 1)
        _, state = self.play.cli("status")
        self.assertTrue(state["llm_restart_owed"] and not state["needs_recovery"], state)
        call(self.play.comfy_port, "/interrupt", {})  # the workflow fails
        report = json.loads(run.communicate(timeout=demo.WAIT_SEC)[0])
        self.assertEqual((run.returncode, report["llm"]), (1, "not_restored"), report)
        self.assertIn("does not fit", report["llm_reason"])
        self.assertTrue(self.play.cli("status")[1]["needs_recovery"])
        self.assertEqual(self.play.cli("recover")[0], 1)
        other.unlink()
        code, report = self.play.cli("recover")
        self.assertEqual((code, report["llm"]), (0, "restored"), report)
        self.assert_clean()


class WatchdogRestartTest(ServiceCase):
    def test_restarts_a_dead_server(self) -> None:
        command = [sys.executable, "-m", "apple_silicon_media_arbiter.watchdog", "--once",
                   "--config", str(self.play.config_path)]

        def once() -> dict:
            return json.loads(subprocess.run(command, capture_output=True,
                                             timeout=2 * demo.WAIT_SEC).stdout)
        self.assertEqual(once(), {"healthy": True})
        subprocess.run(self.play.config["llm"]["stop"], check=True)
        # Until the process is gone its port is still open, and a probe that is cut off
        # there does not count as "nothing is listening".
        self.play.server.wait(timeout=demo.WAIT_SEC)
        self.assertEqual(once(), {"healthy": True, "restarted": True})
        self.assert_clean()


class DemoTest(unittest.TestCase):
    def test_demo(self) -> None:
        done = subprocess.run([sys.executable, demo.__file__], capture_output=True,
                              timeout=4 * demo.WAIT_SEC)
        self.assertEqual(done.returncode, 0, done.stdout.decode() + done.stderr.decode())

    def test_nothing_keeps_running_if_a_service_does_not_come_up(self) -> None:
        with tempfile.TemporaryDirectory() as directory, patch.object(demo, "WAIT_SEC", 0.5):
            play = Playground(Path(directory))
            play.config["llm"]["start"] = ["/bin/sleep", "600"]
            with self.assertRaises(SystemExit):
                play.__enter__()
        for process in (play.server, *play.helpers):
            self.addCleanup(process.kill)
        self.assertEqual([process.wait(timeout=demo.WAIT_SEC)
                          for process in (play.server, *play.helpers)], [-signal.SIGKILL] * 3)


if __name__ == "__main__":
    unittest.main()
