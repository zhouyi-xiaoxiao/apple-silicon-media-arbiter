"""Lock, job store, ComfyUI client, watchdog and profile switcher."""
from __future__ import annotations

import contextlib
import itertools
import json
import os
import signal
import socketserver
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from apple_silicon_media_arbiter import comfy_watchdog, services, switcher, watchdog
from apple_silicon_media_arbiter.arbiter import status
from apple_silicon_media_arbiter.comfy_watchdog import (ComfyWorkflowRunner, WorkflowCancelled,
                                                        WorkflowFailed)
from apple_silicon_media_arbiter.config import (ArbiterConfig, ComfyConfig, ConfigError,
                                                LLMConfig)
from apple_silicon_media_arbiter.lockfile import (SwitchLockCoordinator, lock_is_held,
                                                  read_marker)
from apple_silicon_media_arbiter.memory import MemoryLimits, MemorySnapshot
from apple_silicon_media_arbiter.runner import JobRunner
from apple_silicon_media_arbiter.store import SQLiteJobStore
from apple_silicon_media_arbiter.switcher import ProfileSwitcher
from apple_silicon_media_arbiter.watchdog import LLMWatchdog


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.dir = Path(holder.name)


# Not admitting: the governor's and the kernel's high levels, a new one, and none.
HIGH_PRESSURE = ("ORANGE_PAUSE", "CRITICAL", "PURPLE", "UNKNOWN")


class PlentyOfMemory:
    seq = 0

    def __init__(self, pressure: str = "GREEN", age_sec: float = 0) -> None:
        self.pressure, self.age_sec = pressure, age_sec

    def read(self) -> MemorySnapshot:
        self.seq += 1
        return MemorySnapshot(time.time() - self.age_sec, self.seq, 10, 0, 0, self.pressure,
                              True, True, "x")


@contextlib.contextmanager
def server_that_answers(raw: bytes):
    class Handler(socketserver.BaseRequestHandler):
        def handle(self) -> None:
            self.request.recv(65536)
            self.request.sendall(raw)
    with socketserver.TCPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_address[1]}/health"
        finally:
            server.shutdown()


class LockTests(TempCase):
    def lock(self, **options) -> SwitchLockCoordinator:
        return SwitchLockCoordinator(self.dir / "lock", retry_sec=0, **options)

    def test_excludes_until_released_or_killed(self) -> None:
        code = ("import sys,time;from pathlib import Path;"
                "from apple_silicon_media_arbiter.lockfile import SwitchLockCoordinator as L;"
                "L(Path(sys.argv[1])).acquire();print('held',flush=True);time.sleep(600)")
        holder = subprocess.Popen([sys.executable, "-c", code, str(self.dir / "lock")],
                                  stdout=subprocess.PIPE)
        self.assertEqual(holder.stdout.readline(), b"held\n")
        self.assertTrue(lock_is_held(self.dir / "lock"))
        with self.assertRaises(TimeoutError):
            self.lock().acquire()
        os.kill(holder.pid, signal.SIGKILL)
        # Not waited for yet: a zombie still has a live-looking process id.
        deadline = time.monotonic() + 30
        while lock_is_held(self.dir / "lock") and time.monotonic() < deadline:
            time.sleep(0.01)
        self.lock().acquire().release()
        holder.wait()
        holder.stdout.close()

    def test_foreign_marker_without_flock_is_respected_while_fresh(self) -> None:
        marker = {"owner_pid": os.getppid(), "state": "switching", "heartbeat_at": time.time()}
        (self.dir / "lock").write_text(json.dumps(marker))
        with self.assertRaises(RuntimeError):
            self.lock().acquire()
        self.assertFalse(lock_is_held(self.dir / "lock"))
        marker["heartbeat_at"] -= 61
        (self.dir / "lock").write_text(json.dumps(marker))
        self.lock().acquire().release()

    def test_malformed_markers_do_not_block(self) -> None:
        for content in ("", "[]", "{", "null", '{"owner_pid": "x"}', "\xff"):
            (self.dir / "lock").write_text(content, encoding="latin-1")
            with self.subTest(content):
                self.lock().acquire().release()

    def test_marker_is_never_seen_half_written(self) -> None:
        with self.lock(heartbeat_sec=0.001) as lock:
            for state in ("stopping", "a much longer state than before", "ok") * 100:
                lock.set_state(state)
                self.assertIsNotNone(read_marker(self.dir / "lock"))
        self.assertEqual(read_marker(self.dir / "lock")["state"], "released")

    def test_heartbeat_continues_while_stopping(self) -> None:
        with self.lock(heartbeat_sec=0.01) as lock:
            lock.set_state("stopping")
            before = read_marker(self.dir / "lock")["heartbeat_at"]
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if read_marker(self.dir / "lock")["heartbeat_at"] > before:
                    return
                time.sleep(0.01)
            self.fail("no heartbeat")


class StoreTests(TempCase):
    def test_opens_a_database_from_0_1_0(self) -> None:
        old = sqlite3.connect(str(self.dir / "jobs.db"))
        old.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, kind TEXT NOT NULL, model TEXT NOT "
                    "NULL, client TEXT NOT NULL, dedupe_key TEXT NOT NULL, status TEXT NOT NULL, "
                    "progress REAL NOT NULL DEFAULT 0, eta_sec REAL, params_json TEXT NOT NULL, "
                    "artifacts_json TEXT NOT NULL DEFAULT '[]', text_out TEXT NOT NULL DEFAULT '',"
                    "error_json TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)")
        old.execute("INSERT INTO jobs(id,kind,model,client,dedupe_key,status,params_json,"
                    "created_at,updated_at) VALUES('a','image','m','c','k','queued','{}',1,1)")
        old.commit()
        old.close()
        store = SQLiteJobStore(self.dir / "jobs.db")
        self.addCleanup(store.close)
        self.assertEqual(store.next_queued()["attempts"], 1)

    def test_cancel_applies_only_to_unfinished_jobs(self) -> None:
        store = SQLiteJobStore(self.dir / "jobs.db")
        self.addCleanup(store.close)
        job = store.enqueue("image", "m", "c", "k", {})["id"]
        store.update(job, status="done")
        self.assertFalse(store.cancel(job))
        self.assertEqual(store.get(job)["status"], "done")


class ComfyClientTests(unittest.TestCase):
    def run_with(self, answers):
        def fake(url, method="GET", payload=None, timeout=10.0):
            if url.endswith("/prompt"):
                return {"prompt_id": "p"}
            return answers["history" if "/history/" in url else "queue"]
        with patch.object(comfy_watchdog, "http_json", side_effect=fake), \
                patch.object(comfy_watchdog.time, "sleep"):
            return ComfyWorkflowRunner("http://127.0.0.1:9", None).run({"1": {}})

    def test_error_status_is_a_failure(self) -> None:
        with self.assertRaises(WorkflowFailed):
            self.run_with({"queue": {}, "history": {
                "p": {"outputs": {}, "status": {"status_str": "error"}}}})

    def test_prompt_lost_in_a_comfyui_restart_is_a_failure(self) -> None:
        with self.assertRaises(WorkflowFailed):
            self.run_with({"history": {}, "queue": {"queue_running": [], "queue_pending": []}})

    def test_workflow_is_followed_even_if_the_answer_to_its_submission_is_lost(self) -> None:
        for loss in (TimeoutError(), ConnectionResetError(), ValueError("not JSON")):
            sent = []

            def fake(url, method="GET", payload=None, timeout=10.0):
                if url.endswith("/prompt"):
                    sent.append(payload["prompt_id"])
                    raise loss
                if "/history/" in url:
                    return {sent[0]: {"outputs": {"1": {}}}} if url.endswith(sent[0]) else {}
                return {"queue_running": [], "queue_pending": []}
            with self.subTest(loss), patch.object(comfy_watchdog, "http_json", side_effect=fake):
                item = ComfyWorkflowRunner("http://127.0.0.1:9", None).run({"1": {}})
                self.assertEqual(item, {"outputs": {"1": {}}})

    def test_workflow_that_was_not_accepted_is_an_error_at_once(self) -> None:
        for error in (urllib.error.HTTPError("http://x", 400, "invalid prompt", {}, None),
                      urllib.error.URLError(ConnectionRefusedError())):
            with patch.object(comfy_watchdog, "http_json", side_effect=error) as http, \
                    self.assertRaises(type(error)):
                ComfyWorkflowRunner("http://127.0.0.1:9", None).run({"1": {}})
            self.assertEqual(http.call_count, 1)

    def test_job_cancelled_before_its_submission_is_not_submitted(self) -> None:
        with patch.object(comfy_watchdog, "http_json") as http, \
                self.assertRaises(WorkflowCancelled):
            ComfyWorkflowRunner("http://127.0.0.1:9", None).run({"1": {}}, cancelled=lambda: True)
        http.assert_not_called()

    def test_cancel_leaves_other_prompts_alone(self) -> None:
        posted = []

        def fake(url, method="GET", payload=None, timeout=10.0):
            if method == "POST":
                posted.append(url.rsplit("/", 1)[1])
            return {"queue_running": [[0, "someone-else"]], "queue_pending": []}
        with patch.object(comfy_watchdog, "http_json", side_effect=fake):
            ComfyWorkflowRunner("http://127.0.0.1:9", None).cancel_prompt("mine")
        self.assertEqual(posted, ["queue"])


class ComfyReachableTests(unittest.TestCase):
    def reachable(self, *answers) -> bool:
        with patch.object(services, "http_json", side_effect=answers), \
                patch.object(services.time, "sleep"):
            return services.ComfyService(ComfyConfig("http://127.0.0.1:9")).reachable()

    def test_silence_is_retried_but_a_refused_connection_is_not(self) -> None:
        self.assertTrue(self.reachable(TimeoutError(), ConnectionResetError(), {}))
        self.assertFalse(self.reachable(TimeoutError(), TimeoutError(), TimeoutError()))
        self.assertFalse(self.reachable(urllib.error.URLError(ConnectionRefusedError()), {}))


class JobTests(TempCase):
    """JobRunner against a ComfyUI that stops answering some or all requests."""

    def setUp(self) -> None:
        super().setUp()
        self.running, self.interrupted, self.history = [], [], {}
        self.unanswered: tuple = ()  # requests that fail, by a part of their URL
        self.errors = iter(())  # what they fail with, before it is always a timeout
        self.config = ArbiterConfig(self.dir / "c.json", self.dir, MemoryLimits(60, 64, 1),
                                    settle_sec=0.2, comfy=ComfyConfig("http://127.0.0.1:9"))
        self.store = SQLiteJobStore(self.dir / "jobs.db")
        self.addCleanup(self.store.close)
        self.job = self.enqueue(need_gb=1)
        self.memory = PlentyOfMemory()
        for target, name, new in (
                (ArbiterConfig, "monitor", lambda _: self.memory),
                (comfy_watchdog, "http_json", self.comfyui), (services, "http_json", self.comfyui),
                (comfy_watchdog.time, "sleep", lambda _: None)):
            patcher = patch.object(target, name, new)
            patcher.start()
            self.addCleanup(patcher.stop)

    def enqueue(self, need_gb: float) -> str:
        return self.store.enqueue("image", "m", "c", str(need_gb), {
            "workflow": {"1": {}}, "need_gb": need_gb})["id"]

    def comfyui(self, url, method="GET", payload=None, timeout=10.0):
        if self.running and any(part in url for part in self.unanswered):
            raise next(self.errors, TimeoutError())
        if url.endswith("/prompt"):
            self.running.append(payload["prompt_id"])
            return {"prompt_id": payload["prompt_id"]}
        if url.endswith("/interrupt"):
            self.interrupted.append(payload["prompt_id"])
            self.running.remove(payload["prompt_id"])
        if "/history/" in url:
            return self.history
        return {"queue_running": [[0, prompt] for prompt in self.running], "queue_pending": []}

    def test_job_that_is_given_up_does_not_keep_running_in_comfyui(self) -> None:
        self.unanswered = ("/history/",)
        report = JobRunner(self.config, self.store).run()
        self.assertEqual([entry["status"] for entry in report["jobs"]], ["failed"], report)
        self.assertEqual((self.running, self.interrupted),
                         ([], [self.store.get(self.job)["prompt_id"]]))

    def test_job_of_a_silent_comfyui_is_neither_forgotten_nor_run_twice(self) -> None:
        self.unanswered = ("http",)
        report = JobRunner(self.config, self.store).run()
        self.assertIn("stopped answering", report["reason"])
        self.assertTrue(status(self.config)["needs_recovery"])
        self.unanswered = ()
        self.history = {self.running[0]: {"outputs": {}, "status": {"status_str": "success"}}}
        self.assertEqual(JobRunner(self.config, self.store).recover()["recovered_jobs"],
                         [{"id": self.job, "status": "done"}])
        self.assertFalse(status(self.config)["needs_recovery"])
        self.assertEqual(JobRunner(self.config, self.store).run()["jobs"], [])

    def test_job_is_queued_again_if_comfyui_is_gone_too_as_after_a_reboot(self) -> None:
        self.unanswered = ("http",)
        JobRunner(self.config, self.store).run()
        self.errors = itertools.repeat(ConnectionRefusedError())
        report = JobRunner(self.config, self.store).recover()
        self.assertEqual((report["ok"], report["recovered_jobs"]),
                         (True, [{"id": self.job, "status": "queued"}]))

    def test_interrupted_job_is_not_forgotten_while_comfyui_is_silent(self) -> None:
        self.unanswered, self.errors = ("http",), iter([KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            JobRunner(self.config, self.store).run()
        job = self.store.get(self.job)
        self.assertEqual((job["status"], job["prompt_id"]), ("running", self.running[0]))

    def test_job_that_cannot_be_read_does_not_block_the_queue(self) -> None:
        self.store.cancel(self.job)
        workflow = {"1": {}}
        bad = ({}, [], {"workflow": workflow}, {"workflow": [], "need_gb": 1},
               {"workflow": workflow, "need_gb": -1}, {"workflow": workflow, "need_gb": "much"})
        for params in bad:  # through the Python class, or by another version
            self.store.enqueue("image", "m", "c", repr(params), params)
        report = JobRunner(self.config, self.store).run()
        self.assertEqual([entry["status"] for entry in report["jobs"]], ["failed"] * len(bad))

    def test_reason_leaves_out_a_model_server_that_may_not_be_stopped(self) -> None:
        self.store.cancel(self.job)
        self.enqueue(need_gb=55)
        self.config.llm = LLMConfig("http://127.0.0.1:9/health", yield_policy="none")
        reason = JobRunner(self.config, self.store).run()["reason"]
        self.assertIn("does not fit", reason)
        self.assertNotIn("model server", reason)

    def model_server(self) -> Path:
        """Configure one that is stopped even if busy. The file shows that it was."""
        stopped = self.dir / "stopped"
        self.config.llm = LLMConfig("http://127.0.0.1:9/health", start=["/usr/bin/true"],
                                    stop=["/usr/bin/touch", str(stopped)], memory_gb=1,
                                    yield_policy="force", stop_timeout_sec=0.1,
                                    start_timeout_sec=0.5)
        return stopped

    def test_model_server_is_not_stopped_while_pressure_would_keep_it_from_starting(self) -> None:
        stopped = self.model_server()
        for pressure in HIGH_PRESSURE:
            with self.subTest(pressure):
                self.memory = PlentyOfMemory(pressure)
                report = JobRunner(self.config, self.store).run()
                self.assertEqual(report["jobs"][0]["status"], "queued", report)
                self.assertIn(f"memory pressure is {pressure}", report["reason"])
                self.assertFalse(stopped.exists() or (self.dir / "yield.json").exists())

    def test_recovery_leaves_a_server_alone_that_it_could_not_start_again(self) -> None:
        stopped, owed = self.model_server(), self.dir / "yield.json"
        self.unanswered, self.errors = ("http",), iter([KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):  # leaves a workflow in ComfyUI
            JobRunner(self.config, self.store).run()
        self.unanswered = ()

        def loading(url, *args, **options):
            if url.endswith("/health"):
                raise urllib.error.HTTPError(url, 503, "loading", {}, None)
            return self.comfyui(url, *args, **options)
        for state, answer in (("restoring", loading), ("stopping", loading),
                              ("stopping", self.comfyui)):
            for pressure in HIGH_PRESSURE:
                with self.subTest(state, pressure=pressure, loading=answer is loading), \
                        patch.object(services, "http_json", answer):
                    owed.write_text(json.dumps({"state": state}))
                    self.memory = PlentyOfMemory(pressure)
                    report = JobRunner(self.config, self.store).recover()
                    self.assertEqual((report["ok"], report["llm"]), (False, "not_restored"))
                    self.assertIn(f"memory pressure is {pressure}", report["llm_reason"])
                    self.assertFalse(stopped.exists())
                    self.assertTrue(owed.exists())
                    self.assertEqual(self.running, [], "the workflow was not cancelled")
        self.memory = PlentyOfMemory()
        owed.write_text(json.dumps({"state": "restoring"}))
        self.assertTrue(JobRunner(self.config, self.store).recover()["ok"])
        self.assertFalse(owed.exists())

    def test_model_server_is_not_stopped_because_of_old_memory_data(self) -> None:
        stopped = self.model_server()
        self.memory = PlentyOfMemory(age_sec=5)
        report = JobRunner(self.config, self.store).run()
        self.assertEqual(report["jobs"][0]["status"], "queued", report)
        self.assertIn("no memory data newer", report["reason"])
        self.assertFalse(stopped.exists())

    def test_waits_for_a_lock_that_is_released_a_moment_later(self) -> None:
        # A command that was being started when its arbiter was killed can hold the
        # lock until it has replaced the process image.
        lock = SwitchLockCoordinator(self.dir / "model_switch.lock").acquire()
        timer = threading.Timer(2, lock.release)
        timer.start()
        self.addCleanup(timer.join)
        report = JobRunner(self.config, self.store).recover()
        self.assertTrue(report["ok"], report)

    def test_memory_data_from_before_the_run_does_not_admit(self) -> None:
        self.memory = PlentyOfMemory(age_sec=5)
        with patch.object(ComfyWorkflowRunner, "run", lambda *a, **k: {"outputs": {}}):
            report = JobRunner(self.config, self.store).run()
        self.assertEqual(report["jobs"][0]["status"], "queued", report)

    def test_job_waits_until_the_model_server_has_loaded(self) -> None:
        self.model_server()
        answers = []
        loading = urllib.error.HTTPError("http://x", 503, "loading", {}, None)

        def health(url, *args, **options):
            if not url.endswith("/health"):
                return self.comfyui(url, *args, **options)
            answers.append(url)
            if len(answers) < 4:
                raise loading
            return {"status": "ok"}
        with patch.object(services, "http_json", health), \
                patch.object(ComfyWorkflowRunner, "run", lambda *a, **k: {"outputs": {}}):
            report = JobRunner(self.config, self.store).run()
            self.assertEqual(report["jobs"][0]["status"], "done", report)
            self.assertEqual(len(answers), 4)
            answers.clear()
            self.enqueue(need_gb=2)
            self.config.llm.start_timeout_sec = 0
            report = JobRunner(self.config, self.store).run()
        self.assertEqual(report["jobs"][0]["status"], "queued", report)
        self.assertIn("still loading", report["reason"])

    def test_status_knows_about_a_cancel_that_was_not_carried_out(self) -> None:
        self.unanswered, self.errors = ("http",), iter([KeyboardInterrupt()])
        with self.assertRaises(KeyboardInterrupt):
            JobRunner(self.config, self.store).run()
        self.store.cancel(self.job)
        self.assertTrue(status(self.config)["needs_recovery"])
        self.unanswered = ()
        JobRunner(self.config, self.store).recover()
        self.assertEqual(self.running, [])
        self.assertFalse(status(self.config)["needs_recovery"])

    def test_nothing_is_left_to_do_after_a_cancel_that_came_too_late(self) -> None:
        def run(client, *args, **options):
            client.on_submit("p")
            self.store.cancel(self.job)
            return {"outputs": {}}
        with patch.object(ComfyWorkflowRunner, "run", run):
            JobRunner(self.config, self.store).run()
        self.assertEqual(self.store.get(self.job)["status"], "cancelled")
        self.assertFalse(status(self.config)["needs_recovery"])


class SharedLockTests(TempCase):
    def test_state_directory_from_the_environment_has_to_be_absolute(self) -> None:
        for name in ("state", "./state"):
            with self.subTest(name), self.assertRaises(ConfigError):
                ArbiterConfig.load(env={"ASMA_STATE_DIR": name})

    def test_all_tools_follow_asma_config(self) -> None:
        path = self.dir / "elsewhere.json"
        path.write_text(json.dumps({"state_dir": str(self.dir / "state")}))
        with patch.dict(os.environ, {"ASMA_CONFIG": str(path)}):
            os.environ.pop("ASMA_STATE_DIR", None)
            self.assertEqual(ArbiterConfig.load().state_dir, self.dir / "state")
            self.assertEqual(LLMWatchdog().state_dir, self.dir / "state")

    def test_relative_paths_in_the_file_do_not_depend_on_the_current_directory(self) -> None:
        path = self.dir / "config.json"
        path.write_text(json.dumps({"state_dir": "state", "memory": {"json_path": "m.json"}}))
        config = ArbiterConfig.load(path, env={})
        self.assertEqual(config.state_dir, self.dir / "state")
        self.assertEqual(config.monitor().governor_path, self.dir / "m.json")
        path.write_text(json.dumps({"memory": {"json_path": "direct"}}))
        self.assertIsNone(ArbiterConfig.load(path, env={}).monitor().governor_path)


class HealthTests(TempCase):
    def test_model_server_and_watchdog_read_an_answer_the_same_way(self) -> None:
        for code, body, status in (
                (200, '{"status": "ok"}', "ok"), (200, "", "ok"), (200, "OK", "ok"),
                (200, '{"status": "no slot available"}', "ok"), (503, "", "loading"),
                (200, '{"status": "loading model"}', "loading"),
                (200, '{"status": "error"}', "unknown"), (500, "", "unknown"),
                (200, "cut off", "unknown"), (0, "", "unknown")):
            length = 1000 if body == "cut off" else len(body)
            raw = f"HTTP/1.1 {code} X\r\nContent-Length: {length}\r\n\r\n{body}".encode()
            with self.subTest(code=code, body=body), \
                    server_that_answers(raw if code else b"garbage\r\n") as url:
                service = services.LLMService(LLMConfig(url), self.dir / "llm.log")
                self.assertEqual(service.health()["status"], status)
                probe = LLMWatchdog(self.dir / "none.json").probe(url)
                self.assertEqual((probe["healthy"], probe.get("loading", False)),
                                 (status == "ok", status == "loading"))


class WatchdogTests(TempCase):
    def watchdog(self, configured: bool = True, **llm) -> LLMWatchdog:
        path = self.dir / "config.json"
        path.write_text(json.dumps({"memory": {"json_path": str(self.dir / "missing.json")}, "llm": {
            "health_url": "http://127.0.0.1:9/health", "start": ["/usr/bin/true"],
            "stop": ["/usr/bin/true"], "memory_gb": 1, **llm}} if configured else {}))
        return LLMWatchdog(path)

    def once(self, dog: LLMWatchdog, error: Exception):
        with patch.object(watchdog, "http_json", side_effect=error), \
                patch.object(dog, "_restart", side_effect=lambda r: {**r, "restarted": True}):
            return dog.run_once()

    def test_does_not_claim_a_restart_it_cannot_do(self) -> None:
        result = self.once(self.watchdog(False), ConnectionRefusedError())
        self.assertFalse(result["restarted"])

    def test_refused_connection_restarts_at_once_but_silence_needs_three(self) -> None:
        self.assertTrue(self.once(self.watchdog(), ConnectionRefusedError())["restarted"])
        dog = self.watchdog()
        dog.state["consecutive_fails"] = 0
        self.assertEqual([self.once(dog, TimeoutError())["restarted"] for _ in range(3)],
                         [False, False, True])

    def test_error_status_is_a_failed_probe_not_a_reason_to_restart_at_once(self) -> None:
        dog = self.watchdog()
        with patch.object(watchdog, "http_json", return_value={"status": "error"}), \
                patch.object(dog, "_restart", side_effect=lambda r: {**r, "restarted": True}):
            self.assertEqual([dog.run_once()["restarted"] for _ in range(3)],
                             [False, False, True])

    def test_after_six_restarts_in_an_hour_one_every_quarter_of_an_hour(self) -> None:
        dog, now, restarts = self.watchdog(), [1e9], []
        with patch.object(watchdog.time, "time", lambda: now[0]), patch.object(dog, "_save"):
            for minute in range(180):
                if dog.restart_allowed():
                    restarts.append(minute)
                now[0] += 60
        self.assertEqual(restarts, [0, 1, 2, 3, 4, 5, *range(21, 180, 15)])

    def test_loading_may_take_as_long_as_the_configured_start(self) -> None:
        for timeout, loading in ((900, True), (300, None)):
            dog = self.watchdog(start_timeout_sec=timeout)
            dog.state["loading_since"] = time.time() - 400
            with patch.object(watchdog, "http_json", return_value={"status": "loading"}):
                self.assertEqual(dog.probe().get("loading"), loading)

    def test_server_that_could_not_be_started_again_is_not_stopped(self) -> None:
        stopped = self.dir / "stopped"
        with server_that_answers(b"HTTP/1.1 500 X\r\nContent-Length: 0\r\n\r\n") as url:
            dog = self.watchdog(health_url=url, stop=["/usr/bin/touch", str(stopped)])
            results = [dog.run_once() for _ in range(3)]
        self.assertIn("no fresh, valid memory data", results[-1]["restart_skipped"])
        self.assertFalse(stopped.exists() or (self.dir / "yield.json").exists())

    def test_damaged_state_file_is_ignored(self) -> None:
        for content in ("[]", "null", "{", "[" * 200_000):
            (self.dir / "watchdog_state.json").write_text(content)
            with self.subTest(content[:9]):
                self.assertFalse(self.once(self.watchdog(False), TimeoutError())["healthy"])

    def test_exit_code_says_whether_the_server_is_healthy(self) -> None:
        self.watchdog()
        for answer, code in (({"status": "ok"}, 0), ({"status": "loading"}, 1)):
            with patch.object(watchdog, "http_json", return_value=answer), \
                    contextlib.redirect_stdout(None):
                self.assertEqual(watchdog.main(["--config", str(self.dir / "config.json")]), code)

    def test_http_503_means_loading(self) -> None:
        error = urllib.error.HTTPError("http://x", 503, "loading", {}, None)
        self.assertTrue(self.once(self.watchdog(), error).get("loading"))

    def test_stays_out_of_the_way_while_the_lock_is_held(self) -> None:
        dog = self.watchdog()
        with SwitchLockCoordinator(dog.switch_lock, reason="media_run") as lock:
            lock.started_at -= 3 * 3600  # a long video
            lock.set_state("active")
            self.assertEqual(self.once(dog, ConnectionRefusedError()),
                             {"healthy": False, "state": "yielded"})


class SwitcherTests(TempCase):
    def setUp(self) -> None:
        super().setUp()
        self.path = self.dir / "config.json"
        self.config = {"state_dir": str(self.dir), "profiles": {
            "b": {"memory_gb": 1}, "a": {"memory_gb": 1}, "huge": {"memory_gb": 90},
            "large": {"memory_gb": 55}, "broken": {"memory_gb": 1}},
            "memory": {"settle_sec": 0.5}, "active_profile": "a"}
        self.path.write_text(json.dumps(self.config))
        self.running = "a"
        self.stops = 0

    def switcher(self, monitor=None) -> ProfileSwitcher:
        def start(profile) -> None:
            name = json.loads(self.path.read_text())["active_profile"]
            self.running = None if name == "broken" else name

        def stop() -> None:
            self.running = None
            self.stops += 1

        def health():
            if self.running:
                return {"healthy": True, "status": "ok"}
            return {"healthy": False, "status": "failed"}
        return ProfileSwitcher(self.path, health=health, start=start, stop=stop,
                               monitor=monitor or PlentyOfMemory(),
                               limits=MemoryLimits(60, 64, 1), retry_sec=0)

    def test_switches(self) -> None:
        self.assertEqual(self.switcher().use("b")["state"], "verified")
        self.assertEqual(self.running, "b")
        self.assertFalse((self.dir / "yield.json").exists())

    def test_rolls_back(self) -> None:
        for target in ("large", "broken"):
            with self.subTest(target):
                self.assertEqual(self.switcher().use(target)["state"], "rolled_back")
                self.assertEqual(self.running, "a")
                self.assertEqual(self.switcher().list_profiles()["active_profile"], "a")

    def test_running_model_is_not_stopped_for_one_that_cannot_start(self) -> None:
        unreadable = MemorySnapshot(0, 0, float("inf"), 0, 0, "UNKNOWN", False, False, "x", "gone")
        before = self.path.read_text()
        for target, monitor, why in (
                ("huge", None, "can never fit"),
                ("b", SimpleNamespace(read=lambda: unreadable), "gone"),
                *(("b", PlentyOfMemory(level), f"pressure is {level}") for level in HIGH_PRESSURE)):
            with self.subTest(target):
                result = self.switcher(monitor).use(target)
                self.assertEqual((result["ok"], result["code"]), (False, "refused"))
                self.assertIn(why, result["error"])
        self.config["profiles"]["typo"] = {"memory_gb": 1, "start": "llama-server -m x"}
        self.path.write_text(json.dumps(self.config))
        with self.assertRaises(ConfigError):
            self.switcher().use("typo")
        self.assertEqual((self.running, self.stops), ("a", 0))
        self.assertEqual(json.loads(self.path.read_text())["active_profile"],
                         json.loads(before)["active_profile"])

    def test_nothing_is_stopped_or_owed_if_the_choice_cannot_be_saved(self) -> None:
        for owed in (False, True):
            if owed:  # by somebody who was killed earlier
                (self.dir / "yield.json").write_text("{}")
            with self.subTest(owed=owed), self.assertRaises(PermissionError), patch.object(
                    switcher, "atomic_write_json", side_effect=PermissionError("read-only")):
                self.switcher().use("b")
            self.assertEqual((self.running, self.stops), ("a", 0))
            self.assertEqual((self.dir / "yield.json").exists(), owed)

    def test_switch_that_had_to_wait_goes_by_the_file_as_it_is_afterwards(self) -> None:
        acquire = SwitchLockCoordinator.acquire

        def after_another_switch(lock, state="switching"):
            self.path.write_text(json.dumps({**self.config, "active_profile": "b"}))
            self.running = "b"
            return acquire(lock, state)
        with patch.object(SwitchLockCoordinator, "acquire", after_another_switch):
            self.assertEqual(self.switcher().use("broken")["state"], "rolled_back")
        self.assertEqual(self.running, "b")
        self.assertEqual(self.switcher().list_profiles()["active_profile"], "b")

    def test_config_file_keeps_its_layout_and_its_place(self) -> None:
        real = self.dir / "dotfiles.json"
        real.write_text(json.dumps(self.config))
        real.chmod(0o644)
        self.path.unlink()
        self.path.symlink_to(real)
        self.assertTrue(self.switcher().use("b")["ok"])
        self.assertTrue(self.path.is_symlink())
        self.assertEqual(real.stat().st_mode & 0o777, 0o644)
        expected = {**self.config, "active_profile": "b", "model_name": "b"}
        self.assertEqual(real.read_text(), json.dumps(expected, indent=2) + "\n")

    def test_unconfigured_switch_is_refused(self) -> None:
        before = self.path.read_text()
        self.assertEqual(ProfileSwitcher(self.path).use("b")["code"], "not_configured")
        self.assertEqual(self.path.read_text(), before)

    def test_shares_the_lock_of_the_arbiter(self) -> None:
        with SwitchLockCoordinator(self.dir / "model_switch.lock"):
            self.assertEqual(self.switcher().use("b")["code"], "busy")
        self.assertEqual(self.running, "a")


if __name__ == "__main__":
    unittest.main()
