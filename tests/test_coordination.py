"""Lock, job store, ComfyUI client, watchdog and profile switcher."""
from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from apple_silicon_media_arbiter import comfy_watchdog, services, watchdog
from apple_silicon_media_arbiter.comfy_watchdog import ComfyWorkflowRunner, WorkflowFailed
from apple_silicon_media_arbiter.config import ArbiterConfig, ComfyConfig
from apple_silicon_media_arbiter.lockfile import (SwitchLockCoordinator, lock_is_held,
                                                  read_marker)
from apple_silicon_media_arbiter.memory import MemoryLimits, MemorySnapshot
from apple_silicon_media_arbiter.store import SQLiteJobStore
from apple_silicon_media_arbiter.switcher import ProfileSwitcher
from apple_silicon_media_arbiter.watchdog import LLMWatchdog


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.dir = Path(holder.name)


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


class SharedLockTests(TempCase):
    def test_all_tools_follow_asma_config(self) -> None:
        path = self.dir / "elsewhere.json"
        path.write_text(json.dumps({"state_dir": str(self.dir / "state")}))
        with patch.dict(os.environ, {"ASMA_CONFIG": str(path)}):
            os.environ.pop("ASMA_STATE_DIR", None)
            self.assertEqual(ArbiterConfig.load().state_dir, self.dir / "state")
            self.assertEqual(LLMWatchdog().state_dir, self.dir / "state")


class WatchdogTests(TempCase):
    def watchdog(self, configured: bool = True) -> LLMWatchdog:
        path = self.dir / "config.json"
        path.write_text(json.dumps({"llm": {
            "health_url": "http://127.0.0.1:9/health", "start": ["/usr/bin/true"],
            "stop": ["/usr/bin/true"], "memory_gb": 1}} if configured else {}))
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
        self.path.write_text(json.dumps({"active_profile": "a", "profiles": {
            "a": {"memory_gb": 1}, "b": {"memory_gb": 1}, "huge": {"memory_gb": 90},
            "broken": {"memory_gb": 1}}, "memory": {"settle_sec": 0.5}}))
        self.running = "a"

    def switcher(self) -> ProfileSwitcher:
        class Monitor:
            seq = 0

            def read(self) -> MemorySnapshot:
                self.seq += 1
                return MemorySnapshot(time.time(), self.seq, 10, 0, 0, "GREEN", True, True, "x")

        def start(profile) -> None:
            name = json.loads(self.path.read_text())["active_profile"]
            self.running = None if name == "broken" else name

        def health():
            if self.running:
                return {"healthy": True, "status": "ok"}
            return {"healthy": False, "status": "failed"}
        return ProfileSwitcher(self.path, health=health, start=start, monitor=Monitor(),
                               stop=lambda: setattr(self, "running", None),
                               limits=MemoryLimits(60, 64, 1), retry_sec=0)

    def test_switches(self) -> None:
        self.assertEqual(self.switcher().use("b")["state"], "verified")
        self.assertEqual(self.running, "b")
        self.assertFalse((self.dir / "yield.json").exists())

    def test_rolls_back(self) -> None:
        for target in ("huge", "broken"):
            with self.subTest(target):
                self.assertEqual(self.switcher().use(target)["state"], "rolled_back")
                self.assertEqual(self.running, "a")
                self.assertEqual(self.switcher().list_profiles()["active_profile"], "a")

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
