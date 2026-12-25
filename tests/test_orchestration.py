"""Behavioral unit tests for ComfyUI watchdog, Audio client, Arbiter, and LLM Watchdog."""
from __future__ import annotations

import json
import tempfile
import time
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

from apple_silicon_media_arbiter.arbiter import MediaArbiter
from apple_silicon_media_arbiter.audio_client import AudioBackendClient
from apple_silicon_media_arbiter.comfy_watchdog import ComfyWorkflowRunner
from apple_silicon_media_arbiter.memory import MemoryLimits, MemoryMonitor, MemorySnapshot
from apple_silicon_media_arbiter.watchdog import LLMWatchdog


class ComfyAndAudioTests(unittest.TestCase):
    def test_audio_http_error_does_not_stop_backend(self) -> None:
        stopped = []
        client = AudioBackendClient("http://127.0.0.1:18190", on_timeout=lambda: stopped.append(True))
        err = urllib.error.HTTPError("http://127.0.0.1:18190/v1/audio/speech", 400, "bad", {}, None)
        with patch("apple_silicon_media_arbiter.audio_client.http_json", side_effect=err):
            with self.assertRaises(urllib.error.HTTPError):
                client.synthesize({"text": "hello"})
        self.assertEqual(stopped, [])

    def test_audio_timeout_stops_backend(self) -> None:
        stopped = []
        client = AudioBackendClient("http://127.0.0.1:18190", on_timeout=lambda: stopped.append(True))
        with patch("apple_silicon_media_arbiter.audio_client.http_json", side_effect=TimeoutError("hung")):
            with self.assertRaises(TimeoutError):
                client.synthesize({"text": "hello"})
        self.assertEqual(stopped, [True])

    def test_comfy_inactivity_timeout_interrupts_and_stops(self) -> None:
        stopped = []
        calls = []
        with tempfile.TemporaryDirectory() as d:
            runner = ComfyWorkflowRunner(
                "http://127.0.0.1:18188",
                Path(d),
                stop_comfy=lambda: stopped.append(True),
            )

            def fake_http(url: str, method: str = "GET", payload=None, timeout: float = 10.0):
                calls.append((method, url))
                if url.endswith("/prompt"):
                    return {"prompt_id": "p-1"}
                return {}

            clock = iter([0.0, 10.0, 950.0, 960.0])
            with patch("apple_silicon_media_arbiter.comfy_watchdog.http_json", side_effect=fake_http), \
                 patch("apple_silicon_media_arbiter.comfy_watchdog.time.monotonic", side_effect=lambda: next(clock)), \
                 patch("apple_silicon_media_arbiter.comfy_watchdog.time.sleep"):
                with self.assertRaises(TimeoutError):
                    runner.run({"1": {}}, kind="video")
        self.assertEqual(stopped, [True])
        self.assertTrue(any(u.endswith("/interrupt") for _, u in calls))

    def test_comfy_15_consecutive_errors_stops_backend(self) -> None:
        stopped = []
        with tempfile.TemporaryDirectory() as d:
            runner = ComfyWorkflowRunner(
                "http://127.0.0.1:18188",
                Path(d),
                stop_comfy=lambda: stopped.append(True),
            )

            def fake_http(url: str, method: str = "GET", payload=None, timeout: float = 10.0):
                if url.endswith("/prompt"):
                    return {"prompt_id": "p-2"}
                raise urllib.error.URLError("connection refused")

            with patch("apple_silicon_media_arbiter.comfy_watchdog.http_json", side_effect=fake_http), \
                 patch("apple_silicon_media_arbiter.comfy_watchdog.time.sleep"):
                with self.assertRaises(RuntimeError):
                    runner.run({"1": {}}, kind="image")
        self.assertEqual(stopped, [True])


class ArbiterTests(unittest.TestCase):
    def test_auto_policy_refuses_busy_llm_without_killing(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            arbiter = MediaArbiter(
                monitor=MemoryMonitor(Path(d) / "missing.json"),
                state_dir=Path(d),
                llm_health=lambda: {"healthy": True, "busy_slots": 2},
            )
            self.assertEqual(arbiter.yield_llm(policy="auto", idle_poll_interval=0.0), "LLM_BUSY")
            self.assertFalse((Path(d) / "yield.json").exists())

    def test_yield_and_restore_release_lock_without_unlink(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            snaps = iter([
                MemorySnapshot(time.time(), 1, 80.0, 1, 1, "GREEN", True, True, "gov"),
                MemorySnapshot(time.time() + 1, 2, 12.0, 1, 1, "GREEN", True, True, "gov"),
            ])
            mon = MagicMock()
            mon.read.side_effect = lambda: next(snaps)
            stopped = []
            started = []
            arbiter = MediaArbiter(
                monitor=mon,
                state_dir=Path(d),
                llm_health=lambda: {"healthy": True, "busy_slots": 0},
                stop_comfy=lambda: stopped.append(True),
                start_llm=lambda: started.append(True),
                limits=MemoryLimits(94, 102),
            )
            self.assertEqual(arbiter.yield_llm(policy="auto", idle_poll_interval=0.0), "yielded")
            self.assertTrue((Path(d) / "yield.json").exists())
            self.assertTrue(arbiter.restore_llm(timeout_sec=5.0))
            self.assertEqual(stopped, [True])
            self.assertEqual(started, [True])
            self.assertFalse((Path(d) / "yield.json").exists())
            self.assertTrue((Path(d) / "model_switch.lock").exists())
            lock_data = json.loads((Path(d) / "model_switch.lock").read_text(encoding="utf-8"))
            self.assertEqual(lock_data["state"], "released")


class WatchdogTests(unittest.TestCase):
    def test_wedged_slots_handles_list_and_dict_and_probe_failure(self) -> None:
        with patch("apple_silicon_media_arbiter.watchdog.process_cpu_seconds", return_value=10.0):
            self.assertTrue(LLMWatchdog.wedged_slots([{"n_decoded": 5}], 10.0, 123))
            self.assertTrue(LLMWatchdog.wedged_slots({"n_decoded": 5}, 10.0, 123))
            self.assertFalse(LLMWatchdog.wedged_slots([{"n_decoded": 5}], 8.0, 123))
        with patch("apple_silicon_media_arbiter.watchdog.process_cpu_seconds", return_value=None):
            self.assertFalse(LLMWatchdog.wedged_slots([{"n_decoded": 5}], 10.0, 123))

    def test_half_open_circuit_breaker_opens_and_retries_after_window(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            wd = LLMWatchdog(Path(d) / "watchdog.json")
            now = time.time()
            wd.state["restart_timestamps"] = [now - 60 * i for i in range(6)]
            self.assertFalse(wd.restart_allowed())
            self.assertTrue(wd.state["degraded"])
            first_next = wd.state["next_retry"]
            self.assertFalse(wd.restart_allowed())
            self.assertEqual(wd.state["next_retry"], first_next)
            wd.state["next_retry"] = now - 1.0
            self.assertTrue(wd.restart_allowed())

    def test_loading_state_defers_restart(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            wd = LLMWatchdog(Path(d) / "watchdog.json")
            with patch("apple_silicon_media_arbiter.watchdog.http_json", return_value={"status": "loading"}), \
                 patch.object(wd, "_restart") as mock_restart:
                res = wd.run_once()
            self.assertTrue(res.get("loading"))
            mock_restart.assert_not_called()


if __name__ == "__main__":
    unittest.main()
