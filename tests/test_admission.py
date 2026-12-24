"""The memory check: truthful, read-only, and closed when in doubt."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from apple_silicon_media_arbiter import memory, switcher, watchdog
from apple_silicon_media_arbiter.arbiter import MediaArbiter, main
from apple_silicon_media_arbiter.config import ArbiterConfig, ConfigError
from apple_silicon_media_arbiter.memory import (MemoryLimits, MemoryMonitor, MemorySnapshot,
                                                fits_budget, governor_state_path)

LIMITS = MemoryLimits(94, 102, 3)


def telemetry(**changes):
    data = {"schema_version": 2, "telemetry_valid": True, "gpu_valid": True,
            "ts_epoch": time.time(), "sample_seq": 1, "wired_projected_gb": 1.0,
            "pressure_zone": "GREEN", "vm_pressure": "NORMAL"}
    data.update(changes)
    return data


class Sandbox(unittest.TestCase):
    """A private home directory, no settings from the environment, no real probe."""

    def setUp(self) -> None:
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.home = Path(holder.name)
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("ASMA_", "ASMG_"))}
        clean["HOME"] = str(self.home)
        for patcher in (patch.dict(os.environ, clean, clear=True),
                        patch.object(MemoryMonitor, "direct_probe", return_value=None),
                        patch("apple_silicon_media_arbiter.config.physical_memory_gb",
                              return_value=16.0)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def write(self, name: str, data) -> Path:
        path = self.home / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        return path

    def cli(self, *args: str, tool=main):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = tool(list(args))
            except SystemExit as exc:
                code = exc.code
        return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()


class ProbeOnlyTests(Sandbox):
    def check(self, need: str = "5", *extra: str):
        return self.cli("check", "--need-gb", need, "--probe-only", *extra)

    def test_refuses_what_does_not_fit(self) -> None:
        path = str(self.write("m.json", telemetry(wired_projected_gb=9.0)))
        code, answer, _ = self.check("5", "--memory-json", path)
        self.assertEqual((code, answer["ok"]), (1, False))
        self.assertIn("does not fit", answer["reason"])

    def test_accepts_what_fits(self) -> None:
        path = str(self.write("m.json", telemetry(wired_projected_gb=2.0)))
        code, answer, _ = self.check("5", "--memory-json", path)
        self.assertEqual((code, answer["ok"], answer["reason"]), (0, True, None))

    def test_refuses_when_nothing_is_readable(self) -> None:
        code, answer, _ = self.check()
        self.assertEqual((code, answer["ok"], answer["readable"]), (1, False, False))
        self.assertIsNone(answer["wired_projected_gb"])

    def test_refuses_when_installed_memory_is_unknown(self) -> None:
        path = str(self.write("m.json", telemetry()))
        with patch("apple_silicon_media_arbiter.config.physical_memory_gb", return_value=None), \
                patch("apple_silicon_media_arbiter.memory.physical_memory_gb", return_value=None):
            code, answer, _ = self.check("1", "--memory-json", path)
            self.assertEqual((code, answer["ok"]), (1, False))
            code, _, _ = self.check("1", "--memory-json", path, "--hard-cap-gb", "16")
            self.assertEqual(code, 0)

    def test_rejects_amounts_that_are_not_amounts(self) -> None:
        path = str(self.write("m.json", telemetry()))
        for need in ("nan", "inf", "-5", "0", "lots"):
            with self.subTest(need=need):
                code, answer, _ = self.cli("check", f"--need-gb={need}", "--probe-only",
                                           "--memory-json", path)
                self.assertEqual((code, answer), (2, None))

    def test_changes_nothing_on_disk_and_calls_nobody(self) -> None:
        config = self.write("c.json", {"comfy": {"url": "http://127.0.0.1:9"}})
        with patch("apple_silicon_media_arbiter.services.http_json") as http:
            self.check("5", "--config", str(config))
            http.assert_not_called()
        self.assertEqual(sorted(p.name for p in self.home.rglob("*")), ["c.json"])

    def test_without_probe_only_comfyui_is_asked_to_unload(self) -> None:
        path = str(self.write("m.json", telemetry(wired_projected_gb=9.0)))
        config = self.write("c.json", {"comfy": {"url": "http://127.0.0.1:9"},
                                       "memory": {"json_path": path, "settle_sec": 0}})
        with patch("apple_silicon_media_arbiter.services.http_json") as http:
            code, answer, _ = self.cli("check", "--need-gb", "5", "--config", str(config))
        self.assertEqual((code, answer["ok"]), (1, False))
        self.assertEqual(http.call_args.args[0], "http://127.0.0.1:9/free")

    def test_absurdly_nested_json_is_refused_without_a_crash(self) -> None:
        deep = str(self.write("deep.json", "[" * 200_000))
        code, answer, _ = self.check("5", "--memory-json", deep)
        self.assertEqual((code, answer["readable"]), (1, False))
        code, _, error = self.cli("enqueue", "--need-gb", "1", "--workflow", deep)
        self.assertEqual(code, 2)
        self.assertIn("cannot read workflow", error)

    def test_state_directory_that_cannot_be_used_is_an_error_message(self) -> None:
        file = str(self.write("w.json", {"1": {}}))
        config = str(self.write("c.json", {
            "memory": {"json_path": str(self.write("m.json", telemetry()))},
            "llm": {"health_url": "http://127.0.0.1:9/", "start": ["x"], "stop": ["x"]},
            "profiles": {"a": {"memory_gb": 1}}}))
        for tool, *args in ((main, "enqueue", "--need-gb", "1", "--workflow", file),
                            (switcher.main, "use", "a"), (watchdog.main,)):
            with self.subTest(tool.__module__):
                code, answer, error = self.cli(*args, "--config", config, "--state-dir", file,
                                               tool=tool)
                self.assertEqual((code, answer), (1, None))
                self.assertIn(file, error)

    def test_status_is_valid_json_and_fails_when_unreadable(self) -> None:
        code, answer, _ = self.cli("status")
        self.assertEqual((code, answer["wired_projected_gb"]), (1, None))
        self.assertEqual(list(self.home.iterdir()), [])


class SourceTests(Sandbox):
    def source(self, *args: str):
        code, answer, _ = self.cli("status", *args)
        return answer["wired_projected_gb"] if code == 0 else None

    def test_order_of_sources(self) -> None:
        self.write(".local/state/apple-silicon-memory-governor/live_memory.json",
                   telemetry(wired_projected_gb=4.0))
        self.assertEqual(self.source(), 4.0)
        config = self.write("c.json", {"memory": {"json_path": str(
            self.write("file.json", telemetry(wired_projected_gb=3.0)))}})
        self.assertEqual(self.source("--config", str(config)), 3.0)
        os.environ["ASMA_MEMORY_JSON"] = str(
            self.write("env.json", telemetry(wired_projected_gb=2.0)))
        self.assertEqual(self.source("--config", str(config)), 2.0)
        cli = self.write("cli.json", telemetry(wired_projected_gb=1.0))
        self.assertEqual(self.source("--config", str(config), "--memory-json", str(cli)), 1.0)

    def test_governor_state_directory_can_be_moved(self) -> None:
        os.environ["ASMG_STATE_DIR"] = str(self.home / "elsewhere")
        self.assertEqual(governor_state_path(), self.home / "elsewhere" / "live_memory.json")

    def test_direct_probe_only_backs_up_the_default_source(self) -> None:
        snapshot = MemorySnapshot(time.time(), 1, 6.0, 0, 0, "1", True, True, "direct")
        with patch.object(MemoryMonitor, "direct_probe", return_value=snapshot):
            self.assertEqual(self.source(), 6.0)
            self.assertIsNone(self.source("--memory-json", str(self.home / "missing.json")))
            self.write(".local/state/apple-silicon-memory-governor/live_memory.json", telemetry())
            self.assertEqual(self.source("--memory-json", "direct"), 6.0)

    def test_telemetry_that_cannot_be_trusted_is_unreadable(self) -> None:
        now = time.time()
        bad = {
            "stale": telemetry(ts_epoch=now - 60), "future": telemetry(ts_epoch=now + 3600),
            "no time": telemetry(ts_epoch=None), "invalid": telemetry(telemetry_valid=False),
            "truthy": telemetry(telemetry_valid="true"), "nan": telemetry(wired_projected_gb="nan"),
            "zero": telemetry(wired_projected_gb=0), "negative": telemetry(wired_projected_gb=-9),
            "bool": telemetry(wired_projected_gb=True), "gpu": telemetry(gpu_valid=False),
            "schema": telemetry(schema_version=3), "list": [], "text": "not json", "empty": ""}
        for name, data in bad.items():
            with self.subTest(name):
                self.assertFalse(MemoryMonitor(self.write("m.json", data)).read().readable)
        self.assertTrue(MemoryMonitor(self.write("m.json", telemetry())).read().readable)

    def test_every_reported_pressure_has_to_be_a_known_good_one(self) -> None:
        good = ({}, {"pressure_zone": "YELLOW", "vm_pressure": "WARN", "vm_pressure_level": 2},
                {"pressure_zone": None}, {"vm_pressure": None})
        # The governor's zone can be GREEN while the kernel reports critical pressure.
        bad = ({"vm_pressure": "CRITICAL"}, {"vm_pressure": "UNKNOWN"}, {"vm_pressure_level": 4},
               {"vm_pressure_level": 0}, {"pressure_zone": "ORANGE_PAUSE"},
               {"pressure_zone": "RED_KILL"}, {"pressure_zone": "red_kill"},
               {"pressure_zone": "PURPLE"}, {"pressure_zone": None, "vm_pressure": None})
        for changes, expected in [(c, 0) for c in good] + [(c, 1) for c in bad]:
            path = self.write("m.json", telemetry(**changes))
            with self.subTest(changes):
                code, answer, _ = self.cli("check", "--need-gb", "1", "--probe-only",
                                           "--memory-json", str(path))
                self.assertEqual((code, answer["ok"]), (expected, not expected))


class DirectProbeTests(unittest.TestCase):
    VM = b"(page size of 16384 bytes)\nPages free: 9.\nPages wired down: 131072.\n"
    # As printed by macOS 26: the "(driver)" key comes first and is another number.
    GPU = (b'"PerformanceStatistics" = {"In use system memory (driver)"=0,'
           b'"Alloc system memory"=4294967296,"In use system memory"=1073741824}')

    def probe(self, **outputs):
        answers = {"vm_stat": self.VM, "ioreg": self.GPU, "sysctl": b"1\n", **outputs}

        def run(command, timeout=2.0, env=None):
            self.assertTrue(os.path.isabs(command[0]), "cron's PATH has no /usr/sbin")
            raw = answers[os.path.basename(command[0])]
            return (1, "", "") if raw is None else (0, raw.decode(), "")
        with patch.object(memory, "run_bytes", side_effect=run):
            return MemoryMonitor.from_source("direct").read()

    def test_reads_macos_output(self) -> None:
        snapshot = self.probe()
        self.assertTrue(snapshot.readable)
        self.assertEqual(snapshot.wired_projected_gb, 5.0)

    def test_any_failing_part_makes_it_unreadable(self) -> None:
        for broken in ({"vm_stat": None}, {"ioreg": None}, {"sysctl": None},
                       {"vm_stat": b"nonsense"}, {"ioreg": b""}, {"sysctl": b""}):
            with self.subTest(broken):
                self.assertFalse(self.probe(**broken).readable)

    def test_critical_pressure_admits_nothing(self) -> None:
        snapshot = self.probe(sysctl=b"4\n")
        self.assertFalse(fits_budget(snapshot, 1, 0, 94, 102, 3))


class LimitTests(Sandbox):
    def test_derived_from_installed_memory(self) -> None:
        for physical in (8, 16, 24, 36, 64, 128, 512):
            limits = MemoryLimits.for_physical(physical)
            self.assertLess(limits.soft_target_gb, limits.hard_cap_gb)
            self.assertLessEqual(limits.hard_cap_gb, physical - 4)
        self.assertEqual(MemoryLimits.for_physical(16).hard_cap_gb, 12.0)
        self.assertEqual(MemoryLimits.for_physical(128).hard_cap_gb, 102.4)

    def test_order_and_validation(self) -> None:
        path = self.write("c.json", {"memory": {"hard_cap_gb": 10}})
        self.assertEqual(ArbiterConfig.load(path).limits.hard_cap_gb, 10)
        os.environ["ASMA_HARD_CAP_GB"] = "9"
        self.assertEqual(ArbiterConfig.load(path).limits.hard_cap_gb, 9)
        self.assertEqual(ArbiterConfig.load(path, hard_cap_gb=8).limits.hard_cap_gb, 8)
        for bad in ("17", "nan", "0", "x"):
            os.environ["ASMA_HARD_CAP_GB"] = bad
            with self.subTest(bad), self.assertRaises(ConfigError):
                ArbiterConfig.load(path)

    def test_mistakes_in_the_config_are_errors(self) -> None:
        for data in ("{", [], {"memroy": {}}, {"memory": {"hard_cap": 1}},
                     {"memory": {"hard_cap_gb": True}}, {"llm": {"start": ["x"]}},
                     {"llm": {"health_url": "http://x", "start": "a string"}},
                     {"llm": {"health_url": "http://x", "yield_policy": "maybe"}},
                     {"comfy": {"url": "127.0.0.1:8188"}}, {"max_attempts": 0},
                     {"comfy": {"url": "http://127.0.0.1:port"}}, {"comfy": {"url": "http://"}},
                     {"comfy": {"url": "http://127.0.0.1:8188", "output_dir": "/tmp"}},
                     {"memory": {"hard_cap_gb": 10 ** 400}},
                     {"profiles": {"other": 1}}, {"profiles": {"other": {"memory_gb": "big"}}},
                     {"profiles": {"other": {"start": "llama-server -m x"}}},
                     {"profiles": {}, "active_profile": "gone"}, {"active_profile": 1},
                     "[" * 200_000):
            path = self.write("c.json", data)
            with self.subTest(data=str(data)[:60]):
                code, answer, error = self.cli("check", "--need-gb", "1", "--probe-only",
                                               "--config", str(path))
                self.assertEqual((code, answer), (2, None))
                self.assertTrue(error)
        self.assertEqual(self.cli("status", "--config", str(self.home / "none"))[0], 2)

    def test_example_config_is_valid(self) -> None:
        example = Path(__file__).parent.parent / "examples" / "config.example.json"
        config = ArbiterConfig.load(example)
        self.assertEqual(config.llm.missing_for_control(), [])

    def test_budget_refuses_invalid_amounts(self) -> None:
        snapshot = MemorySnapshot(time.time(), 1, 1.0, 0, 0, "GREEN", True, True, "x")
        self.assertTrue(fits_budget(snapshot, 1, 0, 94, 102, 3))
        for bad in (float("nan"), float("inf"), -1, None):
            self.assertFalse(fits_budget(snapshot, bad, 0, 94, 102, 3))
            self.assertFalse(fits_budget(snapshot, 1, bad, 94, 102, 3))
            self.assertFalse(fits_budget(snapshot, 1, 0, 94, bad, 3))


class LibraryTests(Sandbox):
    def arbiter(self, **hooks) -> MediaArbiter:
        path = self.write("m.json", telemetry())
        return MediaArbiter(MemoryMonitor(path), self.home / "state", limits=LIMITS, **hooks)

    def test_missing_hooks_are_errors_not_successes(self) -> None:
        with self.assertRaises(RuntimeError):
            self.arbiter().yield_llm()
        with self.assertRaises(RuntimeError):
            self.arbiter().restore_llm()

    def test_unknown_slot_count_is_not_idle(self) -> None:
        for health in ({"healthy": True}, {"healthy": True, "busy_slots": None},
                       {"healthy": False, "busy_slots": 0}):
            stopped = []
            arbiter = self.arbiter(llm_health=lambda h=health: h, stop_llm=lambda: stopped.append(1))
            self.assertEqual(arbiter.yield_llm(idle_poll_interval=0), "LLM_STATE_UNKNOWN")
            self.assertEqual(stopped, [])

    def test_restore_does_not_start_a_model_that_does_not_fit(self) -> None:
        started = []
        arbiter = self.arbiter(llm_health=lambda: {"healthy": False},
                               start_llm=lambda: started.append(1))
        arbiter.monitor.read = lambda: MemorySnapshot(
            time.time(), 1, 60.0, 0, 0, "GREEN", True, True, "x")
        self.assertFalse(arbiter.restore(1, need_gb=50, settle_sec=0.2))
        arbiter.monitor.read = lambda: arbiter.monitor._invalid("gone")
        self.assertFalse(arbiter.restore(1, need_gb=1, settle_sec=0.2))
        self.assertEqual(started, [])


if __name__ == "__main__":
    unittest.main()
