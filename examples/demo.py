"""Run the whole cycle against fake services: python3 examples/demo.py

Queue a job, stop the model server, run the job, start the server again, drop
the lock. Then the same with the arbiter killed (SIGKILL) in the middle of a
job, followed by a second run that cleans up and finishes it.

Uses temporary files and free ports only, and exits 0 if every step worked.
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
FAKES = str(HERE / "fake_services.py")
sys.path.insert(0, str(HERE))

from fake_services import call, stop_llm  # noqa: E402

WAIT_SEC = 300.0  # generous, because writing to a busy disk can take minutes


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def wait_for(what: str, ready: Callable[[], Any]) -> Any:
    deadline = time.monotonic() + WAIT_SEC
    while time.monotonic() < deadline:
        try:
            value = ready()
            if value:
                return value
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(0.05)
    raise SystemExit(f"FAILED: timed out waiting for {what}")


class Playground:
    """Fake services, a config file that points at them, and a way to run the CLI."""

    def __init__(self, directory: Path, delay: float = 0.3) -> None:
        self.dir = directory
        self.events_path = directory / "events.jsonl"
        self.config_path = directory / "config.json"
        self.memory_path = directory / "live_memory.json"
        self.llm_port, self.comfy_port = free_port(), free_port()
        self.helpers: list[subprocess.Popen] = []
        python = sys.executable
        self.config = {
            "state_dir": str(directory / "state"),
            # The numbers are small because the memory use is made up.
            "memory": {"json_path": str(self.memory_path), "settle_sec": 30,
                       "soft_target_gb": 3.5, "hard_cap_gb": 3.8, "overhead_gb": 0.1},
            "llm": {
                "health_url": f"http://127.0.0.1:{self.llm_port}/health",
                "slots_url": f"http://127.0.0.1:{self.llm_port}/slots",
                "start": [python, FAKES, "llm", "--port", str(self.llm_port),
                          "--events", str(self.events_path), "--delay", str(delay)],
                "stop": [python, FAKES, "stop-llm", "--port", str(self.llm_port)],
                "memory_gb": 2.0, "idle_poll_sec": 0.1, "start_timeout_sec": WAIT_SEC},
            "comfy": {"url": f"http://127.0.0.1:{self.comfy_port}"},
            "active_profile": "large",
            "profiles": {"large": {"memory_gb": 2.0}, "small": {"memory_gb": 1.0}}}

    def __enter__(self) -> "Playground":
        self.config_path.write_text(json.dumps(self.config, indent=2))
        self._helper("comfy", "--port", str(self.comfy_port), "--events", str(self.events_path))
        self._helper("governor", "--port", str(self.llm_port), "--comfy-port",
                     str(self.comfy_port), "--memory-json", str(self.memory_path))
        self.server = subprocess.Popen(self.config["llm"]["start"], start_new_session=True)
        try:
            wait_for("the fake model server", self.llm_healthy)
            wait_for("the fake ComfyUI", lambda: call(self.comfy_port, "/queue"))
            wait_for("memory data that includes the model server", lambda: json.loads(
                self.memory_path.read_text())["wired_projected_gb"] == 3.0)
        except BaseException:  # leave nothing running, also after Ctrl-C
            for process in (self.server, *self.helpers):
                process.kill()
            raise
        return self

    def __exit__(self, *exc: Any) -> None:
        try:
            with contextlib.suppress(OSError):
                stop_llm(self.llm_port)
            self.server.wait(timeout=WAIT_SEC)
            # Later model servers were started by the arbiter, not by this process.
            wait_for("the fake model servers to exit", lambda: self.events().count(
                "llm started") == self.events().count("llm stopped"))
        finally:
            for helper in self.helpers:
                helper.kill()
                helper.wait()

    def _helper(self, *args: str) -> None:
        self.helpers.append(subprocess.Popen([sys.executable, FAKES, *args]))

    def llm_healthy(self) -> bool:
        try:
            return call(self.llm_port, "/health") == {"status": "ok"}
        except OSError:
            return False

    def events(self) -> list[str]:
        try:
            lines = self.events_path.read_text().splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(line)["event"] for line in lines]

    def command(self, *args: str) -> list[str]:
        return [sys.executable, "-m", "apple_silicon_media_arbiter.arbiter", args[0],
                "--config", str(self.config_path), *args[1:]]

    def cli(self, *args: str) -> tuple[int, dict[str, Any]]:
        done = subprocess.run(self.command(*args), capture_output=True, timeout=2 * WAIT_SEC)
        if not done.stdout:
            raise SystemExit(f"FAILED: {args[0]}: {done.stderr.decode()}")
        return done.returncode, json.loads(done.stdout)

    def enqueue(self, seconds: Any, need_gb: float = 2.0, **inputs: Any) -> str:
        workflow = self.dir / "workflow.json"
        workflow.write_text(json.dumps(
            {"1": {"class_type": "FakeSampler", "inputs": {"seconds": seconds, **inputs}}}))
        code, job = self.cli("enqueue", "--workflow", str(workflow), "--need-gb", str(need_gb))
        assert code == 0, job
        return job["id"]


def expect(what: str, condition: bool, detail: Any = "") -> None:
    print(f"  {'ok' if condition else 'FAILED'}: {what}", flush=True)
    if not condition:
        raise SystemExit(f"FAILED: {what} {detail}")


def main() -> int:
    with tempfile.TemporaryDirectory() as directory, Playground(Path(directory)) as play:
        print("1. A normal run")
        code, answer = play.cli("check", "--need-gb", "2", "--probe-only")
        expect(f"check refuses 2 GB: {answer['reason']}", code == 1 and not answer["ok"])
        before = len(play.events())
        play.enqueue(seconds=0.5)
        code, report = play.cli("run")
        expect("the run succeeded and restored the model server",
               code == 0 and report["llm"] == "restored", report)
        expect("order: " + ", ".join(play.events()[before:]), play.events()[before:] == [
            "llm stopped", "workflow started", "workflow success", "llm started"])
        expect("the model server answers again", play.llm_healthy())

        print("2. The arbiter is killed in the middle of a job")
        before = len(play.events())
        play.enqueue(seconds=[600, 0.5])
        victim = subprocess.Popen(play.command("run"), stdout=subprocess.DEVNULL)
        wait_for("the job to start", lambda: "workflow started" in play.events()[before:])
        os.kill(victim.pid, signal.SIGKILL)
        victim.wait()
        _, state = play.cli("status")
        expect("the model server is down and its restart is owed",
               not play.llm_healthy() and state["needs_recovery"], state)
        expect("no lock is left behind", not state["lock_held"], state)

        print("3. The next run cleans up and finishes the job")
        code, report = play.cli("run")
        expect("the interrupted job was queued again and is done", code == 0
               and [job["status"] for job in report["recovered_jobs"]] == ["queued"]
               and [job["status"] for job in report["jobs"]] == ["done"], report)
        expect("order: " + ", ".join(play.events()[before:]), play.events()[before:] == [
            "llm stopped", "workflow started", "workflow interrupted",
            "workflow started", "workflow success", "llm started"])
        _, state = play.cli("status")
        expect("the model server answers, nothing is owed, the lock is free", play.llm_healthy()
               and not state["llm_restart_owed"] and not state["lock_held"], state)
    print("All steps worked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
