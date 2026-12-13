"""Memory-aware media arbiter and command-line interface."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .lockfile import SwitchLockCoordinator, atomic_write_json
from .memory import MemoryMonitor, fits_budget, wait_for_fresh_memory


class MediaArbiter:
    """Coordinate LLM slots and ComfyUI while preserving rollback ownership."""

    def __init__(self, monitor: Optional[MemoryMonitor] = None,
                 state_dir: Optional[Path] = None,
                 llm_health: Optional[Callable[[], dict[str, Any]]] = None,
                 stop_comfy: Optional[Callable[[], None]] = None,
                 start_llm: Optional[Callable[[], None]] = None) -> None:
        self.monitor = monitor or MemoryMonitor()
        self.state_dir = Path(state_dir or Path.home() / ".asma")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.yield_path = self.state_dir / "yield.json"
        self.lock_path = self.state_dir / "model_switch.lock"
        self.llm_health = llm_health or (lambda: {"healthy": True, "busy_slots": 0})
        self.stop_comfy = stop_comfy or (lambda: None)
        self.start_llm = start_llm or (lambda: None)
        self._lock: Optional[SwitchLockCoordinator] = None

    def ensure_memory_budget(self, need_gb: float, commit_floor_gb: float = 0,
                             soft_target_gb: float = 94, hard_cap_gb: float = 102,
                             overhead_gb: float = 3) -> bool:
        """Check at initial, post-eviction, and post-yield stages."""
        snapshot = self.monitor.read()
        if fits_budget(snapshot, need_gb, commit_floor_gb, soft_target_gb, hard_cap_gb, overhead_gb):
            return True
        self.stop_comfy()
        snapshot = self.monitor.read()
        if fits_budget(snapshot, need_gb, commit_floor_gb, soft_target_gb, hard_cap_gb, overhead_gb):
            return True
        restored = wait_for_fresh_memory(self.monitor, snapshot.ts_epoch, snapshot.seq,
                                         soft_target_gb, 10.0)
        return restored is not None and fits_budget(restored, need_gb, commit_floor_gb,
                                                    soft_target_gb, hard_cap_gb, overhead_gb)

    def yield_llm(self, policy: str = "auto", reason: str = "media",
                  idle_poll_interval: float = 2.0) -> str:
        """Yield only after 3 consecutive idle polls; never boot busy slots under auto."""
        norm = (policy or "auto").lower()
        if norm == "none":
            return "YIELD_DISABLED"
        health = self.llm_health()
        if norm == "auto" and int(health.get("busy_slots", 0)) > 0:
            return "LLM_BUSY"
        lock = self._lock
        if lock is None:
            lock = SwitchLockCoordinator(self.lock_path, owner="media-arbiter", reason="yield_llm")
            lock.acquire("yielded")
            self._lock = lock
        try:
            for idx in range(3):
                health = self.llm_health()
                if int(health.get("busy_slots", 0)) > 0:
                    lock.release({"ok": False, "state": "waiting_for_llm"})
                    self._lock = None
                    return "waiting_for_llm" if norm == "auto" else "LLM_BUSY"
                if idx < 2 and idle_poll_interval > 0:
                    time.sleep(idle_poll_interval)
            atomic_write_json(
                self.yield_path,
                {
                    "state": "yielded",
                    "reason": reason,
                    "owner_pid": __import__("os").getpid(),
                    "started_at": time.time(),
                    "heartbeat_at": time.time(),
                },
            )
            return "yielded"
        except Exception:
            if self._lock is not None:
                self._lock.release({"ok": False})
                self._lock = None
            raise

    def restore_llm(self, target_wired_max: float = 94.0, timeout_sec: float = 300.0) -> bool:
        """Stop media, wait for fresh memory, start LLM, and release lock cleanly."""
        self.stop_comfy()
        before = self.monitor.read()
        fresh = wait_for_fresh_memory(self.monitor, before.ts_epoch, before.seq,
                                      target_wired_max, min(timeout_sec, 30.0))
        if fresh is None:
            return False
        self.start_llm()
        deadline = time.monotonic() + timeout_sec
        ok = False
        try:
            while time.monotonic() < deadline:
                status = self.llm_health()
                if status.get("healthy"):
                    ok = True
                    break
                time.sleep(1.0)
            return ok
        finally:
            if ok:
                if self._lock is not None:
                    self._lock.release({"ok": True, "state": "restored"})
                    self._lock = None
                self.yield_path.unlink(missing_ok=True)

    def boot_recovery(self) -> bool:
        """Clear orphaned media workers before attempting LLM restoration."""
        self.stop_comfy()
        return self.restore_llm()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="asma-arbiter")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    check = sub.add_parser("check")
    check.add_argument("--need-gb", type=float, required=True)
    check.add_argument("--probe-only", action="store_true")
    args = parser.parse_args(argv)
    arbiter = MediaArbiter()
    if args.command == "status":
        print(json.dumps(arbiter.monitor.read().__dict__, indent=2))
        return 0
    snapshot = arbiter.monitor.read()
    ok = args.probe_only or arbiter.ensure_memory_budget(args.need_gb)
    print(json.dumps({"ok": ok, "readable": snapshot.readable,
                      "wired_projected_gb": snapshot.wired_projected_gb}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
