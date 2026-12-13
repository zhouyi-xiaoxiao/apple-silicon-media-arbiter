"""Crash-safe coordination markers and shared flock protocol."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from .proc import pid_alive


def atomic_write_json(path: Path, value: Any) -> None:
    """Write JSON durably beside *path*, then atomically replace it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def is_active_marker(path: Path, now: float, hb_max_sec: float,
                     age_max_sec: float) -> bool:
    """Validate a live owner marker without trusting malformed state."""
    try:
        marker = json.loads(Path(path).read_text(encoding="utf-8"))
        pid = int(marker.get("owner_pid", marker.get("pid", -1)))
        heartbeat = float(marker.get("heartbeat_at", marker.get("heartbeat", 0)))
        started = float(marker.get("started_at", marker.get("ts", 0)))
        state = str(marker.get("state", ""))
        return (state != "released" and pid_alive(pid)
                and now - heartbeat <= hb_max_sec
                and now - started <= age_max_sec)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


class SwitchLockCoordinator:
    """Own a non-unlinked flock inode and publish heartbeat state."""

    def __init__(self, path: Path, owner: str = "arbiter", reason: str = "",
                 retry_sec: float = 30.0, heartbeat_sec: float = 2.0) -> None:
        self.path = Path(path)
        self.owner = owner
        self.reason = reason
        self.retry_sec = retry_sec
        self.heartbeat_sec = heartbeat_sec
        self._handle: Optional[Any] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._state_lock = threading.Lock()
        self.current_state = "prepared"
        self.owns_marker = False
        self.started_at = 0.0

    def _marker(self, state: Optional[str] = None) -> dict[str, Any]:
        with self._state_lock:
            selected = state or self.current_state
        now = time.time()
        return {"owner_pid": os.getpid(), "owner": self.owner,
                "reason": self.reason, "state": selected,
                "started_at": self.started_at, "heartbeat_at": now}

    def _write_marker(self, state: Optional[str] = None) -> None:
        if not self.owns_marker or self._handle is None:
            return
        payload = self._marker(state)
        self._handle.seek(0)
        self._handle.truncate(0)
        json.dump(payload, self._handle, ensure_ascii=False, sort_keys=True)
        self._handle.write("\n")
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.heartbeat_sec):
            with self._state_lock:
                state = self.current_state
            if state in {"stopping", "started", "rolling_back", "released"}:
                continue
            with contextlib.suppress(OSError):
                self._write_marker(state)

    def acquire(self, state: str = "switching") -> "SwitchLockCoordinator":
        """Acquire flock, rejecting a fresh foreign marker before truncation."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "a+", encoding="utf-8")
        deadline = time.monotonic() + self.retry_sec
        while True:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    handle.close()
                    raise TimeoutError("switch lock acquisition timed out")
                time.sleep(0.05)
        handle.seek(0)
        raw = handle.read()
        if raw:
            try:
                foreign = json.loads(raw)
                if (foreign.get("state") != "released"
                        and pid_alive(int(foreign.get("owner_pid", -1)))
                        and time.time() - float(foreign.get("heartbeat_at", 0)) < 60):
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    handle.close()
                    raise RuntimeError("live foreign switch owner")
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
        self._handle = handle
        self.started_at = time.time()
        self.current_state = state
        self.owns_marker = True
        handle.seek(0)
        handle.truncate(0)
        self._write_marker(state)
        self._thread = threading.Thread(target=self._heartbeat,
                                        name="switch-heartbeat", daemon=True)
        self._thread.start()
        return self

    def set_state(self, state: str) -> None:
        with self._state_lock:
            self.current_state = state
        self._write_marker(state)

    def release(self, result: Any = None) -> None:
        """Stop heartbeat and persist release before unlocking and closing."""
        if self._handle is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.heartbeat_sec * 2))
        self.owns_marker = False
        payload = {"owner_pid": os.getpid(), "owner": self.owner,
                   "state": "released", "result": result,
                   "started_at": self.started_at, "heartbeat_at": time.time()}
        handle = self._handle
        handle.seek(0)
        handle.truncate(0)
        json.dump(payload, handle, ensure_ascii=False, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
        self._handle = None

    def __enter__(self) -> "SwitchLockCoordinator":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release({"ok": exc is None})

    @contextlib.contextmanager
    def held(self, state: str = "switching") -> Iterator["SwitchLockCoordinator"]:
        """Acquire and hold the lock across a multi-stage operation."""
        self.acquire(state)
        try:
            yield self
        finally:
            self.release()
