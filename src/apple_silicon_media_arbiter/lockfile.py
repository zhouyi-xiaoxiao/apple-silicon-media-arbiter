"""Crash-safe coordination markers and shared flock protocol."""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Optional

from .proc import parse_json, pid_alive


def atomic_write_json(path: Path, value: Any, pretty: bool = False) -> None:
    """Write JSON durably beside *path*, then atomically replace it.

    ``pretty`` is for files that people edit: it indents and keeps the order.
    """
    path = Path(os.path.realpath(path))  # replace the file, not a link to it
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=not pretty,
                      indent=2 if pretty else None, separators=None if pretty else (",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        with contextlib.suppress(FileNotFoundError):
            shutil.copymode(path, name)
        os.replace(name, path)
        fsync_directory(path.parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


def fsync_directory(directory: Path) -> None:
    """Flush a rename or unlink in *directory* to the disk."""
    with contextlib.suppress(OSError):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def lock_is_held(path: Path) -> bool:
    """Ask the kernel whether some process holds the lock right now.

    Unlike the marker inside the file, this cannot be stale: the kernel drops
    a flock when its holder dies, however it dies.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)


def read_marker(path: Path) -> Optional[dict[str, Any]]:
    """Return a marker file's content, or None if it is absent or malformed."""
    try:
        marker = parse_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return marker if isinstance(marker, dict) else None


def is_active_marker(path: Path, now: float, hb_max_sec: float,
                     age_max_sec: float) -> bool:
    """Validate a live owner marker without trusting malformed state."""
    try:
        marker = parse_json(Path(path).read_text(encoding="utf-8"))
        pid = int(marker.get("owner_pid", marker.get("pid", -1)))
        heartbeat = float(marker.get("heartbeat_at", marker.get("heartbeat", 0)))
        started = float(marker.get("started_at", marker.get("ts", 0)))
        state = str(marker.get("state", ""))
        return (state != "released" and pid_alive(pid)
                and now - heartbeat <= hb_max_sec
                and now - started <= age_max_sec)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


class LockBusy(RuntimeError):
    """Another process holds the lock."""


class SwitchLockCoordinator:
    """Hold an exclusive flock on a file that is never unlinked.

    The flock is the lock. The JSON marker inside the file only tells other
    processes who holds it and why.
    """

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
        self._write_lock = threading.Lock()
        self.current_state = "prepared"
        self.owns_marker = False
        self.started_at = 0.0

    def _write_marker(self, **extra: Any) -> None:
        with self._write_lock:
            if not self.owns_marker or self._handle is None:
                return
            payload = {"owner_pid": os.getpid(), "owner": self.owner,
                       "reason": self.reason, "state": self.current_state,
                       "started_at": self.started_at, "heartbeat_at": time.time(),
                       "protocol": "flock", **extra}
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            fd = self._handle.fileno()
            # One write, padded over the previous content, so that a reader
            # never sees an empty or half-written marker.
            size = max(os.fstat(fd).st_size, 512)
            # No fsync: after a power loss nobody holds the flock anyway.
            os.pwrite(fd, raw.ljust(size - 1) + b"\n", 0)

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.heartbeat_sec):
            with contextlib.suppress(OSError):
                self._write_marker()

    @staticmethod
    def _foreign_owner_alive(raw: str) -> bool:
        """Recognise a live owner that wrote a marker without holding the flock.

        We hold the flock when this runs, so an owner that follows the flock
        protocol is known to be gone, even if its process id looks alive.
        """
        try:
            foreign = parse_json(raw)
            return (foreign.get("protocol") != "flock"
                    and foreign.get("state") != "released"
                    and int(foreign.get("owner_pid", -1)) != os.getpid()
                    and pid_alive(int(foreign.get("owner_pid", -1)))
                    and time.time() - float(foreign.get("heartbeat_at", 0)) < 60)
        except (ValueError, TypeError, AttributeError):
            return False

    def acquire(self, state: str = "switching") -> "SwitchLockCoordinator":
        """Take the flock, or raise TimeoutError or RuntimeError."""
        if self._handle is not None:
            raise RuntimeError("this coordinator already holds the lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Never truncate on open: the content belongs to whoever holds the lock.
        handle = os.fdopen(os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600), "rb+", buffering=0)
        try:
            deadline = time.monotonic() + self.retry_sec
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("switch lock acquisition timed out") from None
                    time.sleep(0.05)
            if self._foreign_owner_alive(handle.read().decode("utf-8", "replace")):
                raise RuntimeError("live foreign switch owner")
            self._handle = handle
            self._stop.clear()
            self.started_at = time.time()
            self.current_state = state
            self.owns_marker = True
            self._write_marker()
        except BaseException:
            self._handle = None
            self.owns_marker = False
            handle.close()  # also drops the flock
            raise
        self._thread = threading.Thread(target=self._heartbeat,
                                        name="switch-heartbeat", daemon=True)
        self._thread.start()
        return self

    def set_state(self, state: str) -> None:
        self.current_state = state
        self._write_marker()

    def release(self, result: Any = None) -> None:
        """Record the release, then drop the flock. The file stays in place."""
        if self._handle is None:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self.current_state = "released"
        try:
            self._write_marker(result=result)
        finally:
            # The lock must go even when the disk is full.
            with self._write_lock:
                handle, self._handle = self._handle, None
                self.owns_marker = False
            handle.close()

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
