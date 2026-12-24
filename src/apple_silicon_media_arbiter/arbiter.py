"""Memory-aware media arbiter and command-line interface."""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .config import ArbiterConfig, ConfigError, default_state_dir
from .lockfile import (LockBusy, SwitchLockCoordinator, atomic_write_json,
                       fsync_directory, lock_is_held, read_marker)
from .memory import (MemoryLimits, MemoryMonitor, MemorySnapshot, fits_budget,
                     refusal_reason, too_large, undecidable, wait_for_fresh_memory, wait_until)
from .proc import parse_json
from .store import UNFINISHED

EXIT_OK, EXIT_REFUSED, EXIT_USAGE, EXIT_BUSY = 0, 1, 2, 5


class MediaArbiter:
    """Decide on memory, and lend the model server's memory to media jobs.

    The hooks connect this class to real services. Without ``llm_health`` it
    refuses to yield or restore. Without ``stop_llm`` a yield only takes the
    lock and writes the marker; stopping the server is then up to the caller.

    ``yield.json`` means that the model server was stopped and has to be
    started again. It is written before the server is stopped and removed after
    the server is healthy, so it is still there after a crash in between.
    """

    def __init__(self, monitor: Optional[MemoryMonitor] = None,
                 state_dir: Optional[Path] = None,
                 llm_health: Optional[Callable[[], dict[str, Any]]] = None,
                 stop_comfy: Optional[Callable[[], None]] = None,
                 start_llm: Optional[Callable[[], None]] = None,
                 stop_llm: Optional[Callable[[], None]] = None,
                 limits: Optional[MemoryLimits] = None) -> None:
        self.monitor = monitor or MemoryMonitor()
        self.state_dir = Path(state_dir or default_state_dir())
        self.yield_path = self.state_dir / "yield.json"
        self.lock_path = self.state_dir / "model_switch.lock"
        self.limits = limits or MemoryLimits.for_this_machine()
        self._llm_health = llm_health
        self._stop_comfy = stop_comfy
        self._start_llm = start_llm
        self._stop_llm = stop_llm
        self._lock: Optional[SwitchLockCoordinator] = None

    # -- memory -----------------------------------------------------------

    def _limits(self, soft: Optional[float], hard: Optional[float],
                overhead: Optional[float]) -> Optional[MemoryLimits]:
        if soft is None and hard is None and overhead is None:
            return self.limits
        base = self.limits
        if base is None and hard is None:
            return None
        hard = base.hard_cap_gb if hard is None else hard
        if soft is None:
            soft = min(base.soft_target_gb if base else MemoryLimits.soft_for(hard), hard)
        if overhead is None:
            overhead = base.overhead_gb if base else 3.0
        return MemoryLimits(soft, hard, overhead)

    def probe(self, need_gb: float, commit_floor_gb: float = 0) -> dict[str, Any]:
        """Answer whether a request fits right now, without changing anything."""
        snapshot = self.monitor.read()
        reason = refusal_reason(snapshot, need_gb, commit_floor_gb, self.limits)
        return {"ok": reason is None, "reason": reason, "need_gb": need_gb,
                **_snapshot_json(snapshot), **_limits_json(self.limits)}

    def ensure_memory_budget(self, need_gb: float, commit_floor_gb: float = 0,
                             soft_target_gb: Optional[float] = None,
                             hard_cap_gb: Optional[float] = None,
                             overhead_gb: Optional[float] = None,
                             settle_sec: float = 10.0) -> bool:
        """Check, then unload ComfyUI's models if necessary, and check again."""
        limits = self._limits(soft_target_gb, hard_cap_gb, overhead_gb)

        def fits(snapshot: MemorySnapshot) -> bool:
            return refusal_reason(snapshot, need_gb, commit_floor_gb, limits) is None

        if fits(self.monitor.read()):
            return True
        if self._stop_comfy is None or limits is None:
            return False
        self._stop_comfy()
        return fits(wait_until(self.monitor, fits, settle_sec))

    # -- yielding and restoring the model server --------------------------

    def _health(self) -> dict[str, Any]:
        if self._llm_health is None:
            raise RuntimeError("llm_health is not configured")
        return self._llm_health()

    def _busy_reason(self, health: dict[str, Any]) -> Optional[str]:
        busy = health.get("busy_slots")
        if not health.get("healthy") or busy is None:
            return "LLM_STATE_UNKNOWN"
        return "LLM_BUSY" if int(busy) > 0 else None

    def mark(self, state: str, reason: str) -> None:
        """Record that the model server has to be started again; needs the lock."""
        atomic_write_json(self.yield_path, {
            "state": state, "reason": reason, "owner_pid": os.getpid(),
            "started_at": time.time(), "heartbeat_at": time.time()})

    def clear_mark(self) -> None:
        """Record that nothing is owed any more; needs the lock."""
        self.yield_path.unlink(missing_ok=True)
        fsync_directory(self.state_dir)

    @contextlib.contextmanager
    def exclusive(self, reason: str, retry_sec: float = 30.0) -> Iterator[None]:
        """Hold the lock for a whole sequence of operations, or raise LockBusy."""
        lock = SwitchLockCoordinator(self.lock_path, owner="media-arbiter", reason=reason,
                                     retry_sec=retry_sec)
        try:
            lock.acquire("active")
        except (TimeoutError, RuntimeError) as exc:
            raise LockBusy(str(exc)) from exc
        self._lock = lock
        try:
            yield
        finally:
            self._lock = None
            lock.release()

    def yield_llm(self, policy: str = "auto", reason: str = "media",
                  idle_poll_interval: float = 2.0) -> str:
        """Stop the model server; under ``auto`` only after 3 idle polls.

        Returns ``yielded`` on success. ``force`` skips the idle polls. A slot
        count that cannot be read counts as busy.
        """
        policy = (policy or "auto").lower()
        if policy == "none":
            return "YIELD_DISABLED"
        if policy not in {"auto", "force"}:
            raise ValueError(f"unknown yield policy: {policy}")
        health = self._health()
        if health.get("status") == "down":
            return "LLM_DOWN"
        if policy == "auto" and self._busy_reason(health):
            return str(self._busy_reason(health))
        taken_here = self._lock is None
        if taken_here:
            lock = SwitchLockCoordinator(self.lock_path, owner="media-arbiter", reason="yield_llm")
            self._lock = lock.acquire("yielding")
        try:
            for idx in range(3 if policy == "auto" else 0):
                if self._busy_reason(self._health()):
                    self._drop_lock(taken_here, "waiting_for_llm")
                    return "waiting_for_llm"
                if idx < 2 and idle_poll_interval > 0:
                    time.sleep(idle_poll_interval)
            if self._stop_llm is not None:
                self.mark("stopping", reason)
                self._stop_llm()
            self.mark("yielded", reason)
            return "yielded"
        except Exception:
            self._drop_lock(taken_here, "yield_failed")
            raise

    def _drop_lock(self, wanted: bool, state: str) -> None:
        if wanted and self._lock is not None:
            self._lock.release({"ok": state == "restored", "state": state})
            self._lock = None

    def settle_interrupted_yield(self) -> bool:
        """Bring a yield left by a dead process to a known state.

        Call with the lock held. Returns True if the model server is stopped
        and still has to be started again. Raises RuntimeError, and leaves a
        server that answers as it is, if it could not be started again now.
        """
        if not self.yield_path.exists():
            return False
        # An unreadable marker still proves that a yield was in progress.
        marker = read_marker(self.yield_path) or {}
        status = self._health().get("status")
        if marker.get("state") in {"yielded", "restoring"} and status == "ok":
            self.clear_mark()  # somebody, or the dead process, already started it
            return False
        if marker.get("state") != "yielded" or status != "down":
            # Half-way through a stop or a start: finish by stopping, so that
            # the next start cannot load the model a second time.
            if self._stop_llm is None:
                raise RuntimeError("stop_llm is not configured")
            why = undecidable(self.monitor.read(), self.limits)
            if why is not None and status not in {"down", "failed"}:
                raise RuntimeError(f"{why}, so the model server was left as it is")
            self._stop_llm()
            self.mark("yielded", str(marker.get("reason", "recovered")))
        return True

    def restore(self, timeout_sec: float = 300.0, need_gb: float = 0.0,
                target_wired_max: Optional[float] = None, settle_sec: float = 30.0) -> bool:
        """Free media memory and start the model server, if it fits.

        ``need_gb`` is what the server needs. Without it, only what is in use
        already is held against the limits. Leaves the lock alone. Returns
        False, with ``yield.json`` still in place, if memory is unreadable or
        too full or the server does not come up.
        """
        if self._start_llm is None:
            raise RuntimeError("start_llm is not configured")
        if self._stop_comfy is not None:
            self._stop_comfy()
        if self._stop_llm is None or not self._health().get("healthy"):
            limits = self._limits(target_wired_max, None, None)
            if limits is None:
                return False
            before = self.monitor.read()
            deadline = time.monotonic() + min(timeout_sec, settle_sec)
            while True:
                fresh = wait_for_fresh_memory(self.monitor, before.ts_epoch, before.seq,
                                              limits.soft_target_gb, deadline - time.monotonic())
                if fresh is None:
                    return False
                if fits_budget(fresh, need_gb, 0, limits.soft_target_gb, limits.hard_cap_gb,
                               limits.overhead_gb if need_gb else 0):
                    break
                time.sleep(0.1)
            if self.yield_path.exists():
                self.mark("restoring", "restore")
            self._start_llm()
            deadline = time.monotonic() + timeout_sec
            while True:
                health = self._health()
                if health.get("healthy"):
                    break
                if health.get("status") == "failed" or time.monotonic() >= deadline:
                    return False
                time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
        # Before the lock is dropped: afterwards the marker could be someone else's.
        self.clear_mark()
        return True

    def why_not_restart(self, need_gb: float) -> Optional[str]:
        """Say why the server certainly could not be started again once stopped, or None."""
        return undecidable(self.monitor.read(), self.limits) or too_large(need_gb, self.limits)

    def restart(self, timeout_sec: float, need_gb: float, reason: str = "restart",
                settle_sec: float = 30.0) -> bool:
        """Stop the model server, whatever state it is in, and start it if it fits.

        Call with the lock held, and after ``why_not_restart``. A crash in
        between leaves ``yield.json``.
        """
        if self._stop_llm is None:
            raise RuntimeError("stop_llm is not configured")
        self.mark("stopping", reason)
        self._stop_llm()
        self.mark("yielded", reason)
        return self.restore(timeout_sec, need_gb, settle_sec=settle_sec)

    def restore_llm(self, target_wired_max: Optional[float] = None, timeout_sec: float = 300.0,
                    need_gb: float = 0.0) -> bool:
        """Restore and, on success, release the lock taken by ``yield_llm``.

        On failure the lock stays held so the caller can try again; call
        ``abandon`` to give it up and leave the restart to a later recovery.
        """
        if not self.restore(timeout_sec, need_gb, target_wired_max):
            return False
        self._drop_lock(True, "restored")
        return True

    def abandon(self) -> None:
        """Release the lock but keep ``yield.json`` for a later recovery."""
        self._drop_lock(True, "not_restored")

    def boot_recovery(self, need_gb: float = 0.0, timeout_sec: float = 300.0) -> bool:
        """Finish a yield that a dead process left behind; see ``restore``."""
        with self.exclusive("recovery"):
            return self.restore(timeout_sec, need_gb) if self.settle_interrupted_yield() else True


def _snapshot_json(snapshot: MemorySnapshot) -> dict[str, Any]:
    """Plain JSON has no Infinity, so an unreadable amount becomes null."""
    return {key: None if isinstance(value, float) and not math.isfinite(value) else value
            for key, value in snapshot.__dict__.items()}


def _limits_json(limits: Optional[MemoryLimits]) -> dict[str, Any]:
    names = ("soft_target_gb", "hard_cap_gb", "overhead_gb")
    return {name: getattr(limits, name) if limits else None for name in names}


def status(config: ArbiterConfig) -> dict[str, Any]:
    """Collect memory, lock, yield and queue state without changing any of it."""
    snapshot = config.monitor().read()
    lock_path = config.state_dir / "model_switch.lock"
    held = lock_is_held(lock_path)
    owed = (config.state_dir / "yield.json").exists()
    jobs: Optional[dict[str, int]] = {}
    unfinished = False
    database = config.state_dir / "jobs.db"
    if database.exists():
        try:
            connection = sqlite3.connect(f"{database.absolute().as_uri()}?mode=ro", uri=True)
            with contextlib.closing(connection):
                jobs = {row[0]: row[1] for row in connection.execute(
                    "SELECT status,COUNT(*) FROM jobs GROUP BY status")}
                unfinished = "running" in jobs or connection.execute(
                    f"SELECT 1 FROM jobs WHERE {UNFINISHED} LIMIT 1").fetchone() is not None
        except sqlite3.OperationalError as exc:
            if "no such column" not in str(exc):  # a database of 0.1.0
                jobs = None
        except sqlite3.Error:
            jobs = None
    # Asked again, in case a run began after the first look.
    abandoned = (owed or unfinished) and not (held or lock_is_held(lock_path))
    return {**_snapshot_json(snapshot), **_limits_json(config.limits),
            "state_dir": str(config.state_dir), "lock_held": held,
            "lock": read_marker(lock_path) if held else None,
            "llm_restart_owed": owed, "needs_recovery": abandoned, "jobs": jobs}


def _positive_gb(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"not a positive number of GB: {text}")
    return value


def _load_workflow(path: Path) -> dict[str, Any]:
    try:
        workflow = parse_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"cannot read workflow {path}: {exc}") from None
    if not isinstance(workflow, dict) or not workflow:
        raise ConfigError("the workflow must be a non-empty JSON object in ComfyUI's API format")
    return workflow


def _raise_exit(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="JSON config (default: ~/.asma/config.json)")
    common.add_argument("--state-dir", type=Path, help="lock, queue and yield state")
    common.add_argument("--memory-json", metavar="PATH",
                        help="telemetry file to use, or the word direct for the built-in probe")
    common.add_argument("--hard-cap-gb", type=_positive_gb,
                        help="what is in use, the request and the overhead have to fit under this")
    common.add_argument("--soft-target-gb", type=_positive_gb,
                        help="memory use has to be below this before the model server is started "
                        "again; no effect on check")
    parser = argparse.ArgumentParser(prog="asma-arbiter")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", parents=[common], help="show memory, lock and queue state")
    check = sub.add_parser("check", parents=[common],
                           help="exit 0 if the requested memory fits now, 1 if not")
    check.add_argument("--need-gb", type=_positive_gb, required=True)
    check.add_argument("--probe-only", action="store_true",
                       help="only look; without it ComfyUI may be asked to unload its models")
    enqueue = sub.add_parser("enqueue", parents=[common], help="queue a ComfyUI workflow")
    enqueue.add_argument("--workflow", type=Path, required=True, help="workflow in API format")
    enqueue.add_argument("--need-gb", type=_positive_gb, required=True)
    enqueue.add_argument("--kind", choices=["image", "video", "audio"], default="image")
    enqueue.add_argument("--dedupe-key", help="return the existing job if one with this key "
                         "was queued in the last 10 minutes")
    cancel = sub.add_parser("cancel", parents=[common], help="cancel a queued or running job")
    cancel.add_argument("job_id")
    run = sub.add_parser("run", parents=[common],
                         help="run queued jobs, stopping and restoring the model server as needed")
    run.add_argument("--max-jobs", type=int, default=0, help="stop after this many (0: all)")
    sub.add_parser("recover", parents=[common],
                   help="clean up after a run that was killed, without running jobs")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = ArbiterConfig.load(args.config, state_dir=args.state_dir,
                                    memory_json=args.memory_json,
                                    soft_target_gb=args.soft_target_gb,
                                    hard_cap_gb=args.hard_cap_gb)
        result, code = _dispatch(args, config)
    except ConfigError as exc:
        print(f"asma-arbiter: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, sqlite3.Error) as exc:  # a full disk, a state directory without access
        print(f"asma-arbiter: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result, indent=2, allow_nan=False))
    return code


def _dispatch(args: argparse.Namespace, config: ArbiterConfig) -> tuple[dict[str, Any], int]:
    # Imported here because runner builds on MediaArbiter.
    from .runner import JobRunner
    from .services import ComfyService, ServiceError
    from .store import SQLiteJobStore

    if args.command == "status":
        report = status(config)
        return report, EXIT_OK if report["readable"] else EXIT_REFUSED
    if args.command == "check":
        comfy = ComfyService(config.comfy) if config.comfy else None
        arbiter = MediaArbiter(config.monitor(), config.state_dir, limits=config.limits,
                               stop_comfy=comfy.free if comfy else None)
        if not args.probe_only:
            with contextlib.suppress(ServiceError):
                arbiter.ensure_memory_budget(args.need_gb, settle_sec=config.settle_sec)
        report = arbiter.probe(args.need_gb)
        return report, EXIT_OK if report["ok"] else EXIT_REFUSED

    if args.command == "enqueue":
        workflow = _load_workflow(args.workflow)
    with contextlib.closing(SQLiteJobStore(config.state_dir / "jobs.db")) as store:
        if args.command == "enqueue":
            job = store.enqueue(args.kind, "comfyui", "cli", args.dedupe_key or uuid.uuid4().hex,
                                {"workflow": workflow, "need_gb": args.need_gb})
            return {"ok": True, "id": job["id"], "status": job["status"]}, EXIT_OK
        if args.command == "cancel":
            done = store.cancel(args.job_id)
            return {"ok": done, "id": args.job_id}, EXIT_OK if done else EXIT_REFUSED
        if args.command == "run" and args.max_jobs < 0:
            raise ConfigError("--max-jobs must not be negative")
        # Ctrl-C, SIGTERM and a closed terminal unwind normally, so the model server
        # is restored. Under nohup SIGHUP is ignored, and stays so.
        for number in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(number) is not signal.SIG_IGN:
                signal.signal(number, _raise_exit)
        runner = JobRunner(config, store)
        report = runner.run(args.max_jobs) if args.command == "run" else runner.recover()
        if report.get("busy"):
            return report, EXIT_BUSY
        return report, EXIT_OK if report["ok"] else EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
