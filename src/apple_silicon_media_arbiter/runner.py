"""Run queued ComfyUI jobs, borrowing the model server's memory when needed."""
from __future__ import annotations

import json
import math
import time
from typing import Any, Optional

from .comfy_watchdog import WorkflowCancelled
from .config import ArbiterConfig, ConfigError
from .lockfile import LockBusy
from .memory import MemorySnapshot, refusal_reason, too_large, undecidable, wait_until
from .proc import parse_json
from .services import ServiceError, connect
from .store import SQLiteJobStore


# How long ComfyUI gets to unload its models before the model server is stopped.
FREE_GRACE_SEC = 3.0

# How long to wait for the lock. If an arbiter is killed while it starts a command,
# the new process holds the lock for a moment, until it has become that command.
LOCK_WAIT_SEC = 10.0


class JobRunner:
    """One pass over the queue, under the lock.

    The kernel drops the lock when its holder dies. Whoever gets it next can
    therefore treat every job still marked ``running``, and any ``yield.json``,
    as left over from a process that no longer exists.
    """

    def __init__(self, config: ArbiterConfig, store: SQLiteJobStore) -> None:
        if config.llm is not None and config.llm.yield_policy != "none":
            missing = config.llm.missing_for_control()
            if missing:
                raise ConfigError(f"not configured: {', '.join(missing)} "
                                  '(or set llm.yield_policy to "none")')
        self.config = config
        self.store = store
        self.arbiter, self.llm, self.comfy = connect(config)
        self._llm_stopped = False
        # Memory data from before this moment no longer describes the machine.
        self._changed_at = 0.0

    # -- entry points -----------------------------------------------------

    def run(self, max_jobs: int = 0) -> dict[str, Any]:
        """Recover if needed, run queued jobs, and restore the model server."""
        if self.comfy is None:
            raise ConfigError("comfy.url is not configured")
        return self._session("media_run", max_jobs)

    def recover(self) -> dict[str, Any]:
        """Clean up after a process that died, without running jobs.

        Works without a ComfyUI, for those who only use the profile switcher.
        """
        return self._session("recovery", None)

    def _session(self, reason: str, max_jobs: Optional[int]) -> dict[str, Any]:
        report: dict[str, Any] = {"ok": True, "jobs": [], "recovered_jobs": []}
        try:
            with self.arbiter.exclusive(reason, retry_sec=LOCK_WAIT_SEC):
                self._changed_at = time.time()
                try:
                    # First, because a workflow that still runs in ComfyUI takes memory.
                    self._recover_jobs(report["recovered_jobs"])
                    self._llm_stopped = self._settle()
                    if max_jobs is not None:
                        self._drain(report, max_jobs)
                except ServiceError as exc:
                    report.update(ok=False, reason=str(exc))
                finally:
                    # Also on Ctrl-C and SIGTERM.
                    self._restore(report)
        except LockBusy as exc:
            return {"ok": False, "busy": True, "reason": str(exc)}
        return report

    # -- recovery ---------------------------------------------------------

    def _recover_jobs(self, recovered: list[dict[str, str]]) -> None:
        unfinished = self.store.unfinished()
        if unfinished and self.comfy is None:
            raise ServiceError("jobs were interrupted, but comfy.url is not configured")
        for job in unfinished:
            if job["prompt_id"]:
                self._cancel_prompt(job["prompt_id"])
                # ComfyUI may have finished it after the arbiter died.
                item = self.comfy.runner().finished(job["prompt_id"])
                if item is not None and job["status"] == "running":
                    self._finish(job, item)
                    recovered.append({"id": job["id"], "status": "done"})
                    continue
            if job["status"] == "cancelled":
                self.store.update(job["id"], prompt_id=None)
                continue
            if job["attempts"] < self.config.max_attempts:
                self.store.put_back(job["id"])
            else:  # it may be what brings us, or ComfyUI, down
                self.store.update(job["id"], preserve_cancelled=True, status="failed", error_json={
                    "error": f"interrupted while it was running ({job['attempts']} attempts)"})
            recovered.append({"id": job["id"],
                              "status": (self.store.get(job["id"]) or job)["status"]})

    def _cancel_prompt(self, prompt_id: str) -> None:
        """Cancel a prompt and wait for ComfyUI to let go of it."""
        client = self.comfy.runner()
        client.cancel_prompt(prompt_id)
        deadline = time.monotonic() + self.config.settle_sec
        while client.prompt_state(prompt_id) not in {"absent", "down"}:
            if time.monotonic() >= deadline:
                raise ServiceError("ComfyUI is still working on a cancelled workflow, "
                                   "or does not say whether it is")
            time.sleep(0.2)

    def _settle(self) -> bool:
        if not self.arbiter.yield_path.exists():
            return False
        if self.llm is None or self.llm.config.missing_for_control():
            raise ServiceError("a model server restart is owed, but the llm section of the "
                               "config is incomplete")
        try:
            return self.arbiter.settle_interrupted_yield()
        except ServiceError:
            raise
        except RuntimeError as exc:
            raise ServiceError(str(exc)) from exc

    def _restore(self, report: dict[str, Any]) -> None:
        """Start the model server again if a yield, ours or an older one, is open."""
        report["llm"] = "untouched"
        if not self.arbiter.yield_path.exists():
            return
        try:
            if not self._settle():
                report["llm"] = "already_running"
                return
            assert self.llm is not None
            need_gb = self.llm.config.memory_gb or 0.0
            if self.arbiter.restore(self.llm.config.start_timeout_sec, need_gb,
                                    settle_sec=self.config.settle_sec):
                report["llm"] = "restored"
                return
            why = refusal_reason(self.arbiter.monitor.read(), need_gb, 0, self.config.limits)
            why = why or "it did not become healthy; see llm.log in the state directory"
        except ServiceError as exc:
            why = str(exc)
        report.update(ok=False, llm="not_restored",
                      llm_reason=f"{why}. Run asma-arbiter recover to try again.")

    # -- jobs -------------------------------------------------------------

    def _drain(self, report: dict[str, Any], max_jobs: int) -> None:
        # Checked first, so that the model server is never stopped for nothing.
        while not max_jobs or len(report["jobs"]) < max_jobs:
            if self.store.counts().get("queued") and not self.comfy.reachable():
                report.update(ok=False, reason="ComfyUI is not reachable; jobs stay queued")
                return
            job = self.store.next_queued()
            if job is None:
                return
            stop = None  # why no further job is started
            try:
                workflow, need_gb = _order(job)
                stop = self._admit(need_gb)
                if stop is None:
                    stop = self._execute(job, workflow)
                else:
                    self.store.put_back(job["id"], count_attempt=False)
            except Unrunnable as exc:
                self.store.update(job["id"], preserve_cancelled=True, status="failed",
                                  error_json={"error": str(exc)})
            except BaseException:
                self._give_back(job)
                raise
            done = self.store.get(job["id"]) or job
            report["jobs"].append({"id": job["id"], "status": done["status"],
                                   "error": json.loads(done["error_json"] or "null")})
            self._changed_at = time.time()
            if done["status"] == "failed":
                report["ok"] = False
            if stop is not None:
                report.update(ok=False, reason=stop)
                return

    def _give_back(self, job: dict[str, Any]) -> None:
        """Interrupted by a signal or a service error: undo the claim."""
        current = self.store.get(job["id"]) or job
        if current["prompt_id"]:
            try:
                self._cancel_prompt(current["prompt_id"])
            except ServiceError:
                return  # it may still be running, so leave it to recovery
            self.store.update(job["id"], prompt_id=None)
        self.store.put_back(job["id"], count_attempt=False)

    def _admit(self, need_gb: float) -> Optional[str]:
        """Make room for a job. Returns why that was not possible, or None."""
        limits = self.config.limits
        never = too_large(need_gb, limits)
        if never is not None:
            raise Unrunnable(never)

        if self.llm is not None and not self._llm_stopped:
            # A model that is being loaded does not show in the memory data yet.
            deadline = time.monotonic() + self.llm.config.start_timeout_sec
            while self.llm.health()["status"] == "loading":
                if time.monotonic() >= deadline:
                    return "the model server is still loading"
                time.sleep(0.5)
                self._changed_at = time.time()

        def why_not(snapshot: MemorySnapshot) -> Optional[str]:
            if snapshot.readable and snapshot.ts_epoch < self._changed_at:
                return "no memory data newer than the last change"
            return refusal_reason(snapshot, need_gb, 0, limits)

        def settled() -> Optional[str]:
            return why_not(wait_until(self.arbiter.monitor, lambda s: why_not(s) is None,
                                      self.config.settle_sec))

        first = wait_until(self.arbiter.monitor,
                           lambda s: not s.readable or s.ts_epoch >= self._changed_at,
                           self.config.settle_sec)
        if why_not(first) is None:
            return None
        self.comfy.try_free()
        # ComfyUI unloads within moments or not at all, so do not wait for long.
        enough = time.time() + min(FREE_GRACE_SEC, self.config.settle_sec)
        reason = why_not(wait_until(
            self.arbiter.monitor, lambda s: why_not(s) is None or s.ts_epoch >= enough,
            self.config.settle_sec))
        if (reason is None or self.llm is None or self._llm_stopped
                or self.llm.config.yield_policy == "none"):
            return reason
        now = self.arbiter.monitor.read()
        if limits is None or undecidable(now, limits):
            return reason  # and the model server could not be started again either
        if why_not(now) is None:
            return None
        if now.ts_epoch < self._changed_at:
            return reason  # too old to decide whether the model server is in the way
        room = limits.hard_cap_gb - limits.overhead_gb
        used, model_gb = now.wired_projected_gb, self.llm.config.memory_gb or 0.0
        if used - model_gb + need_gb > room:
            return (f"{reason}; the model server was not stopped, because that would free only "
                    f"about {model_gb:g} GB")
        # What is in use now is about what will be in use once the model is back.
        if max(used, model_gb) > room:
            return (f"{reason}; the model server was not stopped, because it might not fit "
                    "again afterwards")
        outcome = self.arbiter.yield_llm(self.llm.config.yield_policy,
                                         idle_poll_interval=self.llm.config.idle_poll_sec)
        if outcome != "yielded":
            return f"{reason}; the model server was not stopped: {outcome}"
        self._llm_stopped = True
        self._changed_at = time.time()
        return settled()

    def _execute(self, job: dict[str, Any], workflow: dict[str, Any]) -> Optional[str]:
        """Run a job. Returns why no other job can follow it now, or None."""
        client = self.comfy.runner(
            stop_comfy=self.comfy.try_free,
            on_submit=lambda prompt_id: self.store.update(job["id"], prompt_id=prompt_id))
        try:
            item = client.run(workflow, job["kind"],
                              cancelled=lambda: self.store.is_cancelled(job["id"]))
        except WorkflowCancelled:
            pass
        except (RuntimeError, OSError, ValueError) as exc:
            if not self.comfy.reachable():
                # It may still be at work. The job stays "running", so that the next
                # run cancels it or takes over its result, as after a crash.
                return f"ComfyUI stopped answering ({exc}); the next run takes care of this job"
            self.store.update(job["id"], preserve_cancelled=True, status="failed",
                              error_json={"error": str(exc)})
        else:
            self._finish(job, item)
            return None
        # ComfyUI may still be working on it, and the next job must not run beside it.
        given_up = self.store.get(job["id"]) or job
        if given_up["prompt_id"]:
            try:
                self._cancel_prompt(given_up["prompt_id"])
            except ServiceError as exc:
                return str(exc)
        if given_up["status"] == "cancelled":
            self.store.update(job["id"], prompt_id=None)  # the cancel has been carried out
        return None

    def _finish(self, job: dict[str, Any], item: dict[str, Any]) -> None:
        self.store.update(job["id"], preserve_cancelled=True, status="done", progress=1.0,
                          prompt_id=None, artifacts_json=item.get("outputs") or {})


class Unrunnable(RuntimeError):
    """A job that cannot run, whatever else is running."""


def _order(job: dict[str, Any]) -> tuple[dict[str, Any], float]:
    """The workflow of a job and the memory it needs; anybody may have queued it."""
    try:
        params = parse_json(job["params_json"])
        workflow, need_gb = params["workflow"], float(params["need_gb"])
        if isinstance(workflow, dict) and math.isfinite(need_gb) and need_gb > 0:
            return workflow, need_gb
    except (KeyError, TypeError, ValueError, OverflowError):
        pass
    raise Unrunnable("the job has no valid workflow and need_gb")
