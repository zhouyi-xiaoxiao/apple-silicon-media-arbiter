"""Run queued ComfyUI jobs, borrowing the model server's memory when needed."""
from __future__ import annotations

import contextlib
import json
import time
from typing import Any, Optional

from .comfy_watchdog import WorkflowCancelled
from .config import ArbiterConfig, ConfigError
from .lockfile import LockBusy
from .memory import MemorySnapshot, refusal_reason, wait_until
from .services import ServiceError, connect
from .store import SQLiteJobStore


# How long ComfyUI gets to unload its models before the model server is stopped.
FREE_GRACE_SEC = 3.0


class JobRunner:
    """One pass over the queue, under the lock.

    The kernel drops the lock when its holder dies. Whoever gets it next can
    therefore treat every job still marked ``running``, and any ``yield.json``,
    as left over from a process that no longer exists.
    """

    def __init__(self, config: ArbiterConfig, store: SQLiteJobStore) -> None:
        if config.comfy is None:
            raise ConfigError("comfy.url is not configured")
        if config.llm is not None and config.llm.yield_policy != "none":
            missing = config.llm.missing_for_control()
            if missing:
                raise ConfigError(f"not configured: {', '.join(missing)} "
                                  '(or set llm.yield_policy to "none")')
        self.config = config
        self.store = store
        self.arbiter, self.llm, comfy = connect(config)
        assert comfy is not None
        self.comfy = comfy
        self._llm_stopped = False
        # Memory data from before this moment no longer describes the machine.
        self._changed_at = 0.0

    # -- entry points -----------------------------------------------------

    def run(self, max_jobs: int = 0) -> dict[str, Any]:
        """Recover if needed, run queued jobs, and restore the model server."""
        return self._session("media_run", max_jobs)

    def recover(self) -> dict[str, Any]:
        """Clean up after a process that died, without running jobs."""
        return self._session("recovery", None)

    def _session(self, reason: str, max_jobs: Optional[int]) -> dict[str, Any]:
        report: dict[str, Any] = {"ok": True, "jobs": [], "recovered_jobs": []}
        try:
            with self.arbiter.exclusive(reason, retry_sec=1.0):
                try:
                    self._llm_stopped = self._settle()
                    self._recover_jobs(report["recovered_jobs"])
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
        for job in self.store.unfinished():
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
            recovered.append({"id": job["id"], "status": self._retry_or_fail(
                job, "the arbiter stopped while this job was running")})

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

    def _retry_or_fail(self, job: dict[str, Any], why: str) -> str:
        """Queue a job again, but not forever: it may be what brings us down."""
        if job["attempts"] < self.config.max_attempts:
            self.store.put_back(job["id"])
        else:
            self.store.update(job["id"], preserve_cancelled=True, status="failed",
                              error_json={"error": f"{why} ({job['attempts']} attempts)"})
        return str((self.store.get(job["id"]) or job)["status"])

    def _settle(self) -> bool:
        if not self.arbiter.yield_path.exists():
            return False
        if self.llm is None or self.llm.config.missing_for_control():
            raise ServiceError("a model server restart is owed, but the llm section of the "
                               "config is incomplete")
        return self.arbiter.settle_interrupted_yield()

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
            reason = None
            try:
                params = json.loads(job["params_json"])
                reason = self._admit(params["need_gb"])
                if reason is None:
                    self._execute(job, params["workflow"])
            except NeverFits as exc:
                self.store.update(job["id"], preserve_cancelled=True, status="failed",
                                  error_json={"error": str(exc)})
            except BaseException:
                self._give_back(job)
                raise
            if reason is not None:
                self.store.put_back(job["id"], count_attempt=False)
            done = self.store.get(job["id"]) or job
            report["jobs"].append({"id": job["id"], "status": done["status"],
                                   "error": json.loads(done["error_json"] or "null")})
            self._changed_at = time.time()
            if done["status"] == "failed":
                report["ok"] = False
            if reason is not None or done["status"] == "queued":
                report.update(ok=False, reason=reason or "ComfyUI went away; the job stays queued")
                return

    def _give_back(self, job: dict[str, Any]) -> None:
        """Interrupted by a signal or a service error: undo the claim."""
        current = self.store.get(job["id"]) or job
        if current["prompt_id"]:
            with contextlib.suppress(ServiceError):
                self._cancel_prompt(current["prompt_id"])
        self.store.put_back(job["id"], count_attempt=False)

    def _admit(self, need_gb: float) -> Optional[str]:
        """Make room for a job. Returns why that was not possible, or None."""
        limits = self.config.limits
        if limits is not None and need_gb + limits.overhead_gb > limits.hard_cap_gb:
            raise NeverFits(f"{need_gb:g} GB + {limits.overhead_gb:g} GB overhead can never "
                            f"fit under {limits.hard_cap_gb:g} GB")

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
        if reason is None or self.llm is None or self._llm_stopped:
            return reason
        now = self.arbiter.monitor.read()
        if not now.readable or limits is None:
            return reason  # stopping the model server would not make it readable
        # What is in use now is about what will be in use once the model is back.
        comeback = max(now.wired_projected_gb, self.llm.config.memory_gb or 0.0)
        if comeback + limits.overhead_gb > limits.hard_cap_gb:
            return (f"{reason}; the model server was not stopped, because it might not fit "
                    "again afterwards")
        outcome = self.arbiter.yield_llm(self.llm.config.yield_policy,
                                         idle_poll_interval=self.llm.config.idle_poll_sec)
        if outcome != "yielded":
            return f"{reason}; the model server was not stopped: {outcome}"
        self._llm_stopped = True
        self._changed_at = time.time()
        return settled()

    def _execute(self, job: dict[str, Any], workflow: dict[str, Any]) -> None:
        client = self.comfy.runner(
            stop_comfy=self.comfy.try_free,
            on_submit=lambda prompt_id: self.store.update(job["id"], prompt_id=prompt_id))
        try:
            item = client.run(workflow, job["kind"],
                              cancelled=lambda: self.store.is_cancelled(job["id"]))
        except WorkflowCancelled:
            self.store.update(job["id"], prompt_id=None)
            return
        except (RuntimeError, OSError, ValueError) as exc:
            if self.comfy.reachable():
                self.store.update(job["id"], preserve_cancelled=True, status="failed",
                                  error_json={"error": str(exc)})
            else:
                self._retry_or_fail(job, f"ComfyUI stopped answering: {exc}")
            return
        self._finish(job, item)

    def _finish(self, job: dict[str, Any], item: dict[str, Any]) -> None:
        self.store.update(job["id"], preserve_cancelled=True, status="done", progress=1.0,
                          artifacts_json=item.get("outputs") or {})


class NeverFits(RuntimeError):
    """A job is larger than the hard cap, whatever else is running."""

