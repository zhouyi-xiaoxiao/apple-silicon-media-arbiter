"""ComfyUI workflow runner with hard and inactivity watchdogs."""
from __future__ import annotations

import json
import time
import urllib.error
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from .proc import http_json, process_cpu_seconds, refused


class WorkflowFailed(RuntimeError):
    """ComfyUI ran the workflow and reported an error."""


class WorkflowCancelled(RuntimeError):
    """The caller asked for the workflow to stop."""


class ComfyWorkflowRunner:
    """Submit, observe, and cancel workflows with conservative progress rules."""

    DEADLINES = {"image": 1800.0, "video": 14400.0, "audio": 3600.0}

    def __init__(self, base_url: str, output_dir: Optional[Path],
                 comfy_proc: Any = None, stop_comfy: Optional[Callable[[], None]] = None,
                 on_submit: Optional[Callable[[str], None]] = None,
                 inactivity_sec: float = 900.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.comfy_proc = comfy_proc
        self.stop_comfy = stop_comfy or (lambda: None)
        self.on_submit = on_submit or (lambda prompt_id: None)
        self.inactivity_sec = inactivity_sec

    def _outputs_signature(self) -> Optional[tuple[int, int]]:
        if self.output_dir is None:
            return None
        try:
            files = [p for p in self.output_dir.rglob("*") if p.is_file()]
            return len(files), sum(p.stat().st_size for p in files)
        except OSError:
            return None

    def prompt_state(self, prompt_id: str) -> str:
        """Return running, pending, absent, down (nothing listens), or unknown."""
        try:
            queue = http_json(f"{self.base_url}/queue", timeout=5)
            running = {str(item[1]) for item in queue["queue_running"]}
            pending = {str(item[1]) for item in queue["queue_pending"]}
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            return "down" if refused(exc) else "unknown"
        if prompt_id in running:
            return "running"
        return "pending" if prompt_id in pending else "absent"

    def finished(self, prompt_id: str) -> Optional[dict[str, Any]]:
        """Return the history entry of a prompt that succeeded, else None."""
        try:
            item = http_json(f"{self.base_url}/history/{prompt_id}", timeout=5)[prompt_id]
            return item if item["status"]["status_str"] == "success" else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def cancel_prompt(self, prompt_id: str) -> None:
        """Drop one prompt, without interrupting a prompt of somebody else."""
        for path, payload in (("queue", {"delete": [prompt_id]}),
                              ("interrupt", {"prompt_id": prompt_id})):
            # Older ComfyUI versions ignore the id and interrupt whatever runs.
            if path == "interrupt" and self.prompt_state(prompt_id) not in {"running", "unknown"}:
                continue
            try:
                http_json(f"{self.base_url}/{path}", method="POST", payload=payload, timeout=5)
            except (OSError, ValueError):
                pass

    def run(self, workflow: dict[str, Any], kind: str = "image",
            cancelled: Optional[Callable[[], bool]] = None) -> dict[str, Any]:
        if cancelled and cancelled():
            raise WorkflowCancelled("workflow cancelled before it was submitted")
        started = time.monotonic()
        deadline = self.DEADLINES.get(kind, self.DEADLINES["image"])
        # Recorded before it is sent: if this process dies in between, recovery
        # still knows which prompt to look for. ComfyUI versions that ignore a
        # caller's id answer with their own, which is then recorded instead.
        requested = str(uuid.uuid4())
        self.on_submit(requested)
        try:
            answer = http_json(f"{self.base_url}/prompt", method="POST",
                               payload={"prompt": workflow, "prompt_id": requested}, timeout=30)
            prompt_id = str(answer.get("prompt_id") or "") if isinstance(answer, dict) else ""
        except urllib.error.HTTPError:
            raise  # not accepted
        except (OSError, ValueError) as exc:
            if refused(exc):
                raise
            # The answer is lost, but the workflow may have been accepted. Look for
            # it like for any other; if ComfyUI does not know it, that fails below.
            prompt_id = requested
        if not prompt_id:
            raise RuntimeError("ComfyUI did not return prompt_id")
        if prompt_id != requested:
            self.on_submit(prompt_id)
        last_progress = started
        cpu_win_ts = started
        cpu_win_val = process_cpu_seconds(self.comfy_proc.pid) if self.comfy_proc else None
        last_signature = self._outputs_signature()
        last_queue_sig: Optional[str] = None
        errors = 0
        lost = 0
        while True:
            if cancelled and cancelled():
                self.cancel_prompt(prompt_id)
                raise WorkflowCancelled("workflow cancelled")
            if self.comfy_proc is not None and self.comfy_proc.poll() is not None:
                raise RuntimeError("ComfyUI exited while workflow was running")
            now = time.monotonic()
            if now - started >= deadline:
                self.cancel_prompt(prompt_id)
                self.stop_comfy()
                raise TimeoutError(f"{kind} workflow hard deadline exceeded ({int(deadline)}s)")
            if now - last_progress >= self.inactivity_sec:
                self.cancel_prompt(prompt_id)
                self.stop_comfy()
                raise TimeoutError("workflow inactivity timeout exceeded "
                                   f"({int(self.inactivity_sec)}s)")
            try:
                history = http_json(f"{self.base_url}/history/{prompt_id}", timeout=10)
                queue = http_json(f"{self.base_url}/queue", timeout=10)
                signature = self._outputs_signature()
                cpu = process_cpu_seconds(self.comfy_proc.pid) if self.comfy_proc else None
                queue_sig = json.dumps(queue, sort_keys=True, default=str) if isinstance(queue, dict) else None
                changed = history != {} and (history.get(prompt_id) or history) != {}
                if queue_sig is not None and last_queue_sig is not None and queue_sig != last_queue_sig:
                    changed = True
                if signature is not None and last_signature is not None and signature != last_signature:
                    changed = True
                if cpu is not None and cpu_win_val is not None and now - cpu_win_ts >= 15.0:
                    cpu_rate = (cpu - cpu_win_val) / max(1.0, now - cpu_win_ts)
                    if cpu_rate >= 0.10:
                        changed = True
                    cpu_win_ts = now
                    cpu_win_val = cpu
                elif cpu is not None and cpu_win_val is None:
                    cpu_win_ts = now
                    cpu_win_val = cpu
                if changed:
                    last_progress = now
                if signature is not None:
                    last_signature = signature
                if queue_sig is not None:
                    last_queue_sig = queue_sig
                item = history.get(prompt_id) if isinstance(history, dict) else None
                if item and (item.get("status") or {}).get("status_str") == "error":
                    raise WorkflowFailed("ComfyUI reported an error for this workflow")
                if item and item.get("outputs") is not None:
                    return item
                if isinstance(queue, dict) and queue.get("status", {}).get("status_str") == "success":
                    return item or queue
                errors = 0
                # Neither finished nor queued: ComfyUI was restarted. Allow a few
                # polls, because a prompt leaves the queue before it is in history.
                known = item or not isinstance(queue, dict) or "queue_running" not in queue or any(
                    str(entry[1]) == prompt_id
                    for entry in queue["queue_running"] + queue.get("queue_pending", []))
                lost = 0 if known else lost + 1
                if lost >= 5:
                    raise WorkflowFailed("ComfyUI no longer knows this workflow")
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                errors += 1
                if errors >= 15:
                    self.stop_comfy()
                    raise RuntimeError("15 consecutive ComfyUI HTTP errors")
            time.sleep(1.0)
