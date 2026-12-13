"""ComfyUI workflow runner with hard and inactivity watchdogs."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from .proc import http_json, process_cpu_seconds


class ComfyWorkflowRunner:
    """Submit, observe, and cancel workflows with conservative progress rules."""

    DEADLINES = {"image": 1800.0, "video": 14400.0, "audio": 3600.0}

    def __init__(self, base_url: str, output_dir: Path,
                 comfy_proc: Any = None, stop_comfy: Optional[Callable[[], None]] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.output_dir = Path(output_dir)
        self.comfy_proc = comfy_proc
        self.stop_comfy = stop_comfy or (lambda: None)

    def _outputs_signature(self) -> Optional[tuple[int, int]]:
        try:
            files = [p for p in self.output_dir.rglob("*") if p.is_file()]
            return len(files), sum(p.stat().st_size for p in files)
        except OSError:
            return None

    def _interrupt(self, prompt_id: str) -> None:
        try:
            http_json(f"{self.base_url}/interrupt", method="POST", payload={}, timeout=5)
        except Exception:
            pass
        try:
            http_json(f"{self.base_url}/queue", method="POST",
                      payload={"delete": [prompt_id]}, timeout=5)
        except Exception:
            pass

    def run(self, workflow: dict[str, Any], kind: str = "image",
            cancelled: Optional[Callable[[], bool]] = None) -> dict[str, Any]:
        started = time.monotonic()
        deadline = self.DEADLINES.get(kind, self.DEADLINES["image"])
        prompt = http_json(f"{self.base_url}/prompt", method="POST",
                           payload={"prompt": workflow}, timeout=30)
        prompt_id = str(prompt.get("prompt_id", ""))
        if not prompt_id:
            raise RuntimeError("ComfyUI did not return prompt_id")
        last_progress = started
        cpu_win_ts = started
        cpu_win_val = process_cpu_seconds(self.comfy_proc.pid) if self.comfy_proc else None
        last_signature = self._outputs_signature()
        last_queue_sig: Optional[str] = None
        errors = 0
        while True:
            if cancelled and cancelled():
                self._interrupt(prompt_id)
                raise RuntimeError("workflow cancelled")
            if self.comfy_proc is not None and self.comfy_proc.poll() is not None:
                raise RuntimeError("ComfyUI exited while workflow was running")
            now = time.monotonic()
            if now - started >= deadline:
                self._interrupt(prompt_id)
                self.stop_comfy()
                raise TimeoutError(f"{kind} workflow hard deadline exceeded ({int(deadline)}s)")
            if now - last_progress >= 900.0:
                self._interrupt(prompt_id)
                self.stop_comfy()
                raise TimeoutError("workflow inactivity timeout exceeded (900s)")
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
                if item and item.get("outputs") is not None:
                    return item
                if isinstance(queue, dict) and queue.get("status", {}).get("status_str") == "success":
                    return item or queue
                errors = 0
            except (urllib.error.URLError, TimeoutError, ValueError, OSError):
                errors += 1
                if errors >= 15:
                    self.stop_comfy()
                    raise RuntimeError("15 consecutive ComfyUI HTTP errors")
            time.sleep(1.0)
