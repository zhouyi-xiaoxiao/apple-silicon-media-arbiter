"""The model server and ComfyUI, as described in the configuration file."""
from __future__ import annotations

import subprocess
import time
import urllib.error
from pathlib import Path
from typing import Any, Optional

from .arbiter import MediaArbiter
from .comfy_watchdog import ComfyWorkflowRunner
from .config import ArbiterConfig, ComfyConfig, LLMConfig
from .proc import http_json, refused, run_bytes


class ServiceError(RuntimeError):
    """A configured service did not do what it was asked to do."""


class LLMService:
    """Observe, stop and start the model server through configured commands."""

    def __init__(self, config: LLMConfig, log_path: Path) -> None:
        self.config = config
        self.log_path = Path(log_path)
        self._process: Optional[subprocess.Popen[bytes]] = None

    def health(self) -> dict[str, Any]:
        """Report status ok, loading, down, failed or unknown, and busy slots.

        ``busy_slots`` is None when it cannot be determined. That is not the
        same as idle, and the arbiter does not treat it as idle.
        """
        status = self._status()
        busy = self._busy_slots() if status == "ok" else None
        return {"status": status, "healthy": status == "ok", "busy_slots": busy}

    def _status(self) -> str:
        try:
            data = http_json(self.config.health_url, timeout=5)
        except urllib.error.HTTPError as exc:
            return "loading" if exc.code == 503 else "unknown"
        except ValueError:
            return "ok"  # a 2xx answer that is not JSON
        except OSError as exc:
            if not refused(exc):
                return "unknown"
            exited = self._process.poll() if self._process is not None else None
            return "failed" if exited not in (None, 0) else "down"
        status = data.get("status", "ok") if isinstance(data, dict) else "ok"
        if status == "ok":
            return "ok"
        return "loading" if str(status).startswith("loading") else "unknown"

    def _busy_slots(self) -> Optional[int]:
        if self.config.slots_url is None:
            return None
        try:
            slots = http_json(self.config.slots_url, timeout=5)
            if not isinstance(slots, list) or not slots:
                return None
            flags = [slot["is_processing"] for slot in slots]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        return sum(flags) if all(isinstance(flag, bool) for flag in flags) else None

    def stop(self) -> None:
        """Run the stop command and wait until nothing listens any more."""
        if not self.config.stop:
            raise ServiceError("llm.stop is not configured")
        code, _, error = run_bytes(self.config.stop, timeout=self.config.stop_timeout_sec)
        deadline = time.monotonic() + self.config.stop_timeout_sec
        while self._status() not in {"down", "failed"}:
            if time.monotonic() >= deadline:
                raise ServiceError("the model server still answers after llm.stop "
                                   f"(exit code {code}) {error.strip()[-200:]}".rstrip())
            time.sleep(0.2)

    def start(self) -> None:
        """Launch the start command, detached, without waiting for the model.

        The command may stay in the foreground (a server) or return at once
        (``launchctl``). It gets its own session, so it outlives this process.
        """
        if not self.config.start:
            raise ServiceError("llm.start is not configured")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.log_path, "ab") as log:
                self._process = subprocess.Popen(
                    self.config.start, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    start_new_session=True)
        except OSError as exc:
            raise ServiceError(f"cannot run llm.start: {exc}") from exc


class ComfyService:
    """The few ComfyUI calls the arbiter needs."""

    def __init__(self, config: ComfyConfig) -> None:
        self.config = config

    def runner(self, **options: Any) -> ComfyWorkflowRunner:
        # Over HTTP alone a long sampling step shows no progress, so only the
        # deadline for the kind of job applies, not the inactivity timeout.
        return ComfyWorkflowRunner(self.config.url, self.config.output_dir,
                                   inactivity_sec=float("inf"), **options)

    def reachable(self) -> bool:
        """Whether ComfyUI answers. Slow is not absent: it may be loading a model."""
        for attempt in range(3):
            try:
                http_json(f"{self.config.url}/queue", timeout=10)
                return True
            except ValueError:
                return False
            except OSError as exc:
                if refused(exc):
                    return False
                time.sleep(attempt)
        return False

    def free(self) -> None:
        """Ask ComfyUI to unload its models; it does so once it is idle."""
        try:
            http_json(f"{self.config.url}/free", method="POST",
                      payload={"unload_models": True, "free_memory": True}, timeout=10)
        except ValueError:
            pass  # the answer has no JSON body
        except OSError as exc:
            if not refused(exc):
                raise ServiceError(f"ComfyUI did not accept the request to free memory: {exc}") from exc

    def try_free(self) -> None:
        """Like ``free``; the memory check that follows shows whether it worked."""
        try:
            self.free()
        except ServiceError:
            pass


def connect(config: ArbiterConfig) -> tuple[MediaArbiter, Optional[LLMService],
                                            Optional[ComfyService]]:
    """Build an arbiter whose hooks use the configured services."""
    llm = LLMService(config.llm, config.state_dir / "llm.log") if config.llm else None
    comfy = ComfyService(config.comfy) if config.comfy else None
    arbiter = MediaArbiter(
        config.monitor(), config.state_dir, limits=config.limits,
        stop_comfy=comfy.try_free if comfy else None,
        llm_health=llm.health if llm else None,
        stop_llm=llm.stop if llm else None,
        start_llm=llm.start if llm else None)
    return arbiter, llm, comfy
