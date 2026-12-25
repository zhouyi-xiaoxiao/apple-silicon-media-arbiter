"""LLM health, coordination, wedged-slot, and restart watchdog."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

from .config import (ArbiterConfig, ConfigError, default_state_dir, named_config,
                     resolve_state_dir)
from .lockfile import (LockBusy, atomic_write_json, is_active_marker, lock_is_held,
                       read_marker)
from .proc import health_status, http_json, process_cpu_seconds, refused


DEFAULT_HEALTH_URL = "http://127.0.0.1:8080/health"  # llama-server's default port


class LLMWatchdog:
    """Bounded health watchdog with half-open restart circuit breaker.

    It restarts the server only through ``llm.start`` and ``llm.stop`` from the
    config file. Without them it reports what it sees and does nothing.
    """

    # A server that answers slowly, or with an error, gets this many chances; one
    # that refuses connections is restarted at once.
    MAX_SILENT_PROBES = 3
    MAX_RESTARTS_PER_HOUR = 6
    DEGRADED_RETRY_SEC = 900.0

    def __init__(self, config: Optional[Path] = None, state_dir: Optional[Path] = None) -> None:
        self.config = named_config(config) or default_state_dir() / "config.json"
        self.settings: Optional[ArbiterConfig] = None
        if self.config.exists():
            self.settings = ArbiterConfig.load(self.config, state_dir=state_dir)
            self.state_dir = self.settings.state_dir
        else:
            self.state_dir = resolve_state_dir(self.config, {}, state_dir)
        self.state_path = self.state_dir / "watchdog_state.json"
        self.switch_lock = self.state_dir / "model_switch.lock"
        self.yield_path = self.state_dir / "yield.json"
        self.state = self._load()

    def _load(self) -> dict[str, Any]:
        return read_marker(self.state_path) or {"restart_timestamps": [], "consecutive_fails": 0}

    def _save(self) -> None:
        atomic_write_json(self.state_path, self.state)

    def coordination_state(self) -> Optional[str]:
        # The flock counts, not the age of the marker: a long video job is still
        # an active yield after two hours, and so is one on a machine that slept.
        now = time.time()
        held = lock_is_held(self.switch_lock)
        marker = read_marker(self.switch_lock) or {}
        # A marker that follows the flock protocol means nothing without the flock.
        if held or (marker.get("protocol") != "flock"
                    and is_active_marker(self.switch_lock, now, 60, 7200)):
            return "yielded" if marker.get("reason") in {"yield_llm", "media_run"} else "switching"
        if is_active_marker(self.yield_path, now, 120, 7200):
            return "yielded"
        return None

    @staticmethod
    def wedged_slots(next_token: Any, previous_cpu: Optional[float], pid: int,
                     min_cpu_delta: float = 0.01) -> bool:
        """Detect decoded-token activity without treating probe failure as idle."""
        decoded = 0
        if isinstance(next_token, list):
            decoded = sum(int(item.get("n_decoded", 0)) for item in next_token if isinstance(item, dict))
        elif isinstance(next_token, dict):
            decoded = int(next_token.get("n_decoded", 0))
        current = process_cpu_seconds(pid)
        if current is None or previous_cpu is None:
            return False
        return decoded > 0 and current - previous_cpu < min_cpu_delta

    def probe(self, health_url: Optional[str] = None) -> dict[str, Any]:
        llm = self.settings.llm if self.settings else None
        url = health_url or (llm.health_url if llm else DEFAULT_HEALTH_URL)
        try:
            status = health_status(lambda: http_json(url, timeout=10))
            if status == "unknown":
                raise ConnectionError("the server answers, but does not report status ok")
        except Exception as exc:
            self.state.pop("loading_since", None)
            self.state["consecutive_fails"] = int(self.state.get("consecutive_fails", 0)) + 1
            self._save()
            return {"healthy": False, "down": refused(exc), "reason": str(exc)}
        if status == "loading":
            since = float(self.state.get("loading_since") or time.time())
            self.state["loading_since"] = since
            self._save()
            if time.time() - since > (llm.start_timeout_sec if llm else 300.0):
                return {"healthy": False, "reason": "loading timeout"}
            return {"healthy": False, "loading": True}
        self.state.pop("loading_since", None)
        self.state.update(consecutive_fails=0, degraded=False, next_retry=0.0)
        self._save()
        return {"healthy": True}

    def restart_allowed(self) -> bool:
        """Count a restart, or refuse it.

        After six in an hour the watchdog counts as degraded. From then until a
        probe finds the server healthy, it gets one attempt every 15 minutes.
        """
        now = time.time()
        recent = [float(ts) for ts in self.state.get("restart_timestamps", []) if now - float(ts) < 3600]
        was_degraded = bool(self.state.get("degraded"))
        if was_degraded:
            allowed = now >= float(self.state.get("next_retry") or 0.0)
        else:
            allowed = len(recent) < self.MAX_RESTARTS_PER_HOUR
            self.state["degraded"] = not allowed
        if allowed == was_degraded:  # just became degraded, or used up an attempt
            self.state["next_retry"] = now + self.DEGRADED_RETRY_SEC
        if allowed:
            recent.append(now)
            self.state["consecutive_fails"] = 0
            self.state.pop("loading_since", None)
        self.state["restart_timestamps"] = recent
        self._save()
        return allowed

    def run_once(self) -> dict[str, Any]:
        coordination = self.coordination_state()
        if coordination:
            return {"healthy": False, "state": coordination}
        result = self.probe()
        if result.get("loading") or result.get("healthy"):
            return result
        llm = self.settings.llm if self.settings else None
        if llm is None or llm.missing_for_control():
            result.update(restarted=False, restart_skipped="llm.start, llm.stop and "
                          f"llm.memory_gb are not all set in {self.config.name}")
            return result
        if result.get("down") is False and self.state["consecutive_fails"] < self.MAX_SILENT_PROBES:
            result.update(restarted=False, restart_skipped="waiting for more failed probes")
            return result
        return self._restart(result)

    def _restart(self, result: dict[str, Any]) -> dict[str, Any]:
        # Imported here so that plain probing does not need the services.
        from .services import ServiceError, connect
        assert self.settings is not None and self.settings.llm is not None
        arbiter, llm, _ = connect(self.settings)
        assert llm is not None
        try:
            # A yield or switch that began after the check above wins.
            with arbiter.exclusive("watchdog_restart", retry_sec=0.5):
                if llm.health()["healthy"]:
                    return {"healthy": True}
                why = arbiter.why_not_restart(llm.config.memory_gb or 0.0)
                if why is None and not self.restart_allowed():
                    why = "too many restarts in an hour; trying every 15 minutes"
                if why:
                    result.update(restarted=False, restart_skipped=why)
                    return result
                result["restarted"] = arbiter.restart(
                    llm.config.start_timeout_sec, llm.config.memory_gb or 0.0,
                    "watchdog", self.settings.settle_sec)
                if result["restarted"]:
                    return {"healthy": True, "restarted": True}
                result["restart_failed"] = ("the model does not fit in memory now, or did "
                                            "not become healthy")
        except LockBusy:
            return {"healthy": False, "state": "switching"}
        except ServiceError as exc:
            result.update(restarted=False, restart_failed=str(exc))
        return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="asma-watchdog")
    parser.add_argument("--once", action="store_true",
                        help="probe and, if the server is down, restart it; "
                        "without this option only probe")
    parser.add_argument("--config", type=Path, help="JSON config (default: ~/.asma/config.json)")
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        named = named_config(args.config)
        if named and not named.exists():
            raise ConfigError(f"config file not found: {named}")
        watchdog = LLMWatchdog(args.config, args.state_dir)
        result = watchdog.run_once() if args.once else watchdog.probe()
    except ConfigError as exc:
        print(f"asma-watchdog: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"asma-watchdog: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
