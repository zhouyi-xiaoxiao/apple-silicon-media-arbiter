"""LLM health, coordination, wedged-slot, and restart watchdog."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from .lockfile import is_active_marker, atomic_write_json
from .proc import http_json, process_cpu_seconds, run_bytes


class LLMWatchdog:
    """Bounded health watchdog with half-open restart circuit breaker."""

    def __init__(self, config: Optional[Path] = None) -> None:
        self.config = Path(config or Path.home() / ".asma" / "watchdog.json")
        self.state_path = self.config.with_name("watchdog_state.json")
        self.switch_lock = self.config.with_name("model_switch.lock")
        self.yield_path = self.config.with_name("yield.json")
        self.state = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return {"restart_timestamps": [], "consecutive_fails": 0}

    def _save(self) -> None:
        atomic_write_json(self.state_path, self.state)

    def coordination_state(self) -> Optional[str]:
        now = time.time()
        if is_active_marker(self.switch_lock, now, 60, 7200):
            try:
                marker = json.loads(self.switch_lock.read_text(encoding="utf-8"))
                return "yielded" if marker.get("reason") == "yield_llm" else "switching"
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                return "switching"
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

    def probe(self, health_url: str = "http://127.0.0.1:18080/health") -> dict[str, Any]:
        try:
            data = http_json(health_url, timeout=10)
            if data.get("status") == "loading" or data.get("status") == 503:
                since = float(self.state.get("loading_since") or time.time())
                self.state["loading_since"] = since
                self._save()
                if time.time() - since > 300:
                    return {"healthy": False, "reason": "loading timeout"}
                return {"healthy": False, "loading": True}
            self.state.pop("loading_since", None)
            self.state["consecutive_fails"] = 0
            self.state["degraded"] = False
            self.state["next_retry"] = 0.0
            self._save()
            return {"healthy": data.get("status") == "ok"}
        except Exception as exc:
            self.state.pop("loading_since", None)
            self.state["consecutive_fails"] = int(self.state.get("consecutive_fails", 0)) + 1
            self._save()
            return {"healthy": False, "reason": str(exc)}

    def restart_allowed(self) -> bool:
        now = time.time()
        recent = [float(ts) for ts in self.state.get("restart_timestamps", []) if now - float(ts) < 3600]
        if len(recent) >= 6:
            next_retry = float(self.state.get("next_retry") or 0.0)
            if not self.state.get("degraded") or now < next_retry:
                if not self.state.get("degraded"):
                    self.state["next_retry"] = now + 900.0
                self.state["degraded"] = True
                self.state["restart_timestamps"] = recent
                self._save()
                return False
            self.state["next_retry"] = now + 900.0
        recent.append(now)
        self.state["restart_timestamps"] = recent
        self.state.pop("loading_since", None)
        self._save()
        return True

    def run_once(self) -> dict[str, Any]:
        coordination = self.coordination_state()
        if coordination:
            return {"healthy": False, "state": coordination}
        result = self.probe()
        if result.get("loading"):
            return result
        if not result.get("healthy") and self.coordination_state() is None and self.restart_allowed():
            run_bytes(["launchctl", "kickstart", "-k", f"gui/{os.getuid()}/asma-llm"], timeout=10)
            result["restarted"] = True
        return result


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="asma-watchdog")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    watchdog = LLMWatchdog(args.config)
    print(json.dumps(watchdog.run_once() if args.once else watchdog.probe(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
