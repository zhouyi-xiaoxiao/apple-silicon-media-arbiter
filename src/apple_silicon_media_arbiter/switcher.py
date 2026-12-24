"""Transactional model profile switcher."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from .arbiter import MediaArbiter
from .config import ArbiterConfig, ConfigError, default_state_dir, named_config
from .lockfile import LockBusy, atomic_write_json
from .memory import MemoryLimits, MemoryMonitor
from .services import ServiceError, connect


class ProfileSwitcher:
    """Stop the model server and start it with another profile, or roll back.

    By default the ``llm`` section of the config file provides the commands.
    Pass ``health``, ``stop`` and ``start`` together to supply your own.
    """

    def __init__(self, config_path: Path, state_dir: Optional[Path] = None,
                 health: Optional[Callable[[], dict[str, Any]]] = None,
                 stop: Optional[Callable[[], None]] = None,
                 start: Optional[Callable[[dict[str, Any]], None]] = None,
                 monitor: Optional[MemoryMonitor] = None,
                 limits: Optional[MemoryLimits] = None,
                 retry_sec: float = 30.0) -> None:
        self.config_path = Path(config_path)
        self.state_dir = state_dir
        self.health = health
        self.stop = stop
        self.start = start
        self.monitor = monitor
        self.limits = limits
        self.retry_sec = retry_sec

    def config(self) -> dict[str, Any]:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read config file {self.config_path}: {exc}") from None
        if not isinstance(data, dict) or not isinstance(data.get("profiles", {}), dict):
            raise ConfigError("the config file must contain an object with a profiles object")
        return data

    def list_profiles(self) -> dict[str, Any]:
        cfg = self.config()
        return {"active_profile": cfg.get("active_profile"), "profiles": cfg.get("profiles", {})}

    def use(self, profile: str, force: bool = False) -> dict[str, Any]:
        cfg = self.config()
        profiles = cfg.get("profiles", {})
        if not isinstance(profiles.get(profile), dict):
            return {"ok": False, "error": "target profile is missing", "code": "invalid"}
        previous = cfg.get("active_profile")
        if not force and previous and previous not in profiles:
            return {"ok": False, "error": "previous profile is missing", "code": "invalid"}
        settings = ArbiterConfig.load(self.config_path, state_dir=self.state_dir)
        own_hooks = None not in (self.health, self.stop, self.start)
        if own_hooks:
            arbiter = MediaArbiter(
                self.monitor or settings.monitor(), settings.state_dir,
                limits=self.limits or settings.limits, llm_health=self.health,
                stop_llm=self.stop, start_llm=lambda: self._start_active())
        else:
            arbiter, llm, _ = connect(settings)
            missing = [name for name, value in (
                ("llm", llm), ("llm.stop", llm and llm.config.stop),
                (f"llm.start or profiles.{profile}.start",
                 llm and (cfg["llm"].get("start") or profiles[profile].get("start")))) if not value]
            if missing:
                return {"ok": False, "error": f"not configured: {', '.join(missing)}",
                        "code": "not_configured"}
        if self._memory_gb(cfg, profile) is None:
            return {"ok": False, "error": f"profiles.{profile}.memory_gb is not set",
                    "code": "not_configured"}

        def activate(name: str) -> bool:
            # The choice is on disk before the old model stops, so recovery after
            # a crash starts the chosen model.
            cfg["active_profile"] = name
            cfg["model_name"] = profiles[name].get("model_name", name)
            atomic_write_json(self.config_path, cfg)
            timeout, settle = 135.0, settings.settle_sec
            if not own_hooks:
                current = ArbiterConfig.load(self.config_path, state_dir=self.state_dir).llm
                assert current is not None and llm is not None
                llm.config, timeout = current, current.start_timeout_sec
            return arbiter.restart(timeout, float(self._memory_gb(cfg, name) or 0.0),
                                   "profile_switch", settle)

        try:
            with arbiter.exclusive("profile_switch", self.retry_sec):
                try:
                    if activate(profile):
                        return {"ok": True, "profile": profile, "state": "verified"}
                    error = "the model does not fit in memory now, or did not become healthy"
                except ServiceError as exc:
                    error = str(exc)
                if (previous in profiles and previous != profile
                        and self._memory_gb(cfg, previous) is not None):
                    try:
                        if activate(previous):
                            return {"ok": False, "error": error, "state": "rolled_back"}
                    except ServiceError as exc:
                        error = f"{error}; rollback: {exc}"
                return {"ok": False, "error": error, "state": "degraded"}
        except LockBusy as exc:
            return {"ok": False, "error": str(exc), "code": "busy"}

    def _start_active(self) -> None:
        cfg = self.config()
        assert self.start is not None
        self.start(cfg["profiles"][cfg["active_profile"]])

    @staticmethod
    def _memory_gb(cfg: dict[str, Any], profile: str) -> Optional[float]:
        own = cfg["profiles"][profile].get("memory_gb")
        return own if own is not None else (cfg.get("llm") or {}).get("memory_gb")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="asma-switch")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="JSON config (default: ~/.asma/config.json)")
    common.add_argument("--state-dir", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", parents=[common], help="show the configured profiles")
    use = sub.add_parser("use", parents=[common],
                         help="restart the model server with a profile, without waiting for idle")
    use.add_argument("profile")
    use.add_argument("--force", action="store_true",
                     help="switch even if the previous profile no longer exists")
    use.add_argument("--json", action="store_true", help="accepted for compatibility")
    args = parser.parse_args(argv)
    switcher = ProfileSwitcher(named_config(args.config) or default_state_dir() / "config.json",
                               args.state_dir)
    try:
        result = (switcher.list_profiles() if args.command == "list"
                  else switcher.use(args.profile, args.force))
    except ConfigError as exc:
        print(f"asma-switch: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok", True) else (5 if result.get("code") == "busy" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
