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
from .proc import parse_json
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
            data = parse_json(self.config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read config file {self.config_path}: {exc}") from None
        if (not isinstance(data, dict) or not isinstance(data.get("profiles", {}), dict)
                or not isinstance(data.get("active_profile") or "", str)):
            raise ConfigError("the config file must contain an object, with profiles as an "
                              "object and active_profile as a string")
        return data

    def list_profiles(self) -> dict[str, Any]:
        cfg = self.config()
        return {"active_profile": cfg.get("active_profile"), "profiles": cfg.get("profiles", {})}

    def use(self, profile: str, force: bool = False) -> dict[str, Any]:
        refusal = self._refusal(profile, force)
        if refusal is not None:
            return refusal
        try:
            with self._connect(profile)[0].exclusive("profile_switch", self.retry_sec):
                # Whoever held the lock before may have changed the file.
                return self._refusal(profile, force) or self._switch(profile)
        except LockBusy as exc:
            return {"ok": False, "error": str(exc), "code": "busy"}

    def _connect(self, profile: str) -> tuple[MediaArbiter, ArbiterConfig, Optional[float]]:
        """An arbiter and settings as if *profile* were active, and the memory it needs."""
        settings = ArbiterConfig.load(self.config_path, state_dir=self.state_dir,
                                      active_profile=profile)
        entry, start = settings.profiles[profile], self.start
        need_gb = entry["memory_gb"] or (settings.llm.memory_gb if settings.llm else None)
        if self.health is None or self.stop is None or start is None:
            return connect(settings)[0], settings, need_gb
        return MediaArbiter(
            self.monitor or settings.monitor(), settings.state_dir,
            limits=self.limits or settings.limits, llm_health=self.health,
            stop_llm=self.stop, start_llm=lambda: start(entry)), settings, need_gb

    def _refusal(self, profile: str, force: bool) -> Optional[dict[str, Any]]:
        """Whatever can be known to go wrong before anything is changed."""
        def refuse(error: str, code: str) -> dict[str, Any]:
            return {"ok": False, "error": error, "code": code}

        cfg = self.config()
        profiles, previous = cfg.get("profiles", {}), cfg.get("active_profile")
        if not isinstance(profiles.get(profile), dict):
            return refuse("target profile is missing", "invalid")
        if not force and previous and previous not in profiles:
            return refuse("previous profile is missing", "invalid")
        arbiter, settings, need_gb = self._connect(profile)
        missing = [] if need_gb is not None else [f"profiles.{profile}.memory_gb"]
        if None in (self.health, self.stop, self.start):
            missing = settings.llm.missing_for_control() if settings.llm else ["llm"]
        if missing or need_gb is None:
            return refuse(f"not configured: {', '.join(missing)} (start and memory_gb can be "
                          "set for each profile)", "not_configured")
        why = arbiter.why_not_restart(need_gb)
        return refuse(f"{why}; the model server was left alone", "refused") if why else None

    def _switch(self, profile: str) -> dict[str, Any]:
        """Start the profile, or go back to the one that is active now."""
        previous = self.config().get("active_profile")
        error = self._activate(profile)
        if error is None:
            return {"ok": True, "profile": profile, "state": "verified"}
        if previous != profile and previous in self.config()["profiles"]:
            rollback_error = self._activate(previous)
            if rollback_error is None:
                return {"ok": False, "error": error, "state": "rolled_back"}
            error = f"{error}; rollback: {rollback_error}"
        return {"ok": False, "error": error, "state": "degraded"}

    def _activate(self, profile: str) -> Optional[str]:
        """Restart the model server with a profile. Returns what went wrong, or None."""
        arbiter, settings, need_gb = self._connect(profile)
        cfg = self.config()
        cfg["active_profile"] = profile
        cfg["model_name"] = cfg["profiles"][profile].get("model_name", profile)
        # In this order, recovery after a crash starts whichever profile the file
        # names at that moment.
        owed = arbiter.yield_path.exists()
        arbiter.mark("stopping", "profile_switch")
        try:
            atomic_write_json(self.config_path, cfg, pretty=True)
        except OSError:
            if not owed:
                arbiter.clear_mark()  # nothing was stopped
            raise
        if need_gb is None:
            return f"profiles.{profile}.memory_gb is not set"
        try:
            if arbiter.restart(settings.llm.start_timeout_sec if settings.llm else 135.0,
                               need_gb, "profile_switch", settings.settle_sec):
                return None
        except ServiceError as exc:
            return str(exc)
        return "the model does not fit in memory now, or did not become healthy"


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
    except OSError as exc:
        print(f"asma-switch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok", True) else (5 if result.get("code") == "busy" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
