"""Configuration shared by the three command-line tools.

Everything is optional. A value that is present but wrong is an error: a typo
in a memory limit must not quietly turn into a default.
"""
from __future__ import annotations

import math
import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

from .memory import MemoryLimits, MemoryMonitor, physical_memory_gb
from .proc import parse_json

YIELD_POLICIES = ("auto", "force", "none")


class ConfigError(ValueError):
    """The configuration is missing something or contains an invalid value."""


def default_state_dir() -> Path:
    return Path.home() / ".asma"


def named_config(explicit: Optional[Path] = None,
                 env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """The config file chosen on the command line or in ASMA_CONFIG, if any."""
    chosen = explicit or (os.environ if env is None else env).get("ASMA_CONFIG")
    return Path(chosen).expanduser() if chosen else None


def _number(value: Any, name: str, minimum: float = 0.0,
            exclusive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ConfigError(f"{name} must be a number")
    try:
        number = float(value)
    except (ValueError, OverflowError):
        raise ConfigError(f"{name} must be a number") from None
    if not math.isfinite(number) or number < minimum or (exclusive and number == minimum):
        raise ConfigError(f"{name} must be a finite number "
                          f"{'above' if exclusive else 'of at least'} {minimum:g}")
    return number


def _command(value: Any, name: str) -> Optional[list[str]]:
    if value is None:
        return None
    if (not isinstance(value, list) or not value
            or not all(isinstance(part, str) and part for part in value)):
        raise ConfigError(f"{name} must be a non-empty array of strings, "
                          'for example ["launchctl", "kickstart", "..."]')
    return list(value)


def _url(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    try:
        parts = urllib.parse.urlsplit(value) if isinstance(value, str) else None
        if parts and parts.scheme in ("http", "https") and parts.hostname and parts.port != 0:
            return value
    except ValueError:
        pass
    raise ConfigError(f"{name} must be an http:// or https:// URL")


def _section(data: Mapping[str, Any], name: str, allowed: set[str]) -> dict[str, Any]:
    section = data.get(name)
    if section is None:
        return {}
    if not isinstance(section, dict):
        raise ConfigError(f"{name} must be an object")
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"unknown key in {name}: {', '.join(unknown)}")
    return section


@dataclass
class LLMConfig:
    """How to observe, stop and start the model server."""

    health_url: str
    start: Optional[list[str]] = None
    stop: Optional[list[str]] = None
    slots_url: Optional[str] = None
    memory_gb: Optional[float] = None
    yield_policy: str = "auto"
    idle_poll_sec: float = 2.0
    start_timeout_sec: float = 300.0
    stop_timeout_sec: float = 60.0

    def missing_for_control(self) -> list[str]:
        """Names of the settings still needed to stop and restart the server."""
        return [f"llm.{name}" for name in ("start", "stop", "memory_gb")
                if getattr(self, name) is None]


@dataclass
class ComfyConfig:
    url: str


@dataclass
class ArbiterConfig:
    """Validated settings, after command line, environment and file are merged."""

    path: Path
    state_dir: Path
    limits: Optional[MemoryLimits]
    memory_json: Optional[str] = None
    max_age_sec: float = 10.0
    settle_sec: float = 30.0
    max_attempts: int = 2
    llm: Optional[LLMConfig] = None
    comfy: Optional[ComfyConfig] = None
    profiles: dict[str, Any] = field(default_factory=dict)

    def monitor(self) -> MemoryMonitor:
        return MemoryMonitor.from_source(self.memory_json, self.max_age_sec)

    @classmethod
    def load(cls, path: Optional[Path] = None, *, state_dir: Optional[Path] = None,
             memory_json: Optional[str] = None, soft_target_gb: Optional[float] = None,
             hard_cap_gb: Optional[float] = None, overhead_gb: Optional[float] = None,
             active_profile: Optional[str] = None,
             env: Optional[Mapping[str, str]] = None) -> "ArbiterConfig":
        """Merge settings; the order is command line, environment, file, default.

        With ``active_profile`` the result is as if the file named that profile.
        """
        env = os.environ if env is None else env
        named = named_config(path, env)
        config_path = named or default_state_dir() / "config.json"
        data: Any = {}
        try:
            data = parse_json(config_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if named:
                raise ConfigError(f"config file not found: {config_path}") from None
        except (OSError, ValueError) as exc:
            raise ConfigError(f"cannot read config file {config_path}: {exc}") from None
        if not isinstance(data, dict):
            raise ConfigError("the config file must contain a JSON object")
        unknown = sorted(set(data) - {"state_dir", "memory", "llm", "comfy", "max_attempts",
                                      "profiles", "active_profile", "model_name"})
        if unknown:
            raise ConfigError(f"unknown key in config: {', '.join(unknown)}")

        memory = _section(data, "memory", {"json_path", "max_age_sec", "settle_sec",
                                           "soft_target_gb", "hard_cap_gb", "overhead_gb"})
        telemetry = memory.get("json_path")
        if telemetry and isinstance(telemetry, str) and telemetry != "direct":
            memory = {**memory, "json_path": _beside(config_path, telemetry)}

        def pick(cli: Any, env_name: str, key: str) -> Any:
            if cli is not None:
                return cli
            return env.get(env_name) or memory.get(key)

        source = pick(memory_json, "ASMA_MEMORY_JSON", "json_path")
        if source is not None and (not isinstance(source, (str, Path)) or not str(source)):
            raise ConfigError("the memory source must be a file path or the word direct")
        profiles = _profiles(data.get("profiles"))
        active = active_profile or data.get("active_profile")
        if active is not None and (not isinstance(active, str) or active not in profiles):
            raise ConfigError("active_profile is not the name of one of the profiles")
        attempts = data.get("max_attempts", 2)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ConfigError("max_attempts must be a whole number of at least 1")
        llm = _llm(_section(data, "llm", {
            "health_url", "slots_url", "start", "stop", "memory_gb", "yield_policy",
            "idle_poll_sec", "start_timeout_sec", "stop_timeout_sec"}))
        if llm is not None and active is not None:
            # The profile says which model is started, and how large it is.
            llm.start = profiles[active].get("start") or llm.start
            llm.memory_gb = profiles[active].get("memory_gb") or llm.memory_gb
        return cls(
            path=config_path,
            state_dir=resolve_state_dir(config_path, data, state_dir, env),
            limits=_limits(pick(soft_target_gb, "ASMA_SOFT_TARGET_GB", "soft_target_gb"),
                           pick(hard_cap_gb, "ASMA_HARD_CAP_GB", "hard_cap_gb"),
                           pick(overhead_gb, "ASMA_OVERHEAD_GB", "overhead_gb")),
            memory_json=str(source) if source is not None else None,
            max_age_sec=_number(memory.get("max_age_sec", 10.0), "memory.max_age_sec", 0, True),
            settle_sec=_number(memory.get("settle_sec", 30.0), "memory.settle_sec"),
            max_attempts=attempts,
            llm=llm,
            comfy=_comfy(_section(data, "comfy", {"url"})),
            profiles=profiles)


def _beside(config_path: Path, value: str) -> Path:
    """A path in the config file means the same wherever a tool is started."""
    return config_path.parent / Path(value).expanduser()


def resolve_state_dir(config_path: Path, data: Mapping[str, Any],
                      explicit: Optional[Path] = None,
                      env: Optional[Mapping[str, str]] = None) -> Path:
    """One rule for all three tools, so that they always share one lock file."""
    if explicit:
        return Path(explicit).expanduser()
    chosen = (os.environ if env is None else env).get("ASMA_STATE_DIR")
    if chosen:
        path = Path(chosen).expanduser()
        if not path.is_absolute():  # it would be another lock in every directory
            raise ConfigError("ASMA_STATE_DIR must be an absolute path")
        return path
    named = data.get("state_dir")
    if named is None:
        return config_path.parent
    if not isinstance(named, str) or not named:
        raise ConfigError("state_dir must be a path")
    return _beside(config_path, named)


def _limits(soft: Any, hard: Any, overhead: Any) -> Optional[MemoryLimits]:
    extra = 3.0 if overhead is None else _number(overhead, "overhead_gb")
    physical = physical_memory_gb()
    derived = MemoryLimits.for_physical(physical, extra) if physical else None
    if hard is None and derived is None:
        return None
    hard_gb = _number(hard, "hard_cap_gb", 0, True) if hard is not None else derived.hard_cap_gb
    if physical and hard_gb > physical:
        raise ConfigError(f"hard_cap_gb ({hard_gb:g}) is larger than this machine's "
                          f"memory ({physical:g} GB)")
    if soft is not None:
        soft_gb = _number(soft, "soft_target_gb", 0, True)
    else:
        soft_gb = MemoryLimits.soft_for(hard_gb)
    if soft_gb > hard_gb:
        raise ConfigError("soft_target_gb must not be larger than hard_cap_gb")
    return MemoryLimits(soft_gb, hard_gb, extra)


def _llm(data: dict[str, Any]) -> Optional[LLMConfig]:
    if not data:
        return None
    health = _url(data.get("health_url"), "llm.health_url")
    if health is None:
        raise ConfigError("llm.health_url is required when llm is configured")
    policy = data.get("yield_policy", "auto")
    if policy not in YIELD_POLICIES:
        raise ConfigError(f"llm.yield_policy must be one of {', '.join(YIELD_POLICIES)}")
    memory_gb = data.get("memory_gb")
    return LLMConfig(
        health_url=health,
        slots_url=_url(data.get("slots_url"), "llm.slots_url"),
        start=_command(data.get("start"), "llm.start"),
        stop=_command(data.get("stop"), "llm.stop"),
        memory_gb=None if memory_gb is None else _number(memory_gb, "llm.memory_gb", 0, True),
        yield_policy=policy,
        idle_poll_sec=_number(data.get("idle_poll_sec", 2.0), "llm.idle_poll_sec"),
        start_timeout_sec=_number(data.get("start_timeout_sec", 300.0),
                                  "llm.start_timeout_sec", 0, True),
        stop_timeout_sec=_number(data.get("stop_timeout_sec", 60.0),
                                 "llm.stop_timeout_sec", 0, True))


def _profiles(data: Any) -> dict[str, dict[str, Any]]:
    """Check all of them, so that a mistake shows up before a switch, not during one."""
    if data is None:
        return {}
    if not isinstance(data, dict) or not all(isinstance(value, dict) for value in data.values()):
        raise ConfigError("profiles must be an object of objects")
    checked = {}
    for name, profile in data.items():
        size = profile.get("memory_gb")
        checked[name] = {
            **profile, "start": _command(profile.get("start"), f"profiles.{name}.start"),
            "memory_gb": None if size is None else _number(
                size, f"profiles.{name}.memory_gb", 0, True)}
    return checked


def _comfy(data: dict[str, Any]) -> Optional[ComfyConfig]:
    if not data:
        return None
    url = _url(data.get("url"), "comfy.url")
    if url is None:
        raise ConfigError("comfy.url is required when comfy is configured")
    return ComfyConfig(url.rstrip("/"))
