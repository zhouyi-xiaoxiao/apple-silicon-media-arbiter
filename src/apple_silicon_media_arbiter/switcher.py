"""Transactional model profile switcher."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

from .lockfile import SwitchLockCoordinator, atomic_write_json


class ProfileSwitcher:
    """Validate profiles and execute a guarded stop/start/verify transaction."""

    def __init__(self, config_path: Path, state_dir: Optional[Path] = None,
                 health: Optional[Any] = None, stop: Optional[Any] = None,
                 start: Optional[Any] = None) -> None:
        self.config_path = Path(config_path)
        self.state_dir = Path(state_dir or self.config_path.parent / "state")
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.state_dir / "model_switch.lock"
        self.health = health or (lambda: {"healthy": True})
        self.stop = stop or (lambda: None)
        self.start = start or (lambda profile: None)

    def config(self) -> dict[str, Any]:
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def list_profiles(self) -> dict[str, Any]:
        cfg = self.config()
        return {"active_profile": cfg.get("active_profile"), "profiles": cfg.get("profiles", {})}

    def use(self, profile: str, force: bool = False) -> dict[str, Any]:
        cfg = self.config()
        profiles = cfg.get("profiles", {})
        if profile not in profiles:
            return {"ok": False, "error": "target profile is missing", "code": "invalid"}
        previous = cfg.get("active_profile")
        if not force and previous and previous not in profiles:
            return {"ok": False, "error": "previous profile is missing", "code": "invalid"}
        lock = SwitchLockCoordinator(self.lock_path, owner="profile-switcher", reason="profile_switch")
        try:
            lock.acquire("prepared")
        except (TimeoutError, RuntimeError) as exc:
            return {"ok": False, "error": str(exc), "code": "busy"}
        try:
            lock.set_state("stopping")
            self.stop()
            lock.set_state("started")
            cfg["active_profile"] = profile
            cfg["model_name"] = profiles[profile].get("model_name", profile)
            atomic_write_json(self.config_path, cfg)
            self.start(profiles[profile])
            deadline = time.monotonic() + 135.0
            while time.monotonic() < deadline:
                if self.health().get("healthy"):
                    lock.set_state("verified")
                    return {"ok": True, "profile": profile, "state": "verified"}
                time.sleep(0.25)
            lock.set_state("rolling_back")
            if previous and previous in profiles:
                cfg["active_profile"] = previous
                cfg["model_name"] = profiles[previous].get("model_name", previous)
                atomic_write_json(self.config_path, cfg)
                self.start(profiles[previous])
                lock.set_state("rolled_back")
                return {"ok": False, "error": "target failed verification", "state": "rolled_back"}
            lock.set_state("degraded")
            return {"ok": False, "error": "target failed and rollback unavailable", "state": "degraded"}
        finally:
            lock.release()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="asma-switch")
    sub = parser.add_subparsers(dest="command", required=True)
    listed = sub.add_parser("list")
    listed.add_argument("--config", type=Path, default=Path.home() / ".asma" / "config.json")
    use = sub.add_parser("use")
    use.add_argument("profile")
    use.add_argument("--force", action="store_true")
    use.add_argument("--json", action="store_true")
    use.add_argument("--config", type=Path, default=Path.home() / ".asma" / "config.json")
    args = parser.parse_args(argv)
    switcher = ProfileSwitcher(args.config)
    result = switcher.list_profiles() if args.command == "list" else switcher.use(args.profile, args.force)
    print(json.dumps(result, indent=2))
    return 0 if result.get("ok", True) else (5 if result.get("code") == "busy" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
