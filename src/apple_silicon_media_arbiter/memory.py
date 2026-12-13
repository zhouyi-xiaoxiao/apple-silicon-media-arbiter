"""Fail-closed Apple Silicon memory admission and direct probes."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .proc import run_bytes


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _utc_epoch(value: Any) -> Optional[float]:
    if not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.timestamp()
    except ValueError:
        return None


@dataclass(frozen=True)
class MemorySnapshot:
    """A normalized memory observation used by every admission decision."""

    ts_epoch: float
    seq: int
    wired_projected_gb: float
    alloc_gb: float
    idle_gb: float
    pressure: str
    telemetry_valid: bool
    readable: bool
    source: str
    error: Optional[str] = None

    @property
    def age_sec(self) -> float:
        return max(0.0, time.time() - self.ts_epoch)


class MemoryMonitor:
    """Read governor telemetry, with bounded direct vm_stat fallback."""

    def __init__(self, governor_path: Optional[Path] = None,
                 max_age_sec: float = 10.0) -> None:
        self.governor_path = Path(governor_path) if governor_path else Path.home() / "orchestrator" / "M5MAX_LIVE_MEMORY.json"
        self.max_age_sec = max_age_sec
        self._seq = 0

    def _invalid(self, error: str) -> MemorySnapshot:
        return MemorySnapshot(time.time(), self._seq, float("inf"), 0.0, 0.0,
                              "UNKNOWN", False, False, "error", error)

    def _read_governor(self) -> Optional[MemorySnapshot]:
        try:
            data = json.loads(self.governor_path.read_text(encoding="utf-8"))
            ts = float(data.get("ts_epoch", 0.0))
            if not ts:
                ts = _utc_epoch(data.get("ts_utc")) or 0.0
            value = data.get("wired_projected_gb")
            if (data.get("telemetry_valid") is not True or not _finite(ts)
                    or not _finite(value) or time.time() - ts > self.max_age_sec):
                return None
            self._seq = int(data.get("sample_seq", self._seq))
            return MemorySnapshot(ts, self._seq, float(value),
                                  float(data.get("gpu_alloc_gb", 0.0) or 0.0),
                                  float(data.get("gpu_idle_gb", 0.0) or 0.0),
                                  str(data.get("pressure_zone", "UNKNOWN")),
                                  True, True, "governor")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None

    @staticmethod
    def _vm_stat() -> Optional[dict[str, float]]:
        rc, text, _ = run_bytes(["vm_stat"], timeout=2.0)
        if rc != 0:
            return None
        match = re.search(r"page size of (\d+) bytes", text)
        if not match:
            return None
        page = float(match.group(1))
        values: dict[str, float] = {}
        for line in text.splitlines():
            if ":" not in line:
                continue
            key, raw = line.split(":", 1)
            number = re.search(r"([0-9]+)", raw)
            if number:
                values[key.strip()] = float(number.group(1)) * page / (1024 ** 3)
        wired = values.get("Pages wired down")
        if wired is None:
            return None
        active = values.get("Pages active", 0.0)
        inactive = values.get("Pages inactive", 0.0)
        compressed = values.get("Pages occupied by compressor", 0.0)
        free = values.get("Pages free", 0.0)
        return {"wired": wired, "alloc": active + inactive + compressed,
                "idle": free, "compressed": compressed}

    @staticmethod
    def _ioreg() -> Optional[dict[str, float]]:
        rc, text, _ = run_bytes(["ioreg", "-r", "-c", "IOAccelerator", "-d", "1", "-w", "0"], timeout=2.0)
        if rc != 0:
            return None
        alloc_match = re.search(r"Alloc system memory[^0-9]*([0-9]+)", text)
        used_match = re.search(r"In use system memory[^0-9]*([0-9]+)", text)
        if not alloc_match:
            return None
        alloc = float(alloc_match.group(1)) / (1024 ** 3)
        used = float(used_match.group(1)) / (1024 ** 3) if used_match else 0.0
        return {"alloc": alloc, "used": used, "idle": max(0.0, alloc - used)}

    def direct_probe(self) -> Optional[MemorySnapshot]:
        """Combine vm_stat and Metal allocation with anti-skew projection."""
        vm = self._vm_stat()
        metal = self._ioreg()
        pressure_rc, pressure_text, _ = run_bytes(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=2.0)
        pressure = pressure_text.strip() if pressure_rc == 0 else "UNKNOWN"
        if vm is None or metal is None:
            return None
        wired = vm["wired"]
        alloc = metal["alloc"]
        idle = metal["idle"]
        projected = max(wired, alloc, min(wired + idle, max(wired, alloc + min(wired, 4.5))))
        if not _finite(projected):
            return None
        self._seq += 1
        return MemorySnapshot(time.time(), self._seq, projected, alloc, idle,
                              pressure, True, True, "direct")

    def read(self) -> MemorySnapshot:
        """Return fresh governor data, then direct data, then infinity."""
        snapshot = self._read_governor()
        if snapshot is not None:
            return snapshot
        direct = self.direct_probe()
        if direct is not None:
            return direct
        return self._invalid("governor stale or direct probe unavailable")


def fits_budget(snapshot: MemorySnapshot, need_gb: float,
                commit_floor_gb: float, soft_target_gb: float,
                hard_cap_gb: float, overhead_gb: float = 0.0) -> bool:
    """Apply commitment-aware soft and hard limits to a memory snapshot."""
    if not snapshot.readable or not _finite(snapshot.wired_projected_gb):
        return False
    required = max(0.0, float(need_gb)) + max(0.0, float(overhead_gb))
    projected = snapshot.wired_projected_gb + required
    if projected > hard_cap_gb:
        return False
    if projected > soft_target_gb and projected + max(0.0, commit_floor_gb) > hard_cap_gb:
        return False
    return snapshot.wired_projected_gb + required <= hard_cap_gb


def wait_for_fresh_memory(monitor: MemoryMonitor, prev_ts: float,
                          prev_seq: int, target_wired_max: float,
                          max_wait_sec: float) -> Optional[MemorySnapshot]:
    """Wait for a new sample below a target, bounded by monotonic time."""
    deadline = time.monotonic() + max(0.0, max_wait_sec)
    while time.monotonic() <= deadline:
        snapshot = monitor.read()
        if (snapshot.readable and snapshot.wired_projected_gb <= target_wired_max
                and (snapshot.ts_epoch > prev_ts or snapshot.seq > prev_seq)):
            return snapshot
        time.sleep(min(0.25, max(0.01, deadline - time.monotonic())))
    return None
