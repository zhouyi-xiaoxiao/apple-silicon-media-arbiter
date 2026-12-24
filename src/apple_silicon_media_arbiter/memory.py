"""Fail-closed Apple Silicon memory admission and direct probes."""
from __future__ import annotations

import datetime as dt
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .proc import parse_json, run_bytes

# Full paths, because the PATH of a cron job does not include /usr/sbin.
VM_STAT, IOREG, SYSCTL = "/usr/bin/vm_stat", "/usr/sbin/ioreg", "/usr/sbin/sysctl"


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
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


def physical_memory_gb() -> Optional[float]:
    """Return installed memory in GiB, or None when it cannot be determined."""
    rc, text, _ = run_bytes([SYSCTL, "-n", "hw.memsize"], timeout=2.0)
    try:
        size = int(text.strip()) if rc == 0 else 0
    except ValueError:
        size = 0
    if size <= 0:
        try:
            size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            return None
    return size / (1024 ** 3) if size > 0 else None


@dataclass(frozen=True)
class MemoryLimits:
    """Admission limits in GiB."""

    soft_target_gb: float
    hard_cap_gb: float
    overhead_gb: float = 3.0

    @staticmethod
    def soft_for(hard_cap_gb: float) -> float:
        return round(hard_cap_gb * 0.92, 1)

    @classmethod
    def for_physical(cls, physical_gb: float, overhead_gb: float = 3.0) -> "MemoryLimits":
        """Cap at 80% of memory, and always leave at least 4 GiB (or half) free."""
        reserve = min(4.0, physical_gb / 2)
        hard = round(min(physical_gb * 0.80, physical_gb - reserve), 1)
        return cls(cls.soft_for(hard), hard, overhead_gb)

    @classmethod
    def for_this_machine(cls, overhead_gb: float = 3.0) -> Optional["MemoryLimits"]:
        """Derive limits from installed memory; None means nothing can be admitted."""
        physical = physical_memory_gb()
        return cls.for_physical(physical, overhead_gb) if physical else None


def governor_state_path() -> Path:
    """Where apple-silicon-memory-governor publishes its telemetry."""
    base = os.environ.get("ASMG_STATE_DIR") or "~/.local/state/apple-silicon-memory-governor"
    return Path(base).expanduser() / "live_memory.json"


# The only pressure levels at which something is admitted: the kernel's normal and
# warning levels, and the governor zones in which it pauses and kills nothing.
# A level that is critical, unknown to this version or missing admits nothing.
ADMITTING_PRESSURE = frozenset({"1", "2", "NORMAL", "WARN", "GREEN", "YELLOW"})


def _worst_pressure(data: dict[str, Any]) -> str:
    """The first reported pressure that admits nothing, else the first reported.

    The governor's zone follows swap and compressor use, not the kernel's
    pressure level, so one can be fine while the other is not.
    """
    reported = [str(data[key]) for key in ("pressure_zone", "vm_pressure", "vm_pressure_level")
                if data.get(key) is not None]
    blocking = [level for level in reported if level not in ADMITTING_PRESSURE]
    return (blocking or reported or ["UNKNOWN"])[0]


class MemoryMonitor:
    """Read one memory source and never guess.

    With no path, the governor's default file is used when it is fresh and
    valid, and the direct probe otherwise. A path that was chosen explicitly is
    the only source: if it is missing, stale or malformed the snapshot is
    unreadable, unless ``allow_direct`` is set.
    """

    def __init__(self, governor_path: Optional[Path] = None,
                 max_age_sec: float = 10.0,
                 allow_direct: Optional[bool] = None) -> None:
        self.governor_path: Optional[Path] = (
            Path(governor_path).expanduser() if governor_path else governor_state_path())
        self.max_age_sec = max_age_sec
        self.allow_direct = governor_path is None if allow_direct is None else allow_direct
        self._seq = 0

    @classmethod
    def from_source(cls, source: Optional[str] = None,
                    max_age_sec: float = 10.0) -> "MemoryMonitor":
        """Build a monitor from a setting: a file path, ``direct``, or None."""
        if source == "direct":
            monitor = cls(None, max_age_sec, allow_direct=True)
            monitor.governor_path = None
            return monitor
        return cls(Path(source) if source else None, max_age_sec)

    def _invalid(self, error: str) -> MemorySnapshot:
        return MemorySnapshot(time.time(), self._seq, float("inf"), 0.0, 0.0,
                              "UNKNOWN", False, False, "error", error)

    def _read_governor(self) -> Optional[MemorySnapshot]:
        if self.governor_path is None:
            return None
        try:
            data = parse_json(self.governor_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("telemetry_valid") is not True:
                return None
            # The governor reports the projection without the GPU share when its
            # GPU probe fails, which would be an underestimate here.
            if data.get("schema_version", 2) != 2 or data.get("gpu_valid", True) is not True:
                return None
            ts = data.get("ts_epoch") or _utc_epoch(data.get("ts_utc"))
            value = data.get("wired_projected_gb")
            if isinstance(value, bool) or not _finite(ts) or not _finite(value):
                return None
            # Some memory is always wired, so zero means the probe failed. A
            # timestamp from the future would otherwise look fresh forever.
            if float(value) <= 0 or not -2.0 <= time.time() - float(ts) <= self.max_age_sec:
                return None
            self._seq = int(data.get("sample_seq", self._seq))
            return MemorySnapshot(float(ts), self._seq, float(value),
                                  float(data.get("gpu_alloc_gb", 0.0) or 0.0),
                                  float(data.get("gpu_idle_gb", 0.0) or 0.0),
                                  _worst_pressure(data), True, True, "governor")
        except (OSError, ValueError, TypeError, OverflowError):
            return None

    @staticmethod
    def _vm_stat() -> Optional[dict[str, float]]:
        rc, text, _ = run_bytes([VM_STAT], timeout=2.0)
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
        rc, text, _ = run_bytes([IOREG, "-r", "-c", "IOAccelerator", "-d", "1", "-w", "0"], timeout=2.0)
        if rc != 0:
            return None

        def gb(key: str) -> Optional[float]:
            # The whole key: there is also an "In use system memory (driver)".
            match = re.search(rf'"{key}"\s*=\s*([0-9]+)', text)
            return float(match.group(1)) / (1024 ** 3) if match else None

        alloc = gb("Alloc system memory")
        if alloc is None:
            return None
        used = gb("In use system memory") or 0.0
        return {"alloc": alloc, "used": used, "idle": max(0.0, alloc - used)}

    def direct_probe(self) -> Optional[MemorySnapshot]:
        """Combine vm_stat and Metal allocation with anti-skew projection."""
        vm = self._vm_stat()
        metal = self._ioreg()
        pressure_rc, pressure_text, _ = run_bytes([SYSCTL, "-n", "kern.memorystatus_vm_pressure_level"], timeout=2.0)
        pressure = pressure_text.strip() if pressure_rc == 0 else "UNKNOWN"
        if vm is None or metal is None:
            return None
        wired = vm["wired"]
        alloc = metal["alloc"]
        idle = metal["idle"]
        if wired <= 0 or pressure not in {"1", "2", "4"}:
            return None
        projected = max(wired, alloc, min(wired + idle, max(wired, alloc + min(wired, 4.5))))
        if not _finite(projected):
            return None
        self._seq += 1
        return MemorySnapshot(time.time(), self._seq, projected, alloc, idle,
                              pressure, True, True, "direct")

    def read(self) -> MemorySnapshot:
        """Return a fresh snapshot, or an unreadable one that admits nothing."""
        snapshot = self._read_governor()
        if snapshot is not None:
            return snapshot
        if not self.allow_direct:
            return self._invalid(f"no fresh, valid memory data in {self.governor_path}")
        return self.direct_probe() or self._invalid("the direct memory probe failed")


def too_large(need_gb: float, limits: Optional[MemoryLimits]) -> Optional[str]:
    """Explain why a request cannot fit whatever is stopped first, or return None."""
    if limits is None or need_gb + limits.overhead_gb <= limits.hard_cap_gb:
        return None
    return (f"{need_gb:g} GB + {limits.overhead_gb:g} GB overhead can never fit under "
            f"{limits.hard_cap_gb:g} GB")


def undecidable(snapshot: MemorySnapshot, limits: Optional[MemoryLimits]) -> Optional[str]:
    """Explain why nothing at all can be admitted at the moment, or return None."""
    if limits is None:
        return "installed memory is unknown and no hard cap is configured"
    if not snapshot.readable or not _finite(snapshot.wired_projected_gb):
        return snapshot.error or "memory is unreadable"
    if snapshot.pressure not in ADMITTING_PRESSURE:
        return f"memory pressure is {snapshot.pressure}"
    return None


def refusal_reason(snapshot: MemorySnapshot, need_gb: float, commit_floor_gb: float,
                   limits: Optional[MemoryLimits]) -> Optional[str]:
    """Explain why a request does not fit, or return None when it does."""
    no_data = undecidable(snapshot, limits)
    if no_data is not None or limits is None:
        return no_data
    if fits_budget(snapshot, need_gb, commit_floor_gb, limits.soft_target_gb,
                   limits.hard_cap_gb, limits.overhead_gb):
        return None
    return (f"{snapshot.wired_projected_gb:.1f} GB in use + {need_gb:g} GB requested + "
            f"{limits.overhead_gb:g} GB overhead does not fit under {limits.hard_cap_gb:g} GB")


def fits_budget(snapshot: MemorySnapshot, need_gb: float,
                commit_floor_gb: float, soft_target_gb: float,
                hard_cap_gb: float, overhead_gb: float = 0.0) -> bool:
    """Apply commitment-aware soft and hard limits to a memory snapshot."""
    if not snapshot.readable or not _finite(snapshot.wired_projected_gb):
        return False
    if snapshot.pressure not in ADMITTING_PRESSURE:
        return False
    # max(0.0, nan) is 0.0, so anything that is not a plain amount is refused.
    amounts = (need_gb, commit_floor_gb, overhead_gb, soft_target_gb, hard_cap_gb)
    if not all(_finite(value) and float(value) >= 0 for value in amounts):
        return False
    projected = snapshot.wired_projected_gb + float(need_gb) + float(overhead_gb)
    if projected > hard_cap_gb:
        return False
    return projected <= soft_target_gb or projected + float(commit_floor_gb) <= hard_cap_gb


def wait_until(monitor: MemoryMonitor, accept: Callable[[MemorySnapshot], bool],
               max_wait_sec: float) -> MemorySnapshot:
    """Poll until a snapshot is accepted or time runs out; return the last one."""
    deadline = time.monotonic() + max(0.0, max_wait_sec)
    while True:
        snapshot = monitor.read()
        remaining = deadline - time.monotonic()
        if accept(snapshot) or remaining <= 0:
            return snapshot
        time.sleep(min(0.25, max(0.01, remaining)))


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
