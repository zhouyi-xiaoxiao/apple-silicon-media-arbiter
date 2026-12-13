# Apple Silicon Media Arbiter

A production-oriented, Python 3.9+ coordinator for heavyweight local language models and media workers. The core uses only the standard library.

## Problem solved

- stale memory telemetry causing unsafe admission
- concurrent model switches corrupting configuration
- media jobs stranded by silent worker failure
- watchdog restarts racing an active yield or switch

```mermaid
flowchart LR
  CLI[asma CLI] --> A[MediaArbiter]
  A --> M[MemoryMonitor]
  A --> L[SwitchLockCoordinator]
  A --> J[SQLiteJobStore]
  A --> C[ComfyWorkflowRunner]
  A --> W[LLMWatchdog]
  A --> S[ProfileSwitcher]
```

## Modules

`proc` provides byte-safe process and HTTP primitives. `memory` normalizes governor and direct probes. `lockfile` owns the persistent flock protocol. `store` supplies WAL queue semantics. `comfy_watchdog` and `audio_client` supervise media backends. `arbiter`, `watchdog`, and `switcher` expose orchestration and CLIs.

## Usage

```bash
PYTHONPATH=src python -m apple_silicon_media_arbiter.arbiter status
PYTHONPATH=src python -m apple_silicon_media_arbiter.arbiter check --need-gb 12 --probe-only
PYTHONPATH=src python -m apple_silicon_media_arbiter.watchdog --help
PYTHONPATH=src python -m apple_silicon_media_arbiter.switcher --help
```

Safety invariants include fail-closed memory, no unlink of a flocked inode, atomic durable markers, cancellation checked before polling, bounded retries, and rollback states that remain observable.
