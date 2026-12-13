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


## FAQ / Common Questions

### Why does macOS `vm_stat` `Pages wired down` drop to ~4 GiB when `llama-server` is idle?

A single wired-memory reading is only one sample of unified-memory state. The arbiter consumes normalized memory information and coordinates admission with the governor rather than treating that field as a complete model footprint.

### Why does `Pages occupied by compressor` return 0 on macOS?

macOS exposes more than one compressor-related signal, and an older field can be zero while newer probes report occupancy. The arbiter's memory layer accepts normalized governor data and defensive direct probes so a missing field does not silently become a false all-clear.

### How to run `llama-server` alongside ComfyUI-MPS without killing long coding sessions?

Run the arbiter's probe-only check before admission, then let its durable queue, switch lock, and watchdog coordinate workers. Pair it with the memory governor when process-level pause and resume controls are required. Keep cancellation and rollback states observable while a long coding session remains active.

### How does this compare with naive `vm_stat` arithmetic or a wall-clock timeout?

| Approach | Limitation | Arbiter response |
| --- | --- | --- |
| Add raw `vm_stat` fields | Can admit work from stale or double-counted data | Normalizes memory and supports probe-only checks |
| Wall-clock timeout | Does not model lock, queue, or worker state | Uses durable jobs, switch locks, and cancellation checks |
| Unbounded watchdog restart | Can race a switch or yield | Bounded retries and observable rollback states |

- [Apple Silicon Memory Governor](https://github.com/zhouyi-xiaoxiao/apple-silicon-memory-governor) provides the companion pressure governor.
- [Author and portfolio](https://zhouyixiaoxiao.com/) · [GitHub](https://github.com/zhouyi-xiaoxiao).
