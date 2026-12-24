# Changelog

## 0.2.0

### Security

- **`asma-arbiter check --probe-only` always answered `"ok": true` with exit code 0**, whatever was requested and even if memory could not be read. The README recommended this command as the check to run before starting a job. It now only looks, as before, but answers truthfully: exit 1 if the request does not fit or memory is unreadable. Affected: 0.1.0.
- `--need-gb nan` and negative amounts were treated as 0 GB and admitted. They are now rejected.
- Telemetry with a timestamp in the future stayed "fresh" forever, and zero or negative readings, unknown schema versions, and readings taken while the governor's GPU probe was failing were accepted. All of these now count as unreadable. The same goes for a direct probe without a valid pressure level.
- Memory pressure was read but had no effect. Now nothing is admitted unless every pressure level that is reported is a known normal or warning level, and the model server is not stopped at any other level.

### Fixed

- The default telemetry path pointed to a file that exists only on the author's machine. The default is now the state file of apple-silicon-memory-governor.
- `asma-watchdog` probed a port that only the author's setup uses. The default is now `llama-server`'s own, 8080, and `llm.health_url` changes it.
- Limits of 94 and 102 GB were built in, which only made sense with 128 GB of memory. They are now derived from installed memory and configurable.
- `asma-switch use` reported `"verified"` without stopping or starting anything. It now uses the configured commands, checks memory, rolls back on failure, and refuses to run unconfigured.
- `asma-watchdog --once` reported `"restarted": true` after trying to restart a launchd service with a fixed name, whether or not that worked. It now uses the configured commands and reports the result. HTTP 503 counts as loading, not as a failure, and `"no slot available"` as busy.
- After six restarts in an hour, the watchdog started another series an hour later. It now makes one attempt every 15 minutes until the server is healthy.
- `asma-watchdog` exited 0 whatever it found. It now exits 1 if the server is not healthy.
- The watchdog treated a yield as over when its marker was more than two hours old, or while the server was being stopped or started. It now asks the kernel whether the lock is held.
- `asma-switch` used a different lock file than the other two commands. It also reduced the config file to one line, and replaced a symbolic link to it with a copy.
- After a crash, the lock could be refused for up to a minute if the process id of the dead owner looked alive.
- A yield did not stop the model server, and an unreadable slot count was treated as idle.
- A workflow that ComfyUI reported as failed counted as successful. A workflow lost in a ComfyUI restart was waited for until the deadline. Cancelling a queued workflow interrupted whichever one was running.
- The direct probe took the GPU counter `In use system memory (driver)` for the memory in use, and could report up to 4.5 GB too much. It also failed under cron, whose `PATH` has no `/usr/sbin`.
- `status` printed `Infinity`, which is not valid JSON, and exited 0 when memory was unreadable.

### Added

- `asma-arbiter enqueue`, `cancel`, `run` and `recover`, a config file for the model server and ComfyUI, and recovery after the arbiter was killed.
- `examples/demo.py`, which runs the whole cycle against fake services.
- `--config`, `--state-dir`, `--memory-json`, `--soft-target-gb`, `--hard-cap-gb`, and matching `ASMA_*` environment variables.
- CI on Python 3.9, and a CI step that runs the README's commands with the installed package.

### Changed for users of the Python classes

- `fits_budget` refuses a snapshot whose `pressure` is not `1`, `2`, `NORMAL`, `WARN`, `GREEN` or `YELLOW`.
- `MemoryMonitor(path)` no longer falls back to the direct probe; pass `allow_direct=True` for the old behaviour.
- `MediaArbiter` without `llm_health` or `start_llm` raises an error in `yield_llm` and `restore_llm` instead of assuming an idle, healthy server. `health` has to report `busy_slots`.
- `ProfileSwitcher` keeps its state next to the config file, not in a `state` subdirectory, and profiles need `memory_gb`.
- The keys of the old `examples/config.example.json` were never read. They are now rejected; see the new example.

## 0.1.0

Initial release.
