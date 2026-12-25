# Coordination protocol

All files are in the state directory: `--state-dir`, `ASMA_STATE_DIR`, `state_dir` in the config file (relative to that file), or else the directory of the config file (`~/.asma` by default). `ASMA_STATE_DIR` has to be an absolute path.

## `model_switch.lock`

Whoever holds an exclusive `flock` on this file may stop or start the model server and run jobs. The file is never unlinked or replaced, because a lock on a deleted inode excludes nobody.

The holder keeps a JSON marker in the file with `owner_pid`, `owner`, `reason`, `state`, `started_at`, `heartbeat_at` and `"protocol": "flock"`. It is rewritten every two seconds, in place, in one write padded with spaces, so readers never see a partial document. The marker is information. The `flock` is the lock: when the holder dies, the kernel releases it, and the marker it leaves behind has no effect. If the holder dies while it starts a command, the new process keeps the inherited lock until it has executed that command, so wait a few seconds before you give up.

Programs that write a marker without holding the `flock` are respected too, if the marker has no `protocol` field, its `owner_pid` is alive and its `heartbeat_at` is less than 60 seconds old.

## `yield.json`

Present from just before the model server is stopped until it is healthy again. If the lock is free and this file exists, a restart is owed. Fields: `state`, `reason`, `owner_pid`, `started_at`, `heartbeat_at`.

| `state` | written | what recovery does if the owner died here |
| --- | --- | --- |
| `stopping` | before the stop command | runs the stop command again, then starts the server |
| `yielded` | once nothing listens any more | starts the server |
| `restoring` | before the start command | if the server is healthy, nothing; otherwise stops it and starts it again |

Recovery does not stop a server that still answers while memory cannot be read or memory pressure is too high to start it again. It reports that and leaves the file in place.

It is written with a temporary file, `fsync`, rename and `fsync` of the directory, and removed after the server is healthy and before the lock is released. A profile switch writes `stopping` before it changes `active_profile` in the config file, so recovery starts whichever profile the file names.

## `jobs.db`

SQLite in WAL mode. Jobs are `queued`, `running`, `done`, `failed` or `cancelled`. Only the lock holder sets `running`, so the next holder knows that any `running` job was abandoned: its holder died, or ComfyUI stopped answering. The next holder cancels the job's ComfyUI prompt, takes over the result if ComfyUI had finished it, and otherwise queues the job again, up to `max_attempts` starts.

## Memory data

A telemetry file is used if `telemetry_valid` is `true`, `schema_version` is 2 or absent, `gpu_valid` is `true` or absent, `wired_projected_gb` is a finite number above zero, and `ts_epoch` (or `ts_utc`) is at most ten seconds old and not in the future. The direct probe needs `vm_stat`, `ioreg` and the kernel's pressure level; if one of them fails, there is no reading. Without a reading nothing is admitted.

Memory pressure can be reported as `pressure_zone` (`GREEN` and `YELLOW` admit), `vm_pressure` (`NORMAL` and `WARN` admit) and `vm_pressure_level` (1 and 2 admit). At least one of them has to be there, and any other value in any of them means that nothing is admitted.
