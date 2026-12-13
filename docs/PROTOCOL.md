# Coordination protocol

`model_switch.lock` is a persistent inode opened with `a+` and exclusively flocked. The owner writes a marker containing `owner_pid`, `started_at`, `heartbeat_at`, `state`, and `reason`. Heartbeats are valid for 60 seconds and transactions expire after two hours. The inode is never unlinked.

`yield.json` records cooperative LLM yield with the same owner and heartbeat fields. A released marker is written and fsynced before `LOCK_UN` and close. Transaction states are `prepared`, `stopping`, `started`, `verified`, `rolling_back`, `rolled_back`, and `degraded`.

Memory admission is fail-closed. Governor Schema-v2 data must set `telemetry_valid`, contain a finite fresh `wired_projected_gb`, and be at most ten seconds old. Direct probes use `vm_stat`, Metal allocation, and pressure self-probe. If both paths fail, `readable=false` and projected wired memory is positive infinity.
