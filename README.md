# Apple Silicon Media Arbiter

On a Mac, a local language model and ComfyUI share the same memory, and often do not fit at the same time. This tool answers "does this fit right now?" and can take turns for you: stop the model server, run queued ComfyUI jobs, start the model server again.

Python 3.9 or newer, standard library only.

**Status: early (0.2).** The whole cycle, including recovery after the arbiter is killed, is tested against the fake services in `examples/`. It has not been tested with a real model server or a real ComfyUI in this repository's checks. Try it on jobs you can afford to lose first.

> **Upgrade from 0.1.0.** In 0.1.0, `check --probe-only` always answered `"ok": true` with exit code 0, even when memory could not be read or the request was far too large. If a script of yours relies on that command, it was not protected. See the [changelog](CHANGELOG.md).

## Install

```sh
git clone https://github.com/zhouyi-xiaoxiao/apple-silicon-media-arbiter
cd apple-silicon-media-arbiter
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install .
```

A scheduler needs the full path of the commands, for example `/path/to/apple-silicon-media-arbiter/.venv/bin/asma-arbiter`.

## See it work

```bash
python3 examples/demo.py
```

This starts a fake model server and a fake ComfyUI on free ports, queues a job, and runs the cycle: stop the model server, run the job, start the server again, release the lock. Then it kills the arbiter in the middle of a job and lets the next run clean up. It loads no model and uses made-up memory numbers.

## What works out of the box, and what you connect

| | Without configuration | Needs your configuration |
| --- | --- | --- |
| `asma-arbiter status`, `asma-arbiter check` | yes | |
| `asma-arbiter enqueue`, `cancel` | yes | |
| `asma-arbiter run`, `recover` | | ComfyUI's address; to make room by stopping the model server, also its health URL, start and stop commands, and size |
| `asma-watchdog` | probes `http://127.0.0.1:8080/health` | the `llm` section, to probe another address or to restart the server |
| `asma-switch` | | the `llm` section and `profiles` |

Not included: a daemon (run `asma-arbiter run` yourself or from a scheduler), starting or stopping ComfyUI, and a command for audio servers (`AudioBackendClient` is a Python class only).

## Check memory

```bash
asma-arbiter status
asma-arbiter check --need-gb 2 --probe-only
```

`check` prints JSON with `ok` and a `reason`, and exits 0 only if the request fits. It exits 1 if it does not fit **or if memory cannot be read**, and 2 if an option or the config file is invalid. With `--probe-only` it changes nothing. Without it, a configured ComfyUI may be asked to unload its models before the answer is given.

The answer describes this moment. It reserves nothing: two programs that check at the same time can both be told yes. Jobs started through `asma-arbiter run` go one at a time, under a lock.

**Where the numbers come from**, first match wins:

1. `--memory-json PATH`
2. the environment variable `ASMA_MEMORY_JSON`
3. `memory.json_path` in the config file; a relative path there is relative to that file
4. [apple-silicon-memory-governor](https://github.com/zhouyi-xiaoxiao/apple-silicon-memory-governor)'s `live_memory.json`, in `$ASMG_STATE_DIR` or `~/.local/state/apple-silicon-memory-governor`, if it is fresh and valid
5. a direct probe with `vm_stat`, `ioreg` and `sysctl`

A source named in 1–3 is the only one used: if it is missing, malformed, or older than 10 seconds (`memory.max_age_sec`), the answer is no. The word `direct` in place of a path selects the direct probe.

**Limits.** A request fits if what is in use, the request and 3 GB of overhead (`memory.overhead_gb`) together stay under the hard cap. The cap is 80% of installed memory, with at least 4 GB left free: 102.4 GB on a 128 GB Mac, 12 GB on a 16 GB Mac. Change it with `--hard-cap-gb`, `ASMA_HARD_CAP_GB` or `memory.hard_cap_gb` in the config file. There is also a soft target of 92% of the cap (`--soft-target-gb` and so on). It has no effect on `check`: memory use has to be below it before `run` starts the model server again.

**What is counted** is wired memory and GPU allocations. Ordinary memory of other applications is not, because macOS can compress or swap it. With many large applications open, a request can fit by this measure and still make the machine swap. Nothing is admitted while the kernel reports critical memory pressure, while the governor is pausing or killing processes, or if the pressure is missing or not a known level.

## Run jobs

Copy [`examples/config.example.json`](examples/config.example.json) to `~/.asma/config.json` and edit it. The parts that matter:

| Setting | Meaning |
| --- | --- |
| `llm.health_url` | answers 200 when the model is ready, 503 while it loads (as `llama-server` does) |
| `llm.slots_url` | `llama-server`'s `/slots`, used to see whether the server is idle |
| `llm.start` | command as an array of strings. No shell is involved, so `~` and `$HOME` are not expanded. It may stay in the foreground or return at once |
| `llm.stop` | same. It has to stop the server for good, also while it is still loading and does not answer on its port yet. So stop the process or the launchd service instead of sending an HTTP request. A supervisor that restarts the server immediately defeats the purpose |
| `llm.memory_gb` | memory the model needs. It is only started again if this fits. To find the number, compare `wired_projected_gb` in `asma-arbiter status` with the server running and stopped |
| `llm.yield_policy` | `auto`: stop the server only after three idle polls. `force`: stop it even if busy. `none`: never stop it |
| `llm.start_timeout_sec`, `llm.stop_timeout_sec` | how long the server may take to become healthy (300 seconds) and to stop (60 seconds) |
| `comfy.url` | ComfyUI's address |
| `memory.settle_sec` | how long to wait for memory to be freed, for new memory data, and for ComfyUI to stop a cancelled workflow (30 seconds). Keep it well above the interval at which your telemetry is updated |

If there is no `slots_url`, or it cannot be read, `auto` does not stop the server. Use `force` for servers without such an endpoint.

`workflow.json` is a ComfyUI workflow saved in API format.

```bash
asma-arbiter enqueue --workflow workflow.json --need-gb 2 --kind image
asma-arbiter cancel JOB_ID
asma-arbiter enqueue --workflow workflow.json --need-gb 2 --kind image
asma-arbiter run
asma-arbiter recover
```

`run` works through the queue and exits. For each job it checks memory, then asks ComfyUI to unload models, then stops the model server, and goes only as far as needed. If the model server is loading, `run` first waits for it, up to `llm.start_timeout_sec`, because memory data does not show the model yet; if it is still loading then, the job stays queued. It does not stop the server if that would free too little for the job, if the server might not fit again afterwards, or while memory pressure is too high to start anything. At the end it starts the model server again if it had stopped it. If a job still does not fit, it stays queued and `run` exits 1. A job is stopped after 30 minutes (`--kind image`), 1 hour (`audio`) or 4 hours (`video`).

### If something is interrupted

- Ctrl-C, `SIGTERM` and closing the terminal: the workflow is cancelled, the job goes back to the queue, the model server is started again.
- `SIGKILL`, a crash or a reboot: the next `run` or `recover` does the same. The lock is a kernel `flock`, which the kernel releases when its holder is gone, so there is no stale lock to delete. (If the arbiter was just starting a command, the lock can last a moment longer, until that command runs. `run` and `recover` wait up to 10 seconds for it.) Before the model server is stopped, `yield.json` records that a restart is owed.
- ComfyUI stops answering in the middle of a job: `run` exits 1. The next `run` or `recover` cancels the workflow, or takes over its result if it was finished by then.
- The model server does not fit, memory pressure is too high, or the server does not come up: `run` exits 1 and says why. `recover` tries again.

A job that was cut off twice by a kill, a crash or a silent ComfyUI is marked failed instead of being tried a third time (`max_attempts`). Whenever something is left to do, `status` shows `needs_recovery`.

Nothing runs `recover` for you after a reboot. Call it at login or from a scheduler if you need that.

## Watchdog and profiles

```bash
asma-watchdog
asma-watchdog --once
asma-switch list
asma-switch use small
```

`asma-watchdog` only probes, and exits 0 if the server is healthy, otherwise 1. With `--once` it also restarts a server that refuses connections, or that gave no healthy answer three times in a row. After six restarts within an hour it makes only one attempt every 15 minutes until the server is healthy again. It does nothing while a job or a switch holds the lock, and does not stop a server when memory cannot be read or memory pressure is too high, because it could not start it again.

`asma-switch use` stops the server and starts it with another entry of `profiles`; a profile can have its own `start` and `memory_gb`. A model that can never fit is refused before anything is stopped, and so is every switch while memory cannot be read or memory pressure is too high. If the new model does not fit at the moment or does not become healthy, it goes back to the previous one. It does not wait for the server to be idle. The choice is written to the config file, and if the switch is interrupted, `asma-arbiter recover` starts the profile named there.

All three commands take `--config` (or `ASMA_CONFIG`) and `--state-dir` (or `ASMA_STATE_DIR`). They share one lock as long as they use the same state directory, by default the directory of the config file. So always name the config file by the same path, not once directly and once through a symbolic link, and give `--state-dir` as an absolute path. A relative `ASMA_STATE_DIR` is rejected.

## Development

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

[`docs/PROTOCOL.md`](docs/PROTOCOL.md) describes the lock and state files, for programs that want to cooperate. `python3 tests/readme_commands.py` runs the `bash` blocks of this file against the fake services, using the installed package.

MIT license. By [Zhouyi Xiaoxiao](https://zhouyixiaoxiao.com/).
