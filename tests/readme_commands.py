"""Run every command in the README's bash blocks against the fake services.

Uses the installed commands on PATH, a temporary home directory, and a config
file at its default place. Blocks marked "sh" (installation, development) are
not run.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "examples"))

from demo import WAIT_SEC, Playground  # noqa: E402


def main() -> int:
    blocks = re.findall(r"^```bash\n(.*?)^```", (ROOT / "README.md").read_text(), re.M | re.S)
    commands = [line for block in blocks for line in block.splitlines() if line.strip()]
    failures = 0
    with tempfile.TemporaryDirectory() as directory, Playground(Path(directory)) as play:
        home = Path(directory) / "home"
        (home / ".asma").mkdir(parents=True)
        (home / ".asma" / "config.json").write_text(json.dumps(play.config))
        (home / "workflow.json").write_text(json.dumps(
            {"1": {"class_type": "FakeSampler", "inputs": {"seconds": 0.1}}}))
        (home / "examples").symlink_to(ROOT / "examples")
        env = {**os.environ, "HOME": str(home)}
        job_id = ""
        for command in commands:
            words = shlex.split(command.replace("JOB_ID", job_id))
            done = subprocess.run(words, cwd=home, env=env, capture_output=True,
                                  timeout=4 * WAIT_SEC)
            # The fake model server fills the memory, so this check has to say no.
            expected = 1 if words[:2] == ["asma-arbiter", "check"] else 0
            ok = done.returncode == expected
            failures += not ok
            print(f"{'ok' if ok else 'FAILED'} (exit {done.returncode}): {command}", flush=True)
            if not ok:
                print(done.stdout.decode() + done.stderr.decode())
            if words[:2] == ["asma-arbiter", "enqueue"] and ok:
                job_id = json.loads(done.stdout)["id"]
    print(f"{len(commands) - failures} of {len(commands)} README commands behaved as described")
    return 1 if failures or not commands else 0


if __name__ == "__main__":
    raise SystemExit(main())
