"""Safe, byte-oriented process and HTTP primitives."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Mapping, Optional, Sequence


def run_bytes(cmd: Sequence[str], timeout: float = 2.0,
              env: Optional[Mapping[str, str]] = None) -> tuple[int, str, str]:
    """Run *cmd* without universal text mode and decode output safely."""
    try:
        completed = subprocess.run(list(cmd), capture_output=True, text=False,
                                  timeout=timeout, check=False, env=env)
        stdout = (completed.stdout or b"").decode("utf-8", "replace")
        stderr = (completed.stderr or b"").decode("utf-8", "replace")
        return completed.returncode, stdout, stderr
    except subprocess.TimeoutExpired as exc:
        return int(getattr(os, "EX_TEMPFAIL", 75)), "", str(exc)
    except OSError as exc:
        return int(getattr(os, "EX_OSERR", 71)), "", str(exc)


def pid_alive(pid: int) -> bool:
    """Return whether a process exists, treating permission as existence."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except (ProcessLookupError, OverflowError, OSError, TypeError, ValueError):
        return False
    return True


def parse_ps_cputime(raw: str) -> Optional[float]:
    """Parse ps TIME values in ``SS``, ``MM:SS`` or ``HH:MM:SS`` forms."""
    value = raw.strip()
    if not value:
        return None
    days = 0.0
    if "-" in value:
        day_part, value = value.split("-", 1)
        try:
            days = float(day_part) * 86400.0
        except ValueError:
            return None
    parts = value.split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    if len(numbers) == 1:
        return days + numbers[0]
    if len(numbers) == 2:
        return days + numbers[0] * 60.0 + numbers[1]
    if len(numbers) == 3:
        return days + numbers[0] * 3600.0 + numbers[1] * 60.0 + numbers[2]
    return None


def process_cpu_seconds(pid: int) -> Optional[float]:
    """Read process CPU time using portable ``ps`` output."""
    if pid <= 0:
        return None
    rc, out, _ = run_bytes(["ps", "-o", "time=", "-p", str(pid)], timeout=2.0)
    if rc != 0:
        return None
    return parse_ps_cputime(out)


def parse_json(text: str) -> Any:
    """Like json.loads, but absurdly deep nesting is a ValueError too."""
    try:
        return json.loads(text)
    except RecursionError:
        raise ValueError("JSON is nested too deeply") from None


def refused(exc: BaseException) -> bool:
    """True only if nothing is listening, as opposed to not answering."""
    return isinstance(getattr(exc, "reason", exc), ConnectionRefusedError)


def _opener(url: str) -> urllib.request.OpenerDirector:
    """Talk to this machine directly, even when a proxy is configured."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "localhost" or host == "::1" or host.startswith("127."):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def http_json(url: str, method: str = "GET", payload: Any = None,
              timeout: float = 10.0) -> Any:
    """Perform a JSON HTTP request using only the standard library.

    Raises OSError if there was no complete answer, which includes the HTTPError
    of an answer outside 2xx, and ValueError if the answer is not JSON.
    """
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=headers,
                                     method=method.upper())
    try:
        with _opener(url).open(request, timeout=timeout) as response:
            raw = response.read()
    except http.client.HTTPException as exc:  # for example, cut off half-way
        raise ConnectionError(f"broken HTTP answer: {exc!r}") from exc
    if not raw:
        return {}
    return parse_json(raw.decode("utf-8"))


def health_status(ask: Callable[[], Any]) -> str:
    """Call the health URL and read the answer: ok, loading or unknown.

    ``ask`` is a call of ``http_json``. Its OSError passes through, except that
    HTTP 503 means loading, as it does for llama-server.
    """
    try:
        answer = ask()
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return "loading"
        raise
    except ValueError:
        return "ok"  # a 2xx answer that is not JSON
    status = answer.get("status", "ok") if isinstance(answer, dict) else "ok"
    if status in ("ok", "no slot available"):  # older llama-servers, when busy
        return "ok"
    return "loading" if status == 503 or str(status).startswith("loading") else "unknown"
