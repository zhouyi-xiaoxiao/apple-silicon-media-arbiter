"""Stand-ins for a model server, ComfyUI and the memory governor.

They speak just enough of the real HTTP interfaces for demo.py and the tests.
Memory use is made up: the fake governor publishes 1 GB, plus 2 GB while the
fake model server runs, plus 1 GB while the fake ComfyUI holds a model, plus
the number in the file other_gb, if there is one beside its own. No model is
loaded, and the machine's real memory is not looked at.
"""
from __future__ import annotations

import argparse
import json
import os
import socketserver
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

Routes = Callable[[str, str, dict], Optional[tuple]]


def call(port: int, path: str, payload: Any = None, timeout: float = 5.0) -> Any:
    """Small client; a POST if there is a payload."""
    body = None if payload is None else json.dumps(payload).encode()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(f"http://127.0.0.1:{port}{path}", body, timeout=timeout) as response:
        return json.loads(response.read() or b"null")


def log_event(path: Path, event: str) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": round(time.time(), 3), "event": event}) + "\n")


def serve(port: int, routes: Routes) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def answer(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                payload = {}
            code, value = routes(self.command, self.path, payload) or (404, {})
            body = json.dumps(value).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST = answer

        def log_message(self, *args: Any) -> None:
            pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def server_bind(self) -> None:
            # HTTPServer also looks up this machine's name, which can take half a
            # minute on a Mac. The port is not open until that is done.
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    return Server(("127.0.0.1", port), Handler)


def run_llm(port: int, events: Path, delay: float) -> None:
    """Like llama-server: /health answers 503 until the model is loaded."""
    ready_at = time.time() + delay
    stopping = threading.Event()

    def routes(method: str, path: str, payload: dict) -> Optional[tuple]:
        if path == "/health":
            if time.time() < ready_at:
                return 503, {"error": {"code": 503, "message": "Loading model"}}
            return 200, {"status": "ok"}
        if path == "/slots":
            return 200, [{"id": 0, "is_processing": False}]
        if path == "/shutdown" and method == "POST":
            stopping.set()
            return 200, {}
        return None

    server = serve(port, routes)
    log_event(events, "llm started")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stopping.wait()
    time.sleep(delay)
    log_event(events, "llm stopped")
    server.shutdown()
    server.server_close()


def stop_llm(port: int) -> None:
    """Good enough for a demo. A real stop command has to end the process, because a
    server that has not opened its port yet does not hear this request.
    """
    try:
        call(port, "/shutdown", {})
    except urllib.error.URLError:
        pass  # not running


def run_comfy(port: int, events: Path) -> None:
    """One worker, a queue, a history, /interrupt and /free."""
    lock = threading.Lock()
    pending: list = []
    running: list = []
    history: dict = {}
    interrupted = threading.Event()
    attempts: dict = {}
    state = {"holds_model": False}

    def work() -> None:
        while True:
            with lock:
                if pending:
                    running.append(pending.pop(0))
            if not running:
                time.sleep(0.02)
                continue
            _, prompt_id, workflow = running[0][:3]
            inputs = next(iter(workflow.values())).get("inputs", {})
            state["holds_model"] = True
            interrupted.clear()
            log_event(events, "workflow started")
            # A list gives the duration of the first, second, ... attempt.
            seconds = inputs.get("seconds", 0)
            if isinstance(seconds, list):
                attempt = attempts.get(str(workflow), 0)
                attempts[str(workflow)] = attempt + 1
                seconds = seconds[min(attempt, len(seconds) - 1)]
            stopped = interrupted.wait(seconds)
            outcome = "error" if stopped or inputs.get("fail") else "success"
            log_event(events, "workflow interrupted" if stopped else f"workflow {outcome}")
            with lock:
                history[prompt_id] = {
                    "outputs": {} if outcome == "error" else {
                        "1": {"images": [{"filename": "fake.png"}]}},
                    "status": {"status_str": outcome, "completed": outcome == "success"}}
                running.clear()

    def routes(method: str, path: str, payload: dict) -> Optional[tuple]:
        with lock:
            if path == "/prompt" and method == "POST":
                prompt_id = payload.get("prompt_id") or str(uuid.uuid4())
                pending.append([len(history), prompt_id, payload["prompt"], {}, []])
                return 200, {"prompt_id": prompt_id, "number": 0, "node_errors": {}}
            if path == "/queue" and method == "POST":
                drop = payload.get("delete", [])
                pending[:] = [entry for entry in pending if entry[1] not in drop]
                return 200, {}
            if path == "/queue":
                return 200, {"queue_running": list(running), "queue_pending": list(pending)}
            if path == "/interrupt" and method == "POST":
                interrupted.set()
                return 200, {}
            if path == "/free" and method == "POST":
                if not running:
                    state["holds_model"] = False
                return 200, {}
            if path.startswith("/history/"):
                prompt_id = path.rsplit("/", 1)[1]
                return 200, {prompt_id: history[prompt_id]} if prompt_id in history else {}
            if path == "/fake/memory":
                return 200, {"holds_model": state["holds_model"]}
        return None

    threading.Thread(target=work, daemon=True).start()
    serve(port, routes).serve_forever()


def run_governor(path: Path, llm_port: int, comfy_port: int) -> None:
    """Publish telemetry in the format of apple-silicon-memory-governor."""
    output = os.open(path, os.O_WRONLY | os.O_CREAT, 0o600)
    sequence = 0
    while True:
        used = 1.0
        try:
            call(llm_port, "/slots")
            used += 2.0
        except OSError:
            pass
        try:
            used += 1.0 if call(comfy_port, "/fake/memory")["holds_model"] else 0.0
        except OSError:
            pass
        try:
            used += float((path.parent / "other_gb").read_text())
        except (OSError, ValueError):
            pass
        sequence += 1
        document = json.dumps({
            "schema_version": 2, "telemetry_valid": True, "gpu_valid": True,
            "ts_epoch": time.time(), "sample_seq": sequence, "wired_projected_gb": used,
            "compressor_segment_pct": 0.0, "swap_used_gb": 0.0, "pressure_zone": "GREEN",
            "vm_pressure": "NORMAL"})
        # One padded write in place, so a reader always sees a whole document.
        os.pwrite(output, document.ljust(511).encode() + b"\n", 0)
        time.sleep(0.1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["llm", "stop-llm", "comfy", "governor"])
    parser.add_argument("--port", type=int)
    parser.add_argument("--comfy-port", type=int)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--memory-json", type=Path)
    parser.add_argument("--delay", type=float, default=0.3, help="model load and unload time")
    args = parser.parse_args()
    if args.role == "llm":
        run_llm(args.port, args.events, args.delay)
    elif args.role == "stop-llm":
        stop_llm(args.port)
    elif args.role == "comfy":
        run_comfy(args.port, args.events)
    else:
        run_governor(args.memory_json, args.port, args.comfy_port)


if __name__ == "__main__":
    main()
