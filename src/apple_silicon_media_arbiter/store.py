"""Durable SQLite media job queue."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional


class SQLiteJobStore:
    """WAL-backed queue with idempotency and cancellation preservation."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(self.path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.execute("PRAGMA busy_timeout=5000")
        self._connection.executescript("""
        CREATE TABLE IF NOT EXISTS jobs (
          id TEXT PRIMARY KEY, kind TEXT NOT NULL, model TEXT NOT NULL,
          client TEXT NOT NULL, dedupe_key TEXT NOT NULL, status TEXT NOT NULL,
          progress REAL NOT NULL DEFAULT 0, eta_sec REAL, params_json TEXT NOT NULL,
          artifacts_json TEXT NOT NULL DEFAULT '[]', text_out TEXT NOT NULL DEFAULT '',
          error_json TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
        )
        """)
        self._connection.execute("CREATE INDEX IF NOT EXISTS idx_jobs_queue ON jobs(status, created_at)")
        self._connection.execute("CREATE INDEX IF NOT EXISTS idx_jobs_dedupe ON jobs(dedupe_key, created_at)")
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def enqueue(self, kind: str, model: str, client: str, dedupe_key: str,
                params: dict[str, Any], window_sec: float = 600.0) -> dict[str, Any]:
        now = time.time()
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM jobs WHERE dedupe_key=? AND created_at>=? "
                "AND status NOT IN ('failed', 'cancelled') ORDER BY created_at DESC LIMIT 1",
                (dedupe_key, now - window_sec)).fetchone()
            if row is not None:
                return dict(row)
            jid = uuid.uuid4().hex
            self._connection.execute(
                "INSERT INTO jobs(id,kind,model,client,dedupe_key,status,params_json,created_at,updated_at) "
                "VALUES(?,?,?,?,?,'queued',?,?,?)",
                (jid, kind, model, client, dedupe_key, json.dumps(params), now, now))
            self._connection.commit()
            return self.get(jid) or {}

    def get(self, jid: str) -> Optional[dict[str, Any]]:
        row = self._connection.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return dict(row) if row else None

    def update(self, jid: str, preserve_cancelled: bool = False, **fields: Any) -> bool:
        with self._lock:
            current = self.get(jid)
            if current is None:
                return False
            if preserve_cancelled and current["status"] == "cancelled":
                fields.pop("status", None)
            if not fields:
                return True
            fields.setdefault("updated_at", time.time())
            columns = ", ".join(f"{key}=?" for key in fields)
            values = [json.dumps(value) if isinstance(value, (dict, list)) else value
                      for value in fields.values()]
            values.append(jid)
            self._connection.execute(f"UPDATE jobs SET {columns} WHERE id=?", values)
            self._connection.commit()
            return True

    def cancel(self, jid: str) -> bool:
        return self.update(jid, status="cancelled")

    def next_queued(self) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._connection.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                return None
            changed = self._connection.execute(
                "UPDATE jobs SET status='running',updated_at=? WHERE id=? AND status='queued'",
                (time.time(), row["id"]))
            self._connection.commit()
            return self.get(row["id"]) if changed.rowcount else None

    def reap_stale_running(self, active_job_id: Optional[str], worker_alive: bool,
                           max_age_sec: float = 180.0) -> int:
        cutoff = time.time() - max_age_sec
        with self._lock:
            rows = self._connection.execute(
                "SELECT id FROM jobs WHERE status='running' AND updated_at<?", (cutoff,)).fetchall()
            count = 0
            for row in rows:
                jid = row["id"]
                if worker_alive and active_job_id == jid:
                    continue
                self._connection.execute("UPDATE jobs SET status='queued',updated_at=? WHERE id=? AND status='running'", (time.time(), jid))
                count += 1
            self._connection.commit()
            return count
