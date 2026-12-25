"""Durable SQLite media job queue."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional


# Somebody was working on it. A cancelled job keeps its prompt until ComfyUI has let go of it.
UNFINISHED = "status='running' OR (status='cancelled' AND prompt_id IS NOT NULL)"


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
          error_json TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
          attempts INTEGER NOT NULL DEFAULT 0, prompt_id TEXT
        )
        """)
        self._add_column("attempts INTEGER NOT NULL DEFAULT 0")
        self._add_column("prompt_id TEXT")
        self._connection.execute("CREATE INDEX IF NOT EXISTS idx_jobs_queue ON jobs(status, created_at)")
        self._connection.execute("CREATE INDEX IF NOT EXISTS idx_jobs_dedupe ON jobs(dedupe_key, created_at)")
        self._connection.commit()

    def _add_column(self, definition: str) -> None:
        """Bring a database written by 0.1.0 up to date."""
        try:
            self._connection.execute(f"ALTER TABLE jobs ADD COLUMN {definition}")
        except sqlite3.OperationalError as exc:
            if "duplicate column" not in str(exc):
                raise

    def close(self) -> None:
        self._connection.close()

    def enqueue(self, kind: str, model: str, client: str, dedupe_key: str,
                params: dict[str, Any], window_sec: float = 600.0) -> dict[str, Any]:
        now = time.time()
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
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
            return self.get(jid) or {}

    def get(self, jid: str) -> Optional[dict[str, Any]]:
        row = self._connection.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return dict(row) if row else None

    def update(self, jid: str, preserve_cancelled: bool = False, **fields: Any) -> bool:
        with self._lock:
            current = self.get(jid)
            if current is None:
                return False
            if not fields:
                return True
            fields.setdefault("updated_at", time.time())
            # Decided inside the UPDATE, so a cancel from another process that
            # lands at this moment is not overwritten.
            columns = ", ".join(
                "status=CASE WHEN status='cancelled' THEN status ELSE ? END"
                if key == "status" and preserve_cancelled else f"{key}=?" for key in fields)
            values = [json.dumps(value) if isinstance(value, (dict, list)) else value
                      for value in fields.values()]
            values.append(jid)
            self._connection.execute(f"UPDATE jobs SET {columns} WHERE id=?", values)
            self._connection.commit()
            return True

    def cancel(self, jid: str) -> bool:
        """Cancel a job that has not finished yet."""
        with self._lock:
            changed = self._connection.execute(
                "UPDATE jobs SET status='cancelled',updated_at=? "
                "WHERE id=? AND status IN ('queued','running')", (time.time(), jid))
            self._connection.commit()
            return changed.rowcount > 0

    def is_cancelled(self, jid: str) -> bool:
        job = self.get(jid)
        return job is not None and job["status"] == "cancelled"

    def unfinished(self) -> list[dict[str, Any]]:
        """Jobs that somebody was working on, including cancels not yet carried out."""
        rows = self._connection.execute(f"SELECT * FROM jobs WHERE {UNFINISHED}").fetchall()
        return [dict(row) for row in rows]

    def counts(self) -> dict[str, int]:
        rows = self._connection.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status")
        return {row[0]: row[1] for row in rows}

    def put_back(self, jid: str, count_attempt: bool = True) -> None:
        """Return a claimed job to the queue, unless it was cancelled meanwhile."""
        with self._lock:
            self._connection.execute(
                "UPDATE jobs SET status='queued',prompt_id=NULL,updated_at=?,attempts=attempts-? "
                "WHERE id=? AND status='running'", (time.time(), 0 if count_attempt else 1, jid))
            self._connection.commit()

    def next_queued(self) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._connection.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                return None
            changed = self._connection.execute(
                "UPDATE jobs SET status='running',attempts=attempts+1,updated_at=? WHERE id=? AND status='queued'",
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
