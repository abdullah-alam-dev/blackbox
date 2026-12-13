"""SQLite persistence for traces, spans, chunks and eval runs (stdlib only)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    started_at REAL NOT NULL,
    latency_ms REAL,
    status TEXT NOT NULL,
    error TEXT,
    traceback TEXT,
    question TEXT,
    system_prompt TEXT,
    prompt TEXT,
    model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    answer TEXT,
    refused INTEGER NOT NULL DEFAULT 0,
    citations TEXT,
    app_version TEXT,
    inputs TEXT,
    output TEXT,
    metadata TEXT,
    analysis TEXT,
    n_claims INTEGER,
    n_supported INTEGER,
    n_unsupported INTEGER,
    n_cited INTEGER
);
CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at);
CREATE TABLE IF NOT EXISTS spans (
    trace_id TEXT NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    name TEXT NOT NULL,
    start_offset_ms REAL NOT NULL,
    latency_ms REAL NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    data TEXT,
    PRIMARY KEY (trace_id, seq)
);
CREATE TABLE IF NOT EXISTS chunks (
    trace_id TEXT NOT NULL REFERENCES traces(id) ON DELETE CASCADE,
    stage TEXT NOT NULL,
    rank INTEGER NOT NULL,
    chunk_id TEXT,
    doc_id TEXT,
    title TEXT,
    text TEXT,
    score REAL,
    extra TEXT,
    PRIMARY KEY (trace_id, stage, rank)
);
CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    label TEXT,
    app_version TEXT,
    n_cases INTEGER,
    metrics TEXT NOT NULL,
    fingerprint TEXT,
    config TEXT,
    cases TEXT
);
"""

_JSON_TRACE_COLS = ("citations", "inputs", "output", "metadata", "analysis")
SUMMARY_COLS = (
    "id, name, started_at, latency_ms, status, error, question, model, input_tokens, output_tokens, "
    "cost_usd, answer, refused, app_version, n_claims, n_supported, n_unsupported, n_cited"
)


def _dumps(value: Any) -> str | None:
    return None if value is None else json.dumps(value, default=str, ensure_ascii=False)


def _loads(value: str | None) -> Any:
    return None if value is None else json.loads(value)


class Store:
    """Thread-safe SQLite store. One connection guarded by a lock (fine for a single process).

    ``wal=False`` uses a rollback journal instead of WAL (needed under Pyodide/IDBFS).
    """

    def __init__(self, path: str | Path = "blackbox.db", wal: bool = True):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.path != ":memory:":
                # WAL needs shared memory, which the browser (Emscripten) file system lacks.
                self._conn.execute(f"PRAGMA journal_mode={'WAL' if wal else 'DELETE'}")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ writes
    def insert_trace(self, record: dict[str, Any]) -> None:
        t = dict(record["trace"])
        for col in _JSON_TRACE_COLS:
            t[col] = _dumps(t.get(col))
        cols = list(t.keys())
        with self._lock:
            c = self._conn
            c.execute("BEGIN")
            try:
                c.execute(
                    f"INSERT INTO traces ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                    [t[k] for k in cols],
                )
                c.executemany(
                    "INSERT INTO spans VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (t["id"], s["seq"], s["name"], s["start_offset_ms"], s["latency_ms"],
                         s["status"], s.get("error"), _dumps(s.get("data")))
                        for s in record.get("spans", [])
                    ],
                )
                c.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (t["id"], ch["stage"], ch["rank"], ch.get("chunk_id"), ch.get("doc_id"),
                         ch.get("title"), ch.get("text"), ch.get("score"), _dumps(ch.get("extra")))
                        for ch in record.get("chunks", [])
                    ],
                )
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise

    def insert_eval_run(self, run: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO eval_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run["id"], run["created_at"], run.get("label"), run.get("app_version"), run.get("n_cases"),
                 _dumps(run["metrics"]), run.get("fingerprint"), _dumps(run.get("config")),
                 _dumps(run.get("cases"))),
            )

    def clear(self) -> None:
        with self._lock:
            for table in ("chunks", "spans", "traces", "eval_runs"):
                self._conn.execute(f"DELETE FROM {table}")

    # ------------------------------------------------------------------- reads
    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]

    def rows(self, version: str | None = None) -> list[dict[str, Any]]:
        sql, args = f"SELECT {SUMMARY_COLS} FROM traces", []
        if version:
            sql, args = sql + " WHERE app_version = ?", [version]
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql + " ORDER BY started_at", args)]

    def list_traces(
        self,
        status: str | None = None,
        version: str | None = None,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        where, args = [], []
        if status == "error":
            where.append("status = 'error'")
        elif status == "refused":
            where.append("status != 'error' AND refused = 1")
        elif status == "flagged":
            where.append("status != 'error' AND refused = 0 AND n_unsupported > 0")
        elif status == "ok":
            where.append("status != 'error' AND refused = 0 AND COALESCE(n_unsupported, 0) = 0")
        elif status:
            raise ValueError(f"unknown status filter: {status}")
        if version:
            where.append("app_version = ?")
            args.append(version)
        if q:
            where.append("(question LIKE ? OR answer LIKE ?)")
            args += [f"%{q}%", f"%{q}%"]
        sql = f"SELECT {SUMMARY_COLS} FROM traces"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY started_at DESC, id LIMIT ? OFFSET ?"
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, args + [limit, offset])]

    def versions(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute(
                "SELECT DISTINCT app_version FROM traces WHERE app_version IS NOT NULL ORDER BY app_version")]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM traces WHERE id = ?", (trace_id,)).fetchone()
            if row is None:
                return None
            spans = self._conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY seq", (trace_id,)).fetchall()
            chunks = self._conn.execute(
                "SELECT * FROM chunks WHERE trace_id = ? ORDER BY stage, rank", (trace_id,)).fetchall()
        trace = dict(row)
        for col in _JSON_TRACE_COLS:
            trace[col] = _loads(trace[col])
        trace["refused"] = bool(trace["refused"])
        trace["spans"] = [{**dict(s), "data": _loads(s["data"])} for s in spans]
        by_stage: dict[str, list[dict[str, Any]]] = {}
        for ch in chunks:
            d = dict(ch)
            d["extra"] = _loads(d["extra"])
            d.pop("trace_id")
            by_stage.setdefault(d.pop("stage"), []).append(d)
        trace["chunks"] = by_stage
        return trace

    def all_spans(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute("SELECT name, latency_ms FROM spans")]

    def list_eval_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM eval_runs ORDER BY created_at").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for col in ("metrics", "config", "cases"):
                d[col] = _loads(d[col])
            out.append(d)
        return out
