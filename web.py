"""Browser entry point for the static (GitHub Pages) build, run by Pyodide.

The dashboard calls ``web.handle(method, path, body)`` instead of ``fetch``. Differences
from the server (``app.py``), all forced by the browser:

* no threads   - the demo database is pre-seeded at build time (scripts/build_site.py) and
                 shipped with the site; nothing is seeded on page load;
* no sleeping  - the FakeLLM's simulated network delay is off (answers are unaffected:
                 delay never changes text, so scores and the golden fingerprint are identical);
* no sockets   - only the FakeLLM is available; the OpenAI-compatible provider needs HTTP;
* persistence  - the SQLite file lives on Pyodide's IDBFS mount (IndexedDB); the page calls
                 FS.syncfs after every write so new traces and eval runs survive a reload.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import blackbox
from blackbox.store import Store
from demo.providers import FakeLLM
from demo.rag import PRESETS, RAGApp
from router import Api, ApiError

DB_PATH = "/data/blackbox.db"
MODE = {
    "mode": "static",
    "runtime": "Pyodide (Python compiled to WebAssembly), running in this browser tab",
    "provider": "FakeLLM only - real LLM providers need network sockets and run only in the server version",
}

_api: Api | None = None


def start(db_path: str = DB_PATH) -> dict[str, Any]:
    """Open the persisted database and wire up the instrumented demo app."""
    global _api
    store = Store(db_path, wal=False)
    blackbox.enable(store=store)
    llm = FakeLLM(simulate_latency=False)
    _api = Api(store, {name: RAGApp(cfg, llm=llm) for name, cfg in PRESETS.items()}, extra_health=MODE)
    return _api.health()


def handle(method: str, path: str, body: str | None = None) -> str:
    """Route one request; returns JSON ``{"status": int, "body": ...}`` (errors use ``{"detail": ...}``)."""
    if _api is None:
        return json.dumps({"status": 503, "body": {"detail": "engine not started"}})
    try:
        return json.dumps({"status": 200, "body": _api.handle(method, path, body)}, default=str)
    except ApiError as exc:
        return json.dumps({"status": exc.status, "body": {"detail": exc.detail}})
    except Exception as exc:  # surface Python errors in the UI instead of failing silently
        return json.dumps({"status": 500, "body": {"detail": f"{type(exc).__name__}: {exc}"}})


def reset(pristine_path: str, db_path: str = DB_PATH) -> dict[str, Any]:
    """Throw away browser-local changes: restore the shipped, pre-seeded database."""
    global _api
    if _api is not None:
        _api.store.close()
        _api = None
    blackbox.disable()
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(db_path + suffix).unlink(missing_ok=True)
    shutil.copyfile(pristine_path, db_path)
    return start(db_path)
