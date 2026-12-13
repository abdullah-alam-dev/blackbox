"""BLACK BOX dashboard + API.  Run:  uvicorn app:app  ->  http://localhost:8000

The endpoint logic lives in ``router.py`` (framework-free, shared with the browser build
``web.py``); this module only adds HTTP plumbing, validation and the background seeding.

Environment:
  BLACKBOX_DB        trace database path (default: blackbox.db)
  BLACKBOX_AUTOSEED  1 (default) seeds a simulated week of demo traffic when the DB is empty
  BLACKBOX_PROVIDER  fake (default) | openai | gemini  - provider used by the live "Ask" box
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import blackbox
from blackbox.store import Store
from demo.providers import provider_from_env
from demo.rag import PRESETS, RAGApp
from router import EVAL_RUNS, Api, ApiError

STATIC = Path(__file__).parent / "static"


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    preset: Literal["v1", "v2"] = "v2"


class EvalRunBody(BaseModel):
    run: Literal[tuple(EVAL_RUNS)] = "baseline"  # type: ignore[valid-type]


class State:
    api: Api | None = None


state = State()


def _seed_in_background(api: Api) -> None:
    from demo.seed import seed

    api.seeding = True
    try:
        seed(api.store, simulate_latency=True, reset=False)
    except Exception as exc:  # surfaced on /api/health
        api.seed_error = f"{type(exc).__name__}: {exc}"
    finally:
        blackbox.enable(store=api.store)
        api.seeding = False


def _call(fn: Callable[..., Any], *args: Any) -> Any:
    try:
        return fn(*args)
    except ApiError as exc:
        raise HTTPException(exc.status, exc.detail) from exc


def create_app(db_path: str | None = None, autoseed: bool | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = db_path or os.environ.get("BLACKBOX_DB", "blackbox.db")
        store = Store(path)
        blackbox.enable(store=store)
        llm = provider_from_env(simulate_latency=True, seed=int(time.time()))
        state.api = api = Api(store, {name: RAGApp(cfg, llm=llm) for name, cfg in PRESETS.items()})
        seed_wanted = autoseed if autoseed is not None else os.environ.get("BLACKBOX_AUTOSEED", "1") != "0"
        if seed_wanted and store.count() == 0:
            api.seeding = True
            threading.Thread(target=_seed_in_background, args=(api,), daemon=True).start()
        yield
        blackbox.disable()

    app = FastAPI(title="BLACK BOX", description="The flight recorder for AI apps", lifespan=lifespan)

    def api() -> Api:
        assert state.api is not None
        return state.api

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return api().health()

    @app.get("/api/summary")
    def summary(version: str | None = None) -> dict[str, Any]:
        return api().summary(version)

    @app.get("/api/timeseries")
    def timeseries(version: str | None = None) -> list[dict[str, Any]]:
        return api().timeseries(version)

    @app.get("/api/traces")
    def traces(
        status: Literal["ok", "flagged", "refused", "error"] | None = None,
        version: str | None = None,
        q: str | None = Query(None, max_length=200),
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> list[dict[str, Any]]:
        return api().traces(status, version, q, limit, offset)

    @app.get("/api/traces/{trace_id}")
    def trace_detail(trace_id: str) -> dict[str, Any]:
        return _call(api().trace_detail, trace_id)

    @app.post("/api/traces/{trace_id}/reexecute")
    def reexecute(trace_id: str) -> dict[str, Any]:
        return _call(api().reexecute, trace_id)

    @app.post("/api/ask")
    def ask(body: AskBody) -> dict[str, Any]:
        return _call(api().ask, body.question, body.preset)

    @app.get("/api/evals")
    def eval_runs() -> list[dict[str, Any]]:
        return api().eval_runs()

    @app.post("/api/evals/run")
    def run_eval(body: EvalRunBody) -> dict[str, Any]:
        return _call(api().run_eval, body.run)

    return app


app = create_app()
