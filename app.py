"""BLACK BOX dashboard + API.  Run:  uvicorn app:app  ->  http://localhost:8000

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
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import blackbox
from blackbox import metrics, replay
from blackbox.pricing import DEMO_MODEL
from blackbox.store import Store
from demo.providers import FakeLLM, ProviderError, provider_from_env
from demo.rag import PRESETS, RAGApp

STATIC = Path(__file__).parent / "static"


class AskBody(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    preset: Literal["v1", "v2"] = "v2"


class State:
    store: Store
    seeding: bool = False
    seed_error: str | None = None
    apps: dict[str, RAGApp] = {}


state = State()


def _seed_in_background(store: Store) -> None:
    from demo.seed import seed

    state.seeding = True
    try:
        seed(store, simulate_latency=True, reset=False)
    except Exception as exc:  # surfaced on /api/health
        state.seed_error = f"{type(exc).__name__}: {exc}"
    finally:
        blackbox.enable(store=store)
        state.seeding = False


def create_app(db_path: str | None = None, autoseed: bool | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = db_path or os.environ.get("BLACKBOX_DB", "blackbox.db")
        state.store = Store(path)
        state.seed_error = None
        blackbox.enable(store=state.store)
        llm = provider_from_env(simulate_latency=True, seed=int(time.time()))
        state.apps = {name: RAGApp(cfg, llm=llm) for name, cfg in PRESETS.items()}
        seed_wanted = autoseed if autoseed is not None else os.environ.get("BLACKBOX_AUTOSEED", "1") != "0"
        if seed_wanted and state.store.count() == 0:
            state.seeding = True
            threading.Thread(target=_seed_in_background, args=(state.store,), daemon=True).start()
        yield
        blackbox.disable()

    app = FastAPI(title="BLACK BOX", description="The flight recorder for AI apps", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "traces": state.store.count(), "seeding": state.seeding,
                "seed_error": state.seed_error, "version": blackbox.__version__}

    @app.get("/api/summary")
    def summary(version: str | None = None) -> dict[str, Any]:
        rows = state.store.rows(version)
        return {
            "summary": metrics.summarize(rows),
            "by_version": {v: metrics.summarize(state.store.rows(v)) for v in state.store.versions()},
            "stage_latency": metrics.stage_latency(state.store.all_spans()),
            "versions": state.store.versions(),
            "seeding": state.seeding,
        }

    @app.get("/api/timeseries")
    def timeseries(version: str | None = None) -> list[dict[str, Any]]:
        return metrics.timeseries(state.store.rows(version))

    @app.get("/api/traces")
    def traces(
        status: Literal["ok", "flagged", "refused", "error"] | None = None,
        version: str | None = None,
        q: str | None = Query(None, max_length=200),
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ) -> list[dict[str, Any]]:
        return state.store.list_traces(status=status, version=version, q=q, limit=limit, offset=offset)

    @app.get("/api/traces/{trace_id}")
    def trace_detail(trace_id: str) -> dict[str, Any]:
        t = state.store.get_trace(trace_id)
        if t is None:
            raise HTTPException(404, "trace not found")
        return {"trace": t, "timeline": replay.timeline(t), "claims": replay.explain(t)}

    @app.post("/api/traces/{trace_id}/reexecute")
    def reexecute(trace_id: str) -> dict[str, Any]:
        t = state.store.get_trace(trace_id)
        if t is None:
            raise HTTPException(404, "trace not found")
        if t.get("model") != DEMO_MODEL:
            return {"replayable": False, "reason": f"deterministic re-execution needs {DEMO_MODEL}"}
        llm = FakeLLM()
        return replay.reexecute(t, lambda system, user: llm.complete(system, user).text)

    @app.post("/api/ask")
    def ask(body: AskBody) -> dict[str, Any]:
        if state.seeding:
            raise HTTPException(503, "demo data is still being seeded, try again in a few seconds")
        tracer = blackbox.get_tracer()
        if tracer is None or tracer.store is not state.store:  # never ask without recording
            blackbox.enable(store=state.store)
        try:
            res = state.apps[body.preset].ask(body.question.strip())
        except ProviderError as exc:
            raise HTTPException(502, str(exc)) from exc
        return res.to_dict()

    @app.get("/api/evals")
    def eval_runs() -> list[dict[str, Any]]:
        return state.store.list_eval_runs()

    return app


app = create_app()
