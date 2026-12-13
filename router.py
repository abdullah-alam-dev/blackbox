"""Framework-free API for the BLACK BOX dashboard.

Both front doors use this module:

* ``app.py``  - FastAPI, for ``uvicorn app:app`` (thin wrappers around :class:`Api` methods);
* ``web.py``  - the browser build on GitHub Pages, where Pyodide calls :meth:`Api.handle`
  instead of making HTTP requests.

Standard library only (plus this repo), so it imports under Pyodide.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import blackbox
from blackbox import evals, metrics, replay
from blackbox.pricing import DEMO_MODEL
from blackbox.store import Store
from blackbox.tracer import suspended
from demo.providers import FakeLLM, ProviderError
from demo.rag import RAGApp, make_target

ROOT = Path(__file__).resolve().parent
GOLDEN = ROOT / "evals" / "golden.jsonl"
BASELINE = ROOT / "evals" / "baseline.json"

TRACE_STATUSES = ("ok", "flagged", "refused", "error")
ASK_PRESETS = ("v1", "v2")

#: Golden-eval runs the dashboard can trigger: key -> (label, preset, overrides).
EVAL_RUNS: dict[str, tuple[str, str, dict[str, str]]] = {
    "baseline": ("on-demand: release 1.4.0", "v2", {}),
    "v1": ("on-demand: release 1.3.0", "v1", {}),
    "regress-prompt": ("on-demand: planted regression: loose v1 prompt", "v2", {"prompt": "v1"}),
    "regress-retriever": ("on-demand: planted regression: BM25-only retrieval", "v2",
                          {"retriever": "bm25", "rerank": "false", "exclude_archived": "false"}),
}


class ApiError(Exception):
    """An HTTP-style error: ``status`` (404, 422, 503, ...) and a human-readable ``detail``."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class Api:
    """All dashboard endpoints as plain methods over a :class:`Store`.

    ``apps`` maps the ask presets ('v1', 'v2') to instrumented :class:`RAGApp` instances.
    ``extra_health`` is merged into ``/api/health`` (the browser build reports its mode there).
    """

    def __init__(self, store: Store, apps: dict[str, RAGApp], extra_health: dict[str, Any] | None = None):
        self.store = store
        self.apps = apps
        self.seeding = False
        self.seed_error: str | None = None
        self.extra_health = extra_health or {}
        self._lock = threading.Lock()  # an eval run pauses recording; never interleave it with an ask

    # ------------------------------------------------------------------ reads
    def health(self) -> dict[str, Any]:
        return {"ok": True, "traces": self.store.count(), "seeding": self.seeding,
                "seed_error": self.seed_error, "version": blackbox.__version__, **self.extra_health}

    def summary(self, version: str | None = None) -> dict[str, Any]:
        rows = self.store.rows(version)
        return {
            "summary": metrics.summarize(rows),
            "by_version": {v: metrics.summarize(self.store.rows(v)) for v in self.store.versions()},
            "stage_latency": metrics.stage_latency(self.store.all_spans()),
            "versions": self.store.versions(),
            "seeding": self.seeding,
        }

    def timeseries(self, version: str | None = None) -> list[dict[str, Any]]:
        return metrics.timeseries(self.store.rows(version))

    def traces(self, status: str | None = None, version: str | None = None, q: str | None = None,
               limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        return self.store.list_traces(status=status, version=version, q=q, limit=limit, offset=offset)

    def _get(self, trace_id: str) -> dict[str, Any]:
        t = self.store.get_trace(trace_id)
        if t is None:
            raise ApiError(404, "trace not found")
        return t

    def trace_detail(self, trace_id: str) -> dict[str, Any]:
        t = self._get(trace_id)
        return {"trace": t, "timeline": replay.timeline(t), "claims": replay.explain(t)}

    def eval_runs(self) -> list[dict[str, Any]]:
        return self.store.list_eval_runs()

    # ----------------------------------------------------------------- writes
    def reexecute(self, trace_id: str) -> dict[str, Any]:
        t = self._get(trace_id)
        if t.get("model") != DEMO_MODEL:
            return {"replayable": False, "reason": f"deterministic re-execution needs {DEMO_MODEL}"}
        llm = FakeLLM()
        return replay.reexecute(t, lambda system, user: llm.complete(system, user).text)

    def ask(self, question: str, preset: str = "v2") -> dict[str, Any]:
        if self.seeding:
            raise ApiError(503, "demo data is still being seeded, try again in a few seconds")
        with self._lock:
            tracer = blackbox.get_tracer()
            if tracer is None or tracer.store is not self.store:  # never ask without recording
                blackbox.enable(store=self.store)
            try:
                res = self.apps[preset].ask(question.strip())
            except ProviderError as exc:
                raise ApiError(502, str(exc)) from exc
        return res.to_dict()

    def run_eval(self, run: str = "baseline") -> dict[str, Any]:
        """Score the golden set now, store the run, and gate it against evals/baseline.json."""
        if run not in EVAL_RUNS:
            raise ApiError(422, f"unknown eval run {run!r}; choose from {sorted(EVAL_RUNS)}")
        label, preset, overrides = EVAL_RUNS[run]
        cases = evals.load_golden(GOLDEN)
        baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        with self._lock, suspended():  # eval questions are scored, not recorded as traffic
            target = make_target(preset, **overrides)
            card = evals.run_eval(cases, target, config=target.config, golden_path="evals/golden.jsonl")
        record = evals.eval_run_record(card, label, target.config["app_version"], created_at=time.time())
        self.store.insert_eval_run(record)
        result = evals.gate(card, baseline)
        return {"id": record["id"], "label": label, "metrics": card.metrics, "counts": card.counts,
                "fingerprint": card.fingerprint, "gate": result.to_dict(), "exit_code": 0 if result.passed else 1}

    # ---------------------------------------------------------- request router
    def handle(self, method: str, path: str, body: Any = None) -> Any:
        """Route one request, e.g. ``handle("GET", "/api/traces?status=flagged&limit=5")``.

        Returns the JSON-ready payload or raises :class:`ApiError`, validating inputs the same
        way the FastAPI app does (unknown status filter -> 422, empty question -> 422, ...).
        """
        method = method.upper()
        parts = urlsplit(path)
        route = parts.path.rstrip("/") or "/"
        query = {k: v[-1] for k, v in parse_qs(parts.query, keep_blank_values=False).items()}
        if isinstance(body, (str, bytes)):
            try:
                body = json.loads(body) if body else {}
            except ValueError as exc:
                raise ApiError(422, "request body is not valid JSON") from exc
        body = body or {}
        if not isinstance(body, dict):
            raise ApiError(422, "request body must be a JSON object")

        def only(*allowed: str) -> None:
            if method not in allowed:
                raise ApiError(405, f"method {method} not allowed on {route}")

        if route == "/api/health":
            only("GET")
            return self.health()
        if route == "/api/summary":
            only("GET")
            return self.summary(query.get("version"))
        if route == "/api/timeseries":
            only("GET")
            return self.timeseries(query.get("version"))
        if route == "/api/traces":
            only("GET")
            status = query.get("status")
            if status is not None and status not in TRACE_STATUSES:
                raise ApiError(422, f"status must be one of {TRACE_STATUSES}")
            q = query.get("q")
            if q is not None and len(q) > 200:
                raise ApiError(422, "q must be at most 200 characters")
            limit = _int(query, "limit", 100, lo=1, hi=500)
            offset = _int(query, "offset", 0, lo=0)
            return self.traces(status, query.get("version"), q, limit, offset)
        if route == "/api/evals":
            only("GET")
            return self.eval_runs()
        if route == "/api/evals/run":
            only("POST")
            return self.run_eval(str(body.get("run", "baseline")))
        if route == "/api/ask":
            only("POST")
            question = body.get("question")
            if not isinstance(question, str) or not 1 <= len(question) <= 500:
                raise ApiError(422, "question must be a string of 1 to 500 characters")
            preset = body.get("preset", "v2")
            if preset not in ASK_PRESETS:
                raise ApiError(422, f"preset must be one of {ASK_PRESETS}")
            return self.ask(question, preset)
        segs = route.split("/")
        if len(segs) == 4 and segs[1:3] == ["api", "traces"]:
            only("GET")
            return self.trace_detail(segs[3])
        if len(segs) == 5 and segs[1:3] == ["api", "traces"] and segs[4] == "reexecute":
            only("POST")
            return self.reexecute(segs[3])
        raise ApiError(404, f"no route for {method} {route}")


def _int(query: dict[str, str], key: str, default: int, lo: int | None = None, hi: int | None = None) -> int:
    raw = query.get(key)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ApiError(422, f"{key} must be an integer") from exc
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ApiError(422, f"{key} must be between {lo} and {hi}" if hi is not None else f"{key} must be >= {lo}")
    return value
