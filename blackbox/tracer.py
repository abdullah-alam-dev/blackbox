"""BLACK BOX tracer SDK - record every LLM request end to end.

    import blackbox
    blackbox.enable("blackbox.db")            # one line; zero config otherwise

    @blackbox.trace                            # or: with blackbox.trace("ask", question=q) as t:
    def ask(question):
        with blackbox.span("retrieve"):
            chunks = search(question)
            blackbox.record_chunks("retrieved", chunks)
        ...
        blackbox.record(model="gpt-x", prompt=prompt, input_tokens=812, output_tokens=64, answer=text)
        return text

Until ``enable()`` is called every API here is a cheap no-op, so instrumented
code runs unchanged in environments without a recorder. Tracing never breaks
the host app: storage failures are counted and logged, not raised.
"""

from __future__ import annotations

import functools
import inspect
import logging
import os
import re
import time
import traceback as tb
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterable, Iterator

from . import faithfulness, pricing
from . import text as T
from .store import Store

log = logging.getLogger("blackbox")

#: Fields with dedicated columns; anything else passed to record() lands in ``metadata``.
TRACE_FIELDS = frozenset({
    "question", "system_prompt", "prompt", "model", "input_tokens", "output_tokens", "cost_usd",
    "answer", "refused", "citations", "app_version", "output",
})
CHUNK_STAGES = ("retrieved", "reranked", "prompt")
_REFUSAL = re.compile(
    r"\b(i can(?:no|')t answer|i (?:do not|don't) know|not (?:found )?in the (?:provided )?(?:context|documents?)"
    r"|unable to answer)\b",
    re.I,
)


class Tracer:
    """Holds configuration and the store. Create via :func:`enable`."""

    def __init__(
        self,
        db_path: str | None = None,
        *,
        app_version: str | None = None,
        clock: Callable[[], float] | None = None,
        analyze: bool = True,
        store: Store | None = None,
    ):
        self.store = store or Store(db_path or os.environ.get("BLACKBOX_DB", "blackbox.db"))
        self.app_version = app_version
        self.clock = clock or time.time
        self.analyze = analyze
        self.write_errors = 0
        self.traces_written = 0

    def write(self, record: dict[str, Any]) -> None:
        try:
            self.store.insert_trace(record)
            self.traces_written += 1
        except Exception:  # never let the recorder take the app down
            self.write_errors += 1
            log.exception("blackbox: failed to persist trace %s", record["trace"].get("id"))


_tracer: Tracer | None = None
_current: ContextVar["Trace | None"] = ContextVar("blackbox_current_trace", default=None)


def enable(
    db_path: str | None = None,
    *,
    app_version: str | None = None,
    clock: Callable[[], float] | None = None,
    analyze: bool = True,
    store: Store | None = None,
) -> Tracer:
    """Turn recording on (process-wide). ``db_path`` defaults to $BLACKBOX_DB or ./blackbox.db."""
    global _tracer
    _tracer = Tracer(db_path, app_version=app_version, clock=clock, analyze=analyze, store=store)
    return _tracer


def disable() -> None:
    global _tracer
    _tracer = None


def get_tracer() -> Tracer | None:
    return _tracer


@contextmanager
def suspended() -> Iterator[None]:
    """Temporarily stop recording (e.g. while scoring an eval run), then restore the same tracer."""
    global _tracer
    previous, _tracer = _tracer, None
    try:
        yield
    finally:
        _tracer = previous


def current_trace() -> "Trace | None":
    return _current.get()


# --------------------------------------------------------------------------- spans
class Span:
    __slots__ = ("name", "seq", "data", "status", "error", "start_offset_ms", "latency_ms", "_t0")

    def __init__(self, name: str, seq: int, start_offset_ms: float, data: dict[str, Any]):
        self.name = name
        self.seq = seq
        self.data = dict(data)
        self.status = "ok"
        self.error: str | None = None
        self.start_offset_ms = start_offset_ms
        self.latency_ms = 0.0
        self._t0 = time.perf_counter()

    def set(self, **data: Any) -> "Span":
        self.data.update(data)
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq, "name": self.name, "start_offset_ms": round(self.start_offset_ms, 4),
            "latency_ms": round(self.latency_ms, 4), "status": self.status, "error": self.error,
            "data": self.data or None,
        }


class _NullSpan:
    def set(self, **data: Any) -> "_NullSpan":
        return self


_NULL_SPAN = _NullSpan()


# -------------------------------------------------------------------------- traces
def _chunk_get(chunk: Any, *names: str) -> Any:
    for name in names:
        if isinstance(chunk, dict):
            if name in chunk:
                return chunk[name]
        elif hasattr(chunk, name):
            return getattr(chunk, name)
    return None


def normalize_chunk(chunk: Any, stage: str, rank: int) -> dict[str, Any]:
    """Accept dicts or objects exposing id/text/score(/doc_id/title); keep extra dict keys."""
    known = {"id", "chunk_id", "doc_id", "title", "text", "score"}
    extra = {k: v for k, v in chunk.items() if k not in known} if isinstance(chunk, dict) else None
    if isinstance(chunk, str):
        chunk = {"text": chunk}
    score = _chunk_get(chunk, "score")
    return {
        "stage": stage,
        "rank": rank,
        "chunk_id": _chunk_get(chunk, "chunk_id", "id"),
        "doc_id": _chunk_get(chunk, "doc_id"),
        "title": _chunk_get(chunk, "title"),
        "text": _chunk_get(chunk, "text"),
        "score": None if score is None else float(score),
        "extra": extra or None,
    }


class Trace:
    """One recorded request. Usually obtained from ``with trace(...) as t``."""

    def __init__(self, tracer: Tracer, name: str, inputs: dict[str, Any] | None = None):
        self.tracer = tracer
        self.id = uuid.uuid4().hex
        self.name = name
        self.started_at = tracer.clock()
        self._t0 = time.perf_counter()
        self.inputs = inputs or {}
        self.fields: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.spans: list[Span] = []
        self.chunks: dict[str, list[dict[str, Any]]] = {}
        self.status = "ok"
        self.error: str | None = None
        self.traceback: str | None = None
        self.latency_ms: float | None = None
        q = self.inputs.get("question") or self.inputs.get("query")
        if isinstance(q, str):
            self.fields["question"] = q

    # -- recording API
    def record(self, **fields: Any) -> "Trace":
        for key, value in fields.items():
            if key in TRACE_FIELDS:
                self.fields[key] = value
            else:
                self.metadata[key] = value
        return self

    def record_chunks(self, stage: str, chunks: Iterable[Any]) -> "Trace":
        """Record chunks for a stage: 'retrieved', 'reranked' or 'prompt' (order = rank)."""
        if stage not in CHUNK_STAGES:
            raise ValueError(f"stage must be one of {CHUNK_STAGES}, got {stage!r}")
        self.chunks[stage] = [normalize_chunk(c, stage, i) for i, c in enumerate(chunks, start=1)]
        return self

    @contextmanager
    def span(self, name: str, **data: Any) -> Iterator[Span]:
        offset = (time.perf_counter() - self._t0) * 1000
        s = Span(name, len(self.spans), offset, data)
        self.spans.append(s)
        try:
            yield s
        except BaseException as exc:
            s.status, s.error = "error", f"{type(exc).__name__}: {exc}"
            raise
        finally:
            s.latency_ms = (time.perf_counter() - s._t0) * 1000

    # -- lifecycle
    def _fail(self, exc: BaseException) -> None:
        self.status = "error"
        self.error = f"{type(exc).__name__}: {exc}"
        self.traceback = "".join(tb.format_exception(type(exc), exc, exc.__traceback__))

    def _analysis_chunks(self) -> list[dict[str, Any]] | None:
        for stage in ("prompt", "reranked", "retrieved"):
            if stage in self.chunks:
                return self.chunks[stage]
        return None

    def to_record(self) -> dict[str, Any]:
        f = dict(self.fields)
        answer = f.get("answer")
        if answer is not None and not isinstance(answer, str):
            answer = str(answer)
        refused = f.get("refused")
        if refused is None:
            refused = bool(answer) and bool(_REFUSAL.search(answer))
        citations = f.get("citations")
        if citations is None and answer:
            citations = sorted({c for s in T.split_sentences(answer) for c in T.extract_citations(s)})
        cost = f.get("cost_usd")
        if cost is None:
            cost = pricing.estimate_cost(f.get("model"), f.get("input_tokens"), f.get("output_tokens"))

        analysis = None
        counts: dict[str, int | None] = {"n_claims": None, "n_supported": None, "n_unsupported": None, "n_cited": None}
        chunks = self._analysis_chunks()
        if self.tracer.analyze and self.status == "ok" and answer is not None and chunks is not None:
            report = faithfulness.check(answer, chunks, refused=bool(refused))
            analysis = report.to_dict()
            counts = {k: analysis[k] for k in counts}

        trace = {
            "id": self.id,
            "name": self.name,
            "started_at": self.started_at,
            "latency_ms": None if self.latency_ms is None else round(self.latency_ms, 4),
            "status": self.status,
            "error": self.error,
            "traceback": self.traceback,
            "question": f.get("question"),
            "system_prompt": f.get("system_prompt"),
            "prompt": f.get("prompt"),
            "model": f.get("model"),
            "input_tokens": f.get("input_tokens"),
            "output_tokens": f.get("output_tokens"),
            "cost_usd": cost,
            "answer": answer,
            "refused": int(bool(refused)),
            "citations": citations,
            "app_version": f.get("app_version") or self.tracer.app_version,
            "inputs": self.inputs or None,
            "output": f.get("output"),
            "metadata": self.metadata or None,
            "analysis": analysis,
            **counts,
        }
        chunks_out = [c for stage in CHUNK_STAGES for c in self.chunks.get(stage, [])]
        return {"trace": trace, "spans": [s.to_dict() for s in self.spans], "chunks": chunks_out}

    def finish(self) -> dict[str, Any]:
        self.latency_ms = (time.perf_counter() - self._t0) * 1000
        record = self.to_record()
        self.tracer.write(record)
        return record


class _NullTrace:
    """Returned when tracing is disabled: accepts the full API, records nothing."""

    id = None

    def record(self, **fields: Any) -> "_NullTrace":
        return self

    def record_chunks(self, stage: str, chunks: Iterable[Any]) -> "_NullTrace":
        return self

    @contextmanager
    def span(self, name: str, **data: Any) -> Iterator[_NullSpan]:
        yield _NULL_SPAN


_NULL_TRACE = _NullTrace()


# ------------------------------------------------------------------ public helpers
@contextmanager
def _trace_cm(name: str, inputs: dict[str, Any]) -> Iterator[Any]:
    tracer = _tracer
    parent = _current.get()
    if tracer is None:
        yield _NULL_TRACE
        return
    if parent is not None:  # nested trace -> becomes a span of the outer request
        with parent.span(name, **({"inputs": inputs} if inputs else {})):
            yield parent
        return
    t = Trace(tracer, name, inputs)
    token = _current.set(t)
    try:
        yield t
    except BaseException as exc:
        t._fail(exc)
        raise
    finally:
        _current.reset(token)
        t.finish()


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return repr(value)


def _bind_inputs(fn: Callable[..., Any], args: tuple, kwargs: dict) -> dict[str, Any]:
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        items = {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
    except (TypeError, ValueError):
        items = {"args": args, **kwargs}
    return {k: _jsonable(v) for k, v in items.items()}


def _decorate(fn: Callable[..., Any], name: str | None) -> Callable[..., Any]:
    span_name = name or fn.__qualname__

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if _tracer is None:
                return await fn(*args, **kwargs)
            is_root = _current.get() is None
            with _trace_cm(span_name, _bind_inputs(fn, args, kwargs)) as t:
                result = await fn(*args, **kwargs)
                if is_root and t.fields.get("output") is None:
                    t.record(output=_jsonable(result))
                return result
        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if _tracer is None:
            return fn(*args, **kwargs)
        is_root = _current.get() is None
        with _trace_cm(span_name, _bind_inputs(fn, args, kwargs)) as t:
            result = fn(*args, **kwargs)
            if is_root and t.fields.get("output") is None:
                t.record(output=_jsonable(result))
            return result
    return wrapper


class trace:
    """``@trace``, ``@trace("name")`` or ``with trace("name", **inputs) as t:``.

    Inside an active trace, a nested ``trace`` records a span instead of a new request.
    """

    def __new__(cls, arg: Any = None, /, **inputs: Any) -> Any:
        if callable(arg):  # bare @trace
            return _decorate(arg, None)
        return super().__new__(cls)

    def __init__(self, arg: str | None = None, /, **inputs: Any):
        self.name = arg or "request"
        self.inputs = inputs
        self._cm: Any = None

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        return _decorate(fn, self.name if self.name != "request" else None)

    def __enter__(self) -> Any:
        self._cm = _trace_cm(self.name, self.inputs)
        return self._cm.__enter__()

    def __exit__(self, *exc: Any) -> Any:
        return self._cm.__exit__(*exc)


def span(name: str, **data: Any) -> Any:
    """Time a stage of the current request (no-op outside a trace)."""
    t = _current.get()
    return t.span(name, **data) if t is not None else _NULL_TRACE.span(name)


def record(**fields: Any) -> None:
    """Attach fields (answer, model, tokens, prompt, ...) to the current request."""
    t = _current.get()
    if t is not None:
        t.record(**fields)


def record_chunks(stage: str, chunks: Iterable[Any]) -> None:
    t = _current.get()
    if t is not None:
        t.record_chunks(stage, chunks)
