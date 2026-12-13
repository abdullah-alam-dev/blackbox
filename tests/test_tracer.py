import asyncio
import time

import pytest

import blackbox
from blackbox.store import Store

CHUNK = {"id": "refund#0", "doc_id": "refund", "title": "Refund policy",
         "text": "Lumen refunds annual subscriptions within 30 days of purchase.", "score": 0.91, "status": "current"}


def _full_request(question):
    with blackbox.trace("ask", question=question) as t:
        with t.span("retrieve") as s:
            t.record_chunks("retrieved", [CHUNK, {**CHUNK, "id": "x#1", "score": 0.4}])
            s.set(top_k=2)
        with t.span("rerank"):
            t.record_chunks("reranked", [{**CHUNK, "id": "x#1", "score": 0.5}, CHUNK])
        t.record_chunks("prompt", [CHUNK])
        with t.span("generate"):
            t.record(model="fake-llm-1", system_prompt="sys", prompt="user prompt", input_tokens=120,
                     output_tokens=14, answer="Lumen refunds annual subscriptions within 14 days of purchase [1].",
                     refused=False, custom_flag="yes")
        return t.id


def test_context_manager_captures_every_field(tracer):
    tid = _full_request("refund window?")
    t = tracer.store.get_trace(tid)
    assert t["question"] == "refund window?" and t["status"] == "ok" and t["app_version"] == "test"
    assert t["model"] == "fake-llm-1" and t["system_prompt"] == "sys" and t["prompt"] == "user prompt"
    assert (t["input_tokens"], t["output_tokens"]) == (120, 14)
    assert t["cost_usd"] == pytest.approx(120 * 0.5e-6 + 14 * 1.5e-6)
    assert t["answer"].startswith("Lumen refunds") and t["citations"] == [1] and t["refused"] is False
    assert t["latency_ms"] > 0 and t["started_at"] > 0
    assert [s["name"] for s in t["spans"]] == ["retrieve", "rerank", "generate"]
    assert t["spans"][0]["data"] == {"top_k": 2}
    assert [c["chunk_id"] for c in t["chunks"]["retrieved"]] == ["refund#0", "x#1"]
    assert [c["chunk_id"] for c in t["chunks"]["reranked"]] == ["x#1", "refund#0"]
    assert t["chunks"]["retrieved"][0]["score"] == 0.91 and t["chunks"]["retrieved"][0]["extra"] == {"status": "current"}
    assert t["metadata"] == {"custom_flag": "yes"}
    # faithfulness analysis against the prompt chunks: the 14-day claim is unsupported
    assert (t["n_claims"], t["n_unsupported"], t["n_cited"]) == (1, 1, 1)
    assert "number mismatch" in t["analysis"]["claims"][0]["reason"]


def test_span_timings_are_ordered_and_nested_in_trace(tracer):
    with blackbox.trace("ask") as t:
        with t.span("a"):
            time.sleep(0.01)
        with t.span("b"):
            pass
    rec = tracer.store.get_trace(t.id)
    a, b = rec["spans"]
    assert a["latency_ms"] >= 9 and b["start_offset_ms"] >= a["start_offset_ms"] + a["latency_ms"] - 0.01
    assert rec["latency_ms"] >= a["latency_ms"] + b["latency_ms"]


def test_decorator_captures_inputs_output_and_question(tracer):
    @blackbox.trace
    def answer(question, top_k=3):
        blackbox.record(answer="ok")
        return {"answer": "ok"}

    answer("hello?", top_k=5)
    row = tracer.store.rows()[0]
    t = tracer.store.get_trace(row["id"])
    assert t["name"].endswith("answer") and t["inputs"] == {"question": "hello?", "top_k": 5}
    assert t["question"] == "hello?" and t["output"] == {"answer": "ok"}


def test_errors_are_recorded_and_reraised(tracer):
    @blackbox.trace("boom")
    def fail(question):
        with blackbox.span("generate"):
            raise TimeoutError("upstream 504")

    with pytest.raises(TimeoutError):
        fail("q")
    t = tracer.store.get_trace(tracer.store.rows()[0]["id"])
    assert t["status"] == "error" and t["error"] == "TimeoutError: upstream 504"
    assert "Traceback" in t["traceback"] and t["spans"][0]["status"] == "error"


def test_nested_trace_becomes_span(tracer):
    @blackbox.trace("inner")
    def inner():
        return 1

    with blackbox.trace("outer"):
        inner()
    assert tracer.store.count() == 1
    t = tracer.store.get_trace(tracer.store.rows()[0]["id"])
    assert t["name"] == "outer" and [s["name"] for s in t["spans"]] == ["inner"] and t["output"] is None


def test_async_functions_are_traced(tracer):
    @blackbox.trace
    async def ask(question):
        with blackbox.span("generate"):
            await asyncio.sleep(0)
        return "done"

    assert asyncio.run(ask("async?")) == "done"
    assert tracer.store.rows()[0]["question"] == "async?"


def test_disabled_tracer_is_a_noop():
    blackbox.disable()
    calls = []

    @blackbox.trace
    def f(x):
        calls.append(x)
        blackbox.record(answer="a")
        with blackbox.span("s") as s:
            s.set(k=1)
        return x * 2

    with blackbox.trace("cm") as t:
        t.record(answer="x")
        t.record_chunks("retrieved", [CHUNK])
    assert f(2) == 4 and calls == [2] and t.id is None


def test_chunk_objects_are_normalized(tracer):
    class Hit:
        def __init__(self):
            self.id, self.text, self.score, self.title = "c1", "text", 0.5, "T"

    with blackbox.trace("ask") as t:
        t.record_chunks("retrieved", [Hit(), "raw string chunk"])
    got = tracer.store.get_trace(t.id)["chunks"]["retrieved"]
    assert got[0]["chunk_id"] == "c1" and got[0]["score"] == 0.5 and got[1]["text"] == "raw string chunk"
    with pytest.raises(ValueError):
        t.record_chunks("bogus", [])


def test_refusal_detected_when_not_recorded(tracer):
    with blackbox.trace("ask") as t:
        t.record(answer="I can't answer that from the Lumen documentation.")
    assert tracer.store.get_trace(t.id)["refused"] is True


def test_storage_failure_never_breaks_the_app(tracer):
    tracer.store.close()  # every write will now fail

    @blackbox.trace
    def ask(question):
        return "still works"

    assert ask("q") == "still works"
    assert tracer.write_errors == 1


def test_one_line_enable_uses_env_path(tmp_path, monkeypatch):
    monkeypatch.setenv("BLACKBOX_DB", str(tmp_path / "env.db"))
    t = blackbox.enable()
    with blackbox.trace("ask", question="x"):
        pass
    assert t.store.path.endswith("env.db") and Store(str(tmp_path / "env.db")).count() == 1
