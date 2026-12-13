import blackbox
from blackbox import replay
from blackbox.store import Store
from demo.providers import FakeLLM
from demo.rag import PRESETS, RAGApp


def _ask(question, preset="v1"):
    return RAGApp(PRESETS[preset]).ask(question)


def test_replay_reconstructs_request_exactly(tracer):
    res = _ask("Is SSO available on the Pro plan?")
    stored = tracer.store.get_trace(res.trace_id)
    # the stored chunks are exactly the passages the app put in the prompt, in order
    assert [c["chunk_id"] for c in stored["chunks"]["prompt"]] == [p["id"] for p in res.passages]
    assert [c["text"] for c in stored["chunks"]["prompt"]] == [p["text"] for p in res.passages]
    assert stored["answer"] == res.answer
    tl = replay.timeline(stored)
    assert [e["kind"] for e in tl] == ["request", "span", "span", "span", "span", "answer", "analysis"]
    assert [e["title"] for e in tl if e["kind"] == "span"] == ["retrieve", "rerank", "build_prompt", "generate"]
    gen = next(e for e in tl if e["title"] == "generate")
    assert gen["model"] == "fake-llm-1" and gen["data"]["raw_output"] == res.answer
    bp = next(e for e in tl if e["title"] == "build_prompt")
    assert bp["prompt"] == stored["prompt"] and "Question: Is SSO available" in bp["prompt"]


def test_seeded_hallucination_is_flagged_and_traced_to_chunk(tracer):
    res = _ask("Is SSO available on the Pro plan?")
    claims = replay.explain(tracer.store.get_trace(res.trace_id))
    assert len(claims) == 1
    bad = claims[0]
    assert not bad["supported"] and bad["chunk"] is None and bad["cited_valid"]
    assert bad["text"] == "SSO is included on every paid plan, including Pro."
    assert bad["closest_chunk"]["chunk_id"].startswith("sso#")


def test_stale_chunk_answer_is_traced_to_archived_chunk(tracer):
    res = _ask("How much does the Pro plan cost?")
    claims = replay.explain(tracer.store.get_trace(res.trace_id))
    assert "$49" in res.answer
    assert claims[0]["supported"] and claims[0]["chunk"]["chunk_id"] == "price-list-2023#0"
    assert claims[0]["chunk"]["extra"]["status"] == "archived"
    assert any(seg[1] for seg in claims[0]["evidence_marked"])


def test_explain_falls_back_to_retrieved_chunks(tracer):
    with blackbox.trace("ask") as t:
        t.record_chunks("retrieved", [{"id": "c1", "text": "Pro costs $59 per month."}])
        t.record(answer="Pro costs $59 per month [1].")
    claims = replay.explain(tracer.store.get_trace(t.id))
    assert claims[0]["supported"] and claims[0]["chunk"]["chunk_id"] == "c1"


def test_rerank_movement_is_reconstructed(tracer):
    res = _ask("How much does the Pro plan cost?", preset="v2")
    tl = replay.timeline(tracer.store.get_trace(res.trace_id))
    rer = next(e for e in tl if e["title"] == "rerank")
    archived = next(c for c in rer["chunks"] if c["chunk_id"] == "price-list-2023#0")
    assert archived["previous_rank"] == 1 and archived["moved"] < 0


def test_reexecute_is_byte_identical_and_detects_drift(tracer):
    res = _ask("What is the API rate limit?", preset="v2")
    t = tracer.store.get_trace(res.trace_id)
    llm = FakeLLM()
    assert replay.reexecute(t, lambda s, u: llm.complete(s, u).text)["identical"] is True
    drift = replay.reexecute(t, lambda s, u: "something else")
    assert drift["identical"] is False and drift["replayed"] == "something else"
    assert replay.reexecute({"spans": []}, lambda s, u: "")["replayable"] is False


def test_store_filters_and_eval_runs():
    store = Store(":memory:")
    blackbox.enable(store=store)
    _ask("Is SSO available on the Pro plan?")      # flagged
    _ask("Who is the CEO of Lumen?", preset="v2")  # refused
    _ask("How many charts can a dashboard have?", preset="v2")  # ok
    assert len(store.list_traces(status="flagged")) == 1
    assert len(store.list_traces(status="refused")) == 1
    assert len(store.list_traces(status="ok")) == 1
    assert len(store.list_traces(version="1.4.0")) == 2
    assert store.list_traces(q="dashboard")[0]["question"].startswith("How many charts")
    assert store.get_trace("missing") is None
    store.insert_eval_run({"id": "r1", "created_at": 1.0, "metrics": {"a": 1}, "cases": [], "n_cases": 0})
    assert store.list_eval_runs()[0]["metrics"] == {"a": 1}
    store.clear()
    assert store.count() == 0 and store.list_eval_runs() == []
