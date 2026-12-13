import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from blackbox import faithfulness
from demo import providers as P
from demo.rag import PRESETS, RAGApp, enforce_citations, make_config
from demo.retrieval import default_index, load_corpus, rerank


def test_corpus_loads_with_metadata():
    chunks = load_corpus()
    docs = {c.doc_id for c in chunks}
    assert len(docs) == 33 and len(chunks) >= 50
    assert {c.doc_id for c in chunks if c.status == "archived"} == {"price-list-2023", "refund-policy-legacy", "api-rate-limits-v1"}


def test_hybrid_retrieval_finds_relevant_chunk():
    hits = default_index().search("How many API keys can a workspace have?", top_k=3)
    assert hits[0].chunk.doc_id == "api-keys" and hits[0].score == 1.0
    assert all(0 < h.score <= 1.0 for h in hits)


def test_reranker_demotes_archived_docs():
    hits = default_index().search("How much does the Pro plan cost?", top_k=6)
    assert hits[0].chunk.doc_id == "price-list-2023"  # lexical retrieval alone prefers the stale doc
    assert rerank("How much does the Pro plan cost?", hits)[0].chunk.doc_id == "plans-pricing"


def test_v2_cites_supported_answer():
    res = RAGApp(PRESETS["v2"]).ask("How much does the Pro plan cost?")
    assert res.answer == "The Pro plan costs $59 per user per month [1]." and res.citations == [1]
    assert faithfulness.check(res.answer, res.passages).faithfulness == 1.0


@pytest.mark.parametrize("q", ["Who is the CEO of Lumen?", "Does Lumen have a Kubernetes operator?",
                               "What is the weather in Paris today?"])
def test_v2_refuses_out_of_scope(q):
    res = RAGApp(PRESETS["v2"]).ask(q)
    assert res.refused and res.answer == P.REFUSAL_TEXT and res.citations == []


def test_relevance_gate_refuses_without_calling_the_model():
    class Exploding:
        model = "x"

        def complete(self, system, user):
            raise AssertionError("model must not be called")

    res = RAGApp(PRESETS["v2"], llm=Exploding()).ask("zzzz qqqq")
    assert res.refused and res.refused_by == "relevance_gate"


def test_citation_enforcement_drops_uncited_and_out_of_range_sentences():
    assert enforce_citations("Good [1]. Uncited sentence. Bad [9].", 3) == "Good [1]."
    assert enforce_citations("Nothing cited.", 3) == ""


def test_v1_prompt_leaks_stale_belief_with_fabricated_citation():
    res = RAGApp(PRESETS["v1"]).ask("Is Lumen HIPAA compliant?")
    assert res.answer.startswith("Lumen is HIPAA compliant")
    report = faithfulness.check(res.answer, res.passages)
    assert report.n_unsupported == 1 and "polarity" in report.claims[0].reason


def test_fake_llm_is_deterministic_and_obeys_prompt():
    user = "Context:\n[1] Refund policy\nLumen refunds annual subscriptions within 30 days of purchase.\n\nQuestion: What is the refund window?\nAnswer:"
    a = P.FakeLLM().complete(P.GROUNDING_INSTRUCTION + ". " + P.REFUSAL_INSTRUCTION, user)
    b = P.FakeLLM().complete(P.GROUNDING_INSTRUCTION + ". " + P.REFUSAL_INSTRUCTION, user)
    assert a == b and a.text == "Lumen refunds annual subscriptions within 30 days of purchase [1]."
    assert "60 days" in P.FakeLLM().complete("be helpful", user).text  # no grounding -> stale belief


def test_fake_llm_failure_injection():
    llm = P.FakeLLM(fail_on_calls={2})
    llm.complete("s", "Question: x\n")
    with pytest.raises(P.ProviderError):
        llm.complete("s", "Question: x\n")


def test_make_config_parses_and_validates():
    cfg = make_config("v2", rerank="false", top_k="4", retriever="bm25")
    assert cfg.rerank is False and cfg.top_k == 4 and cfg.retriever == "bm25"
    with pytest.raises(ValueError):
        make_config("v2", nonsense="1")
    with pytest.raises(ValueError):
        make_config("v2", rerank="maybe")
    with pytest.raises(ValueError):
        make_config("v3")


# ---------------------------------------------------------------- optional provider
class _Stub(BaseHTTPRequestHandler):
    status = 200
    seen: list = []

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Stub.seen.append((self.path, self.headers["Authorization"], body))
        payload = ({"model": body["model"], "choices": [{"message": {"content": " Pro costs $59 [1]. "}}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": 7}} if _Stub.status == 200 else {"error": "nope"})
        data = json.dumps(payload).encode()
        self.send_response(_Stub.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def stub_server():
    srv = HTTPServer(("127.0.0.1", 0), _Stub)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()
    _Stub.status = 200
    _Stub.seen.clear()


def test_openai_compatible_provider_round_trip(stub_server):
    llm = P.provider_from_env({"BLACKBOX_PROVIDER": "openai", "OPENAI_API_KEY": "k", "BLACKBOX_MODEL": "m1",
                               "OPENAI_BASE_URL": stub_server})
    c = llm.complete("system", "user")
    assert (c.text, c.model, c.input_tokens, c.output_tokens) == ("Pro costs $59 [1].", "m1", 42, 7)
    path, auth, body = _Stub.seen[0]
    assert path == "/v1/chat/completions" and auth == "Bearer k" and body["temperature"] == 0
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    # and it plugs into the instrumented app unchanged
    res = RAGApp(PRESETS["v2"], llm=llm).ask("How much does the Pro plan cost?")
    assert res.answer == "Pro costs $59 [1]."


def test_openai_compatible_provider_http_error(stub_server):
    _Stub.status = 500
    llm = P.OpenAICompatibleLLM(stub_server, "k", "m1")
    with pytest.raises(P.ProviderError, match="HTTP 500"):
        llm.complete("s", "u")


def test_provider_from_env_selection():
    assert isinstance(P.provider_from_env({}), P.FakeLLM)
    with pytest.raises(P.ProviderError, match="GEMINI_API_KEY"):
        P.provider_from_env({"BLACKBOX_PROVIDER": "gemini", "BLACKBOX_MODEL": "x"})
    g = P.provider_from_env({"BLACKBOX_PROVIDER": "gemini", "GEMINI_API_KEY": "k", "BLACKBOX_MODEL": "x"})
    assert g.base_url == P.GEMINI_OPENAI_URL
    with pytest.raises(P.ProviderError):
        P.provider_from_env({"BLACKBOX_PROVIDER": "nope"})
