"""'Ask my docs' RAG app over the Lumen corpus, fully instrumented with BLACK BOX.

Pipeline: retrieve (hybrid BM25 + TF-IDF) -> rerank -> relevance gate -> build
prompt -> generate -> citation enforcement. Every stage is a traced span.

Two releases ship in the demo:
* ``v1`` (app 1.3.0) - the release that hallucinated: loose prompt (no grounding,
  no refusal rule), no reranker, no relevance gate, no citation enforcement.
* ``v2`` (app 1.4.0) - the fix: grounded prompt with a refusal rule, freshness-
  aware reranker, archived docs kept out of the prompt, relevance gate and
  citation enforcement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import blackbox
from blackbox import text as T

from .providers import REFUSAL_TEXT, FakeLLM, LLMProvider
from .retrieval import HybridIndex, default_index, rerank

PROMPTS = {
    "v1": (
        "You are Lumen's friendly support assistant. Answer the customer's question helpfully "
        "and confidently. Cite sources like [1]."
    ),
    "v2": (
        "You are Lumen's support assistant. Answer only using the numbered context passages. "
        "Every sentence must cite the passage it comes from, like [1]. "
        f"If the context does not contain the answer, reply exactly: {REFUSAL_TEXT}"
    ),
}


@dataclass(frozen=True)
class RAGConfig:
    app_version: str = "1.4.0"
    prompt: str = "v2"
    retriever: str = "hybrid"  # hybrid | bm25 | tfidf
    rerank: bool = True
    top_k: int = 6
    context_k: int = 3
    min_relevance: float = 0.25  # relevance gate on the top reranked/retrieved score; 0 disables
    exclude_archived: bool = True  # superseded docs stay indexed (auditable) but never reach the prompt
    enforce_citations: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRESETS = {
    "v1": RAGConfig(app_version="1.3.0", prompt="v1", rerank=False, min_relevance=0.0,
                    exclude_archived=False, enforce_citations=False),
    "v2": RAGConfig(),
}


def make_config(preset: str = "v2", **overrides: Any) -> RAGConfig:
    """Preset plus string/typed overrides (used by the CLI's --set key=value)."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    base = PRESETS[preset]
    typed: dict[str, Any] = {}
    for key, value in overrides.items():
        if key not in RAGConfig.__dataclass_fields__:
            raise ValueError(f"unknown config key {key!r}")
        current = getattr(base, key)
        if isinstance(value, str) and not isinstance(current, str):
            if isinstance(current, bool):
                if value.lower() not in ("true", "false", "on", "off", "1", "0", "yes", "no"):
                    raise ValueError(f"{key} expects a boolean, got {value!r}")
                value = value.lower() in ("true", "on", "1", "yes")
            else:
                value = type(current)(value)
        typed[key] = value
    cfg = replace(base, **typed)
    if cfg.prompt not in PROMPTS:
        raise ValueError(f"unknown prompt {cfg.prompt!r}; choose from {sorted(PROMPTS)}")
    return cfg


@dataclass
class RAGAnswer:
    question: str
    answer: str
    refused: bool
    refused_by: str | None
    citations: list[int]
    passages: list[dict[str, Any]]
    trace_id: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    ctx = "\n\n".join(f"[{i}] {p['title']}\n{p['text']}" for i, p in enumerate(passages, start=1))
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"


def enforce_citations(answer: str, n_passages: int) -> str:
    """Keep only sentences that cite at least one passage that was actually provided."""
    kept = [s for s in T.split_sentences(answer)
            if (c := T.extract_citations(s)) and all(1 <= x <= n_passages for x in c)]
    return " ".join(kept)


class RAGApp:
    def __init__(self, config: RAGConfig | None = None, llm: LLMProvider | None = None,
                 index: HybridIndex | None = None):
        self.config = config or PRESETS["v2"]
        self.llm = llm or FakeLLM()
        self.index = index or default_index()

    def ask(self, question: str) -> RAGAnswer:
        cfg = self.config
        with blackbox.trace("rag.ask", question=question, config=cfg.to_dict()) as t:
            t.record(app_version=cfg.app_version, question=question)

            with t.span("retrieve", mode=cfg.retriever, top_k=cfg.top_k):
                hits = self.index.search(question, top_k=cfg.top_k, mode=cfg.retriever)
                t.record_chunks("retrieved", [h.as_record() for h in hits])

            with t.span("rerank", enabled=cfg.rerank):
                ranked = rerank(question, hits) if cfg.rerank else hits
                t.record_chunks("reranked", [h.as_record() for h in ranked])

            if cfg.exclude_archived:
                ranked = [h for h in ranked if h.chunk.status != "archived"]
            passages = [h.as_record() for h in ranked[: cfg.context_k]]
            top = ranked[0].score if ranked else 0.0
            if not ranked or (cfg.min_relevance and top < cfg.min_relevance):
                with t.span("relevance_gate", top_score=round(top, 6), threshold=cfg.min_relevance):
                    pass
                t.record(answer=REFUSAL_TEXT, refused=True, citations=[], refused_by="relevance_gate")
                return RAGAnswer(question, REFUSAL_TEXT, True, "relevance_gate", [], passages, t.id)

            with t.span("build_prompt", prompt_version=cfg.prompt, passages=len(passages)):
                system, user = PROMPTS[cfg.prompt], build_prompt(question, passages)
                t.record_chunks("prompt", passages)
                t.record(system_prompt=system, prompt=user)

            with t.span("generate") as s:
                completion = self.llm.complete(system, user)
                s.set(model=completion.model, raw_output=completion.text)
                t.record(model=completion.model, input_tokens=completion.input_tokens,
                         output_tokens=completion.output_tokens)

            answer = completion.text
            refused_by = "model" if answer.strip() == REFUSAL_TEXT else None
            if cfg.enforce_citations and refused_by is None:
                with t.span("enforce_citations") as s:
                    enforced = enforce_citations(answer, len(passages))
                    s.set(dropped_sentences=len(T.split_sentences(answer)) - len(T.split_sentences(enforced)))
                    if not enforced:
                        enforced, refused_by = REFUSAL_TEXT, "citation_enforcement"
                    answer = enforced
            refused = refused_by is not None
            citations = [] if refused else sorted({c for s in T.split_sentences(answer) for c in T.extract_citations(s)})
            t.record(answer=answer, refused=refused, citations=citations, refused_by=refused_by)
            return RAGAnswer(question, answer, refused, refused_by, citations, passages, t.id)


def make_target(preset: str = "v2", **overrides: Any):
    """Eval target factory used by ``blackbox eval``: question -> {answer, refused, chunks}."""
    app = RAGApp(make_config(preset, **overrides))

    def target(question: str) -> dict[str, Any]:
        res = app.ask(question)
        return {"answer": res.answer, "refused": res.refused, "chunks": res.passages,
                "citations": res.citations}

    target.config = app.config.to_dict()  # type: ignore[attr-defined]
    return target
