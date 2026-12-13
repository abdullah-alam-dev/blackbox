"""Reconstruct a recorded request as a step-by-step timeline, and re-execute it."""

from __future__ import annotations

import re
from typing import Any, Callable

from . import text as T

#: Which recorded chunk stage belongs to which span (demo naming; other spans still appear).
STAGE_FOR_SPAN = {"retrieve": "retrieved", "rerank": "reranked", "build_prompt": "prompt"}


def _movement(reranked: list[dict[str, Any]], retrieved: list[dict[str, Any]]) -> list[dict[str, Any]]:
    before = {c["chunk_id"]: c["rank"] for c in retrieved}
    out = []
    for c in reranked:
        prev = before.get(c["chunk_id"])
        out.append({**c, "previous_rank": prev, "moved": None if prev is None else prev - c["rank"]})
    return out


def timeline(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Ordered events: request -> each span (with its chunks) -> answer -> analysis."""
    chunks = trace.get("chunks") or {}
    events: list[dict[str, Any]] = [{
        "kind": "request",
        "title": "Request received",
        "offset_ms": 0.0,
        "question": trace.get("question"),
        "inputs": trace.get("inputs"),
        "app_version": trace.get("app_version"),
    }]
    used_stages = set()
    for s in trace.get("spans") or []:
        ev = {
            "kind": "span",
            "title": s["name"],
            "offset_ms": s["start_offset_ms"],
            "latency_ms": s["latency_ms"],
            "status": s["status"],
            "error": s.get("error"),
            "data": s.get("data"),
        }
        stage = STAGE_FOR_SPAN.get(s["name"])
        if stage and stage in chunks:
            used_stages.add(stage)
            ev["stage"] = stage
            ev["chunks"] = (
                _movement(chunks[stage], chunks.get("retrieved", [])) if stage == "reranked" else chunks[stage]
            )
        if s["name"] == "build_prompt":
            ev["system_prompt"] = trace.get("system_prompt")
            ev["prompt"] = trace.get("prompt")
        if s["name"] == "generate":
            ev["model"] = trace.get("model")
            ev["input_tokens"] = trace.get("input_tokens")
            ev["output_tokens"] = trace.get("output_tokens")
        events.append(ev)
    for stage, items in chunks.items():  # chunks recorded outside a recognised span
        if stage not in used_stages:
            events.append({"kind": "chunks", "title": f"{stage} chunks", "stage": stage, "chunks": items})
    if trace.get("status") == "error":
        events.append({"kind": "error", "title": "Request failed", "error": trace.get("error"),
                       "traceback": trace.get("traceback")})
    else:
        events.append({
            "kind": "answer",
            "title": "Refused" if trace.get("refused") else "Answer returned",
            "offset_ms": trace.get("latency_ms"),
            "answer": trace.get("answer"),
            "refused": trace.get("refused"),
            "citations": trace.get("citations"),
            "cost_usd": trace.get("cost_usd"),
        })
    if trace.get("analysis"):
        events.append({"kind": "analysis", "title": "Why did it say that?", "analysis": trace["analysis"]})
    return events


def mark_terms(text: str, terms: list[str] | set[str]) -> list[list[Any]]:
    """Split ``text`` into [segment, is_match] pairs; a word matches if its stem is in ``terms``."""
    terms = set(terms)
    out: list[list[Any]] = []
    for piece in re.split(r"([A-Za-z]+|\d+(?:[.,]\d+)*)", text):
        if not piece:
            continue
        low = piece.lower()
        hit = bool(re.fullmatch(r"[A-Za-z]+|\d+(?:[.,]\d+)*", piece)) and (
            (T.normalize_number(low) if low[0].isdigit() else T.stem(low)) in terms)
        if out and out[-1][1] == hit:
            out[-1][0] += piece
        else:
            out.append([piece, hit])
    return out


def explain(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Per claim: verdict + the exact chunk behind it (with its metadata), or None if unsupported."""
    analysis = trace.get("analysis") or {}
    chunks = trace.get("chunks") or {}
    # same fallback order the tracer used when it ran the analysis
    passages = chunks.get("prompt") or chunks.get("reranked") or chunks.get("retrieved") or []
    out = []
    for claim in analysis.get("claims", []):
        chunk = passages[claim["passage"] - 1] if claim.get("passage") and claim["passage"] <= len(passages) else None
        out.append({
            **claim,
            "chunk": chunk if claim["supported"] else None,
            "closest_chunk": chunk,
            "evidence_marked": mark_terms(claim["evidence"], claim["matched_terms"]) if claim.get("evidence") else [],
        })
    return out


def reexecute(trace: dict[str, Any], complete: Callable[[str, str], str]) -> dict[str, Any]:
    """Feed the recorded (system, user) prompt back into a provider and diff the raw output.

    ``complete(system, user) -> text``. With a deterministic provider the replay must be
    byte-identical; with a sampling provider the diff shows drift.
    """
    gen = next((s for s in trace.get("spans") or [] if s["name"] == "generate"), None)
    original = (gen or {}).get("data", {}) or {}
    original_text = original.get("raw_output")
    if original_text is None or trace.get("prompt") is None:
        return {"replayable": False, "reason": "trace has no recorded generate step"}
    replayed = complete(trace.get("system_prompt") or "", trace["prompt"])
    return {
        "replayable": True,
        "identical": replayed == original_text,
        "original": original_text,
        "replayed": replayed,
    }
