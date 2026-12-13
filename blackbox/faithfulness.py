"""Deterministic claim <-> chunk support checker.

The answer is split into claims (sentences). For every claim we search the
chunks that were actually shown to the model for the best evidence window
(one sentence, or two adjacent sentences, of a single chunk). A claim is
*supported* only if all three hold:

1. lexical coverage: >= ``threshold`` of the claim's content terms (stemmed,
   stopwords removed) appear in the evidence window or the chunk title;
2. numbers: every number in the claim appears in the evidence window;
3. polarity: the claim and the evidence agree on negation.

No model judges another model here: same inputs, same verdict, every run.
The check is deliberately conservative - paraphrase-heavy answers from real
LLMs can be flagged even when a human would accept them (see README).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from . import text as T

DEFAULT_THRESHOLD = 0.7


@dataclass
class ClaimVerdict:
    index: int
    text: str
    citations: list[int]
    supported: bool
    score: float
    passage: int | None  # 1-based passage number of the best evidence, None if no chunks
    chunk_id: str | None
    evidence: str | None
    matched_terms: list[str]
    missing_terms: list[str]
    reason: str
    cited_valid: bool  # has >= 1 citation and every citation points at a provided passage
    citation_correct: bool  # the best supporting passage is among the cited ones

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FaithfulnessReport:
    refused: bool
    claims: list[ClaimVerdict] = field(default_factory=list)

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def n_supported(self) -> int:
        return sum(1 for c in self.claims if c.supported)

    @property
    def n_unsupported(self) -> int:
        return self.n_claims - self.n_supported

    @property
    def n_cited(self) -> int:
        return sum(1 for c in self.claims if c.cited_valid)

    @property
    def faithfulness(self) -> float | None:
        return self.n_supported / self.n_claims if self.claims else None

    @property
    def citation_coverage(self) -> float | None:
        return self.n_cited / self.n_claims if self.claims else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "refused": self.refused,
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "n_unsupported": self.n_unsupported,
            "n_cited": self.n_cited,
            "faithfulness": self.faithfulness,
            "citation_coverage": self.citation_coverage,
            "claims": [c.to_dict() for c in self.claims],
        }


def _chunk_field(chunk: Any, name: str, default: Any = None) -> Any:
    if isinstance(chunk, dict):
        return chunk.get(name, default)
    return getattr(chunk, name, default)


def _windows(chunk_text: str) -> list[str]:
    sents = T.split_sentences(chunk_text)
    wins = list(sents)
    wins += [f"{a} {b}" for a, b in zip(sents, sents[1:])]
    return wins or [chunk_text]


def split_claims(answer: str) -> list[tuple[str, list[int]]]:
    """Return [(claim_text_without_markers, [cited passage numbers])]."""
    out = []
    for sent in T.split_sentences(answer):
        cites = T.extract_citations(sent)
        claim = T.strip_citations(sent)
        if T.content_set(claim):
            out.append((claim, cites))
    return out


def check_claim(
    claim: str, cites: list[int], chunks: list[Any], index: int = 0, threshold: float = DEFAULT_THRESHOLD
) -> ClaimVerdict:
    cterms = T.content_set(claim)
    cnums = T.numbers(claim)
    cneg = T.has_negation(claim)
    n_passages = len(chunks)
    cited_valid = bool(cites) and all(1 <= c <= n_passages for c in cites)

    best: tuple | None = None
    for pos, chunk in enumerate(chunks, start=1):
        title_terms = T.content_set(_chunk_field(chunk, "title", "") or "")
        for win in _windows(_chunk_field(chunk, "text", "") or ""):
            wterms = T.content_set(win) | title_terms
            matched = cterms & wterms
            cov = len(matched) / len(cterms) if cterms else 0.0
            nums_ok = cnums <= T.numbers(win)
            neg_ok = cneg == T.has_negation(win)
            ok = nums_ok and neg_ok and cov >= threshold
            key = (ok, cov, nums_ok, neg_ok, -pos)
            if best is None or key > best[0]:
                best = (key, pos, chunk, win, matched, nums_ok, neg_ok, cov)

    if best is None:
        return ClaimVerdict(
            index, claim, cites, False, 0.0, None, None, None, [], sorted(cterms),
            "no chunks were provided to the model", cited_valid, False,
        )

    _, pos, chunk, win, matched, nums_ok, neg_ok, cov = best
    supported = nums_ok and neg_ok and cov >= threshold
    if supported:
        reason = f"supported by passage [{pos}] ({cov:.0%} term coverage)"
    elif cov >= threshold and not nums_ok:
        missing_nums = sorted(cnums - T.numbers(win))
        found = sorted(T.numbers(win))
        reason = (
            f"number mismatch: claim states {', '.join(missing_nums)} but the closest evidence "
            f"(passage [{pos}]) states {', '.join(found) if found else 'no number'}"
        )
    elif cov >= threshold and not neg_ok:
        reason = f"polarity mismatch: claim and closest evidence (passage [{pos}]) disagree on negation"
    else:
        reason = f"no retrieved chunk supports this claim (best coverage {cov:.0%} in passage [{pos}])"
    return ClaimVerdict(
        index=index,
        text=claim,
        citations=cites,
        supported=supported,
        score=round(cov, 4),
        passage=pos,
        chunk_id=_chunk_field(chunk, "id"),
        evidence=win,
        matched_terms=sorted(matched),
        missing_terms=sorted(cterms - matched),
        reason=reason,
        cited_valid=cited_valid,
        citation_correct=supported and pos in cites,
    )


def check(
    answer: str, chunks: Iterable[Any], refused: bool = False, threshold: float = DEFAULT_THRESHOLD
) -> FaithfulnessReport:
    """Check every claim of ``answer`` against ``chunks`` (the passages shown to the model, in order)."""
    chunks = list(chunks)
    if refused or not answer:
        return FaithfulnessReport(refused=refused)
    claims = [
        check_claim(claim, cites, chunks, index=i, threshold=threshold)
        for i, (claim, cites) in enumerate(split_claims(answer))
    ]
    return FaithfulnessReport(refused=False, claims=claims)
