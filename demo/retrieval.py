"""Corpus loading, hybrid retrieval (BM25 + TF-IDF cosine) and a feature-based reranker.

Pure Python, no numpy: the corpus is ~70 chunks, so exact scoring is instant.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from blackbox import text as T

DOCS_DIR = Path(__file__).parent / "docs"


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str
    status: str  # "current" | "archived"
    updated: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25: float = 0.0
    tfidf: float = 0.0
    rerank: float | None = None

    def as_record(self) -> dict:
        """Shape stored by the tracer (extra keys land in the chunk's ``extra``)."""
        return {
            "id": self.chunk.id, "doc_id": self.chunk.doc_id, "title": self.chunk.title,
            "text": self.chunk.text, "score": round(self.score, 6),
            "bm25": round(self.bm25, 6), "tfidf": round(self.tfidf, 6),
            "status": self.chunk.status, "updated": self.chunk.updated,
        }


def _parse_doc(path: Path) -> tuple[dict[str, str], str]:
    raw = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not raw.startswith("---\n"):
        raise ValueError(f"{path.name}: missing front matter")
    head, body = raw[4:].split("\n---\n", 1)
    meta = {}
    for line in head.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    for required in ("title", "updated", "status"):
        if required not in meta:
            raise ValueError(f"{path.name}: front matter lacks {required!r}")
    return meta, body.strip()


@lru_cache(maxsize=4)
def load_corpus(docs_dir: str | None = None) -> tuple[Chunk, ...]:
    """One chunk per paragraph. Chunk id = '<doc-id>#<paragraph index>'."""
    chunks = []
    for path in sorted(Path(docs_dir or DOCS_DIR).glob("*.md")):
        meta, body = _parse_doc(path)
        for i, para in enumerate(p.strip() for p in body.split("\n\n") if p.strip()):
            chunks.append(Chunk(f"{path.stem}#{i}", path.stem, meta["title"], " ".join(para.split()),
                                meta["status"], meta["updated"]))
    return tuple(chunks)


class HybridIndex:
    """BM25 (k1=1.5, b=0.75) + TF-IDF cosine, each max-normalised, blended by ``alpha``."""

    def __init__(self, chunks: tuple[Chunk, ...], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(T.content_terms(f"{c.title} {c.text}")) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        n = len(chunks)
        df = Counter(term for d in self.docs for term in d)
        self.bm25_idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tfidf_idf = {t: math.log((n + 1) / (f + 1)) + 1 for t, f in df.items()}
        self.vectors = [self._vector(d) for d in self.docs]

    def _vector(self, counts: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.tfidf_idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def bm25(self, query_terms: list[str]) -> list[float]:
        scores = []
        for d, dl in zip(self.docs, self.lengths):
            s = 0.0
            for t in set(query_terms):
                tf = d.get(t)
                if tf:
                    s += self.bm25_idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            scores.append(s)
        return scores

    def cosine(self, query_terms: list[str]) -> list[float]:
        q = self._vector(Counter(query_terms))
        return [sum(w * v.get(t, 0.0) for t, w in q.items()) for v in self.vectors]

    def search(self, query: str, top_k: int = 6, mode: str = "hybrid", alpha: float = 0.5) -> list[Hit]:
        terms = T.content_terms(query)
        bm = self.bm25(terms)
        cos = self.cosine(terms)
        bm_max = max(bm) or 1.0
        cos_max = max(cos) or 1.0
        hits = []
        for c, b, v in zip(self.chunks, bm, cos):
            if mode == "bm25":
                score = b / bm_max
            elif mode == "tfidf":
                score = v / cos_max
            elif mode == "hybrid":
                score = alpha * b / bm_max + (1 - alpha) * v / cos_max
            else:
                raise ValueError(f"unknown retrieval mode {mode!r}")
            if score > 0:
                hits.append(Hit(c, score, b, v))
        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return hits[:top_k]


def rerank(query: str, hits: list[Hit], archived_penalty: float = 0.5) -> list[Hit]:
    """Feature reranker: query-term coverage, retrieval score, title match, freshness.

    rerank = (0.5 * coverage + 0.3 * retrieval_score + 0.2 * title_overlap) * freshness
    where freshness = ``archived_penalty`` for superseded docs, else 1.0.
    """
    q = T.content_set(query)
    out = []
    for h in hits:
        body = T.content_set(f"{h.chunk.title} {h.chunk.text}")
        title = T.content_set(h.chunk.title)
        coverage = len(q & body) / len(q) if q else 0.0
        title_overlap = len(q & title) / len(q) if q else 0.0
        fresh = archived_penalty if h.chunk.status == "archived" else 1.0
        score = (0.5 * coverage + 0.3 * h.score + 0.2 * title_overlap) * fresh
        out.append(Hit(h.chunk, score, h.bm25, h.tfidf, rerank=score))
    out.sort(key=lambda h: (-h.score, h.chunk.id))
    return out


@lru_cache(maxsize=4)
def default_index(docs_dir: str | None = None) -> HybridIndex:
    return HybridIndex(load_corpus(docs_dir))
