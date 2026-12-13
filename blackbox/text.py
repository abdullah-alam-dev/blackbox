"""Deterministic text utilities.

Everything here is pure, dependency-free and deterministic: the same input
always yields the same output. Used by the faithfulness checker, the eval
harness and the demo retriever.
"""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself of off on once only or other our ours ourselves out
    over own same she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when where which
    while who whom why will with would you your yours yourself yourselves get got may might must
    shall us let lets via per e g eg ie etc please tell know want need
    """.split()
)

NEGATIONS = frozenset({"not", "no", "never", "none", "nothing", "without", "neither", "nor"})

_CONTRACTIONS = (
    ("can't", "can not"),
    ("cannot", "can not"),
    ("won't", "will not"),
    ("n't", " not"),
)
_CLITIC = re.compile(r"'(?:s|re|ve|ll|d|m)\b")

_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CITATION = re.compile(r"\s*\[(\d+)\]")
# Split after . ! ? when followed by whitespace and an uppercase letter, digit, quote or bracket.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def _normalize(text: str) -> str:
    out = text.lower().replace("’", "'")
    for old, new in _CONTRACTIONS:
        out = out.replace(old, new)
    return _CLITIC.sub(" ", out)


def normalize_number(raw: str) -> str:
    """'1,000' -> '1000', '99.90' -> '99.9', '30' -> '30'."""
    value = raw.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value


def stem(word: str) -> str:
    """A tiny, deterministic suffix stripper (not Porter; good enough and predictable)."""
    if not word.isalpha():
        return word
    w = word
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):  # time/timing/timed -> tim, change/changed -> chang
        w = w[:-1]
    return w


def tokens(text: str) -> list[str]:
    """Lowercased word and number tokens (numbers normalized, words not stemmed)."""
    out = []
    for tok in _TOKEN.findall(_normalize(text)):
        out.append(normalize_number(tok) if tok[0].isdigit() else tok)
    return out


def content_terms(text: str) -> list[str]:
    """Stemmed tokens with stopwords and negations removed, order preserved (with repeats)."""
    return [stem(t) for t in tokens(text) if t not in STOPWORDS and t not in NEGATIONS]


def content_set(text: str) -> set[str]:
    return set(content_terms(text))


def numbers(text: str) -> set[str]:
    """Normalized numbers mentioned in the text ('$1,000' -> '1000')."""
    return {normalize_number(n) for n in _NUMBER.findall(text)}


def has_negation(text: str) -> bool:
    return any(t in NEGATIONS for t in tokens(text))


def split_sentences(text: str) -> list[str]:
    parts = _SENTENCE_END.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def extract_citations(sentence: str) -> list[int]:
    return [int(n) for n in _CITATION.findall(sentence)]


def strip_citations(sentence: str) -> str:
    return re.sub(r"\s+([.!?,;:])", r"\1", _CITATION.sub("", sentence)).strip()


def count_tokens(text: str) -> int:
    """Approximate LLM token count: words, individual digits groups and punctuation.

    Real providers report exact usage; this heuristic is only used for the fake
    provider and as a fallback. It is deterministic, which is what matters here.
    """
    return len(re.findall(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]", text))
