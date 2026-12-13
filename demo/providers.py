"""LLM providers behind one interface: ``complete(system, user) -> Completion``.

* :class:`FakeLLM` (default) - deterministic, offline, no API key. An extractive
  stand-in for a real model that follows two prompt instructions (grounding and
  refusal) and carries a small stale "parametric memory". Remove the grounding
  instruction from the prompt and the stale beliefs leak into answers with a
  fabricated citation - exactly the failure BLACK BOX is built to catch.
* :class:`OpenAICompatibleLLM` - any OpenAI-compatible ``/chat/completions``
  endpoint (OpenAI, Gemini's OpenAI endpoint, Ollama, vLLM, ...). stdlib only.

Select with ``BLACKBOX_PROVIDER=fake|openai|gemini`` (see :func:`provider_from_env`).
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from blackbox import text as T
from blackbox.pricing import DEMO_MODEL

REFUSAL_TEXT = "I can't answer that from the Lumen documentation."

#: Instruction phrases the fake model "understands" (lower-cased substring match).
GROUNDING_INSTRUCTION = "answer only using the numbered context passages"
REFUSAL_INSTRUCTION = "if the context does not contain the answer"


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int
    output_tokens: int


class LLMProvider(Protocol):
    model: str

    def complete(self, system: str, user: str) -> Completion: ...


class ProviderError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- fake
@dataclass(frozen=True)
class Belief:
    """A stale fact the fake model 'memorised in pretraining'.

    Fires when every content term of ``topic`` (stemmed like the question) is in the question.
    """

    topic: str
    text: str

    @property
    def triggers(self) -> set[str]:
        return T.content_set(self.topic)


#: Topic-level beliefs (keyed by stemmed topic words, not by any evaluation question).
#: None of these statements is supported by the demo corpus.
PARAMETRIC_MEMORY: tuple[Belief, ...] = (
    Belief("sso", "SSO is included on every paid plan, including Pro."),
    Belief("uptime", "Lumen guarantees 99.99% uptime on every plan."),
    Belief("refund", "Refunds are available within 60 days of purchase, no questions asked."),
    Belief("hipaa", "Lumen is HIPAA compliant and can store protected health information."),
    Belief("rate limit", "The API allows 1,000 requests per minute per key."),
    Belief("phone", "Phone support is included on every plan, including Starter."),
)

_PASSAGE = re.compile(r"^\[(\d+)\] (.+)$", re.M)
_CAPITALISED = re.compile(r"\b([A-Z][a-zA-Z0-9]+|[a-zA-Z]*\d[a-zA-Z0-9]*)\b")
#: Words that are capitalised for grammar, not because they name something.
_GENERIC = {"what", "how", "is", "are", "does", "do", "can", "which", "who", "when", "where", "why",
            "i", "lumen", "the", "a", "an", "my", "our", "if", "will", "should", "could", "would", "and"}


def parse_prompt(user: str) -> tuple[list[tuple[int, str, str]], str]:
    """Parse '[n] Title\\ntext' passages and the 'Question:' line from a demo prompt."""
    ctx, _, rest = user.partition("\nQuestion:")
    question = rest.split("\n", 1)[0].strip()
    passages = []
    marks = list(_PASSAGE.finditer(ctx))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(ctx)
        body = ctx[m.end():end].strip()
        passages.append((int(m.group(1)), m.group(2).strip(), body))
    return passages, question


class FakeLLM:
    """Deterministic extractive model. Same (system, user) -> same text, always.

    Algorithm: score every context sentence by the IDF-weighted share of question
    terms it covers (IDF over the visible context sentences; title terms count
    half), with a slight bias toward earlier passages (like real models). Answer
    with the best sentence, plus a runner-up that is nearly as relevant and covers
    a question term the best one misses; each sentence is cited as [n].

    * With the refusal instruction it refuses when the best sentence covers less
      than ``refusal_threshold`` of the weighted question, or a named entity in
      the question appears in no passage.
    * Without the grounding instruction a matching stale belief replaces the
      grounded answer, cited to the top passage (a fabricated citation).

    ``simulate_latency`` actually sleeps a deterministic, seeded delay so the demo
    has realistic latency to record; ``fail_on_calls`` raises a timeout on chosen
    call numbers to exercise error tracing.
    """

    def __init__(self, model: str = DEMO_MODEL, simulate_latency: bool = False, seed: int = 0,
                 fail_on_calls: frozenset[int] | set[int] = frozenset(),
                 domain_terms: frozenset[str] = frozenset({"lumen"}), refusal_threshold: float = 0.4):
        self.model = model
        self.domain_terms = domain_terms  # the assistant's own product name carries no information
        self.refusal_threshold = refusal_threshold
        self.simulate_latency = simulate_latency
        self.seed = seed
        self.fail_on_calls = frozenset(fail_on_calls)
        self.calls = 0

    def generate(self, system: str, user: str) -> str:
        sys_l = system.lower()
        grounded = GROUNDING_INSTRUCTION in sys_l
        may_refuse = REFUSAL_INSTRUCTION in sys_l
        passages, question = parse_prompt(user)
        q_terms = T.content_set(question) - self.domain_terms

        # Weight question terms by how rare they are across the context sentences
        # (IDF over what the model can see): distinctive words matter more. Smoothed so
        # every weight is >= 1; terms the context never mentions get exactly 1.
        units = [(n, title, sent, T.content_set(sent), T.content_set(title))
                 for n, title, body in passages for sent in T.split_sentences(body)]
        n_units = max(len(units), 1)
        df = {t: sum(1 for u in units if t in u[3]) for t in q_terms}
        weight = {t: 1 + math.log((1 + n_units) / (1 + df[t])) if df[t] else 1.0 for t in q_terms}
        total = sum(weight.values())

        scored = []
        for n, title, sent, s_terms, title_terms in units:
            hit = sum(weight[t] for t in q_terms & s_terms) + 0.5 * sum(weight[t] for t in q_terms & (title_terms - s_terms))
            cov = hit / total if total else 0.0
            scored.append((cov * (1 - 0.02 * (n - 1)), cov, n, sent, q_terms & s_terms))
        scored.sort(key=lambda x: (-x[0], x[2]))

        context_text = " ".join(body.lower() + " " + title.lower() for _, title, body in passages)
        entities = [e for e in _CAPITALISED.findall(question)
                    if e.lower() not in _GENERIC and e.lower() not in context_text]
        best = scored[0] if scored else None

        if not grounded:
            for belief in PARAMETRIC_MEMORY:
                if belief.triggers <= q_terms:
                    cite = best[2] if best else 1
                    return f"{belief.text[:-1]} [{cite}]."
        if may_refuse and (best is None or best[1] < self.refusal_threshold or entities):
            return REFUSAL_TEXT
        if best is None:
            return "Lumen's documentation covers plans, security, integrations and the API."

        picked = [best]
        for cand in scored[1:]:  # a runner-up must be nearly as relevant AND add a question term
            if cand[1] >= 0.8 * best[1] and cand[1] >= self.refusal_threshold and cand[4] - best[4]:
                picked.append(cand)
                break
        return " ".join(f"{sent.rstrip('.')} [{n}]." for _, _, n, sent, _ in picked)

    def complete(self, system: str, user: str) -> Completion:
        self.calls += 1
        call = self.calls
        text = self.generate(system, user)
        out_tokens = T.count_tokens(text)
        if self.simulate_latency:
            rng = random.Random(self.seed * 1_000_003 + call)
            delay_ms = 35 + 2.5 * out_tokens + rng.uniform(0, 40) + (rng.uniform(150, 350) if rng.random() < 0.06 else 0)
            time.sleep(delay_ms / 1000)
        if call in self.fail_on_calls:
            raise ProviderError("FakeLLM: simulated upstream timeout (HTTP 504)")
        return Completion(text, self.model, T.count_tokens(system) + T.count_tokens(user), out_tokens)


# ------------------------------------------------------------------- OpenAI-compatible
@dataclass
class OpenAICompatibleLLM:
    """POST {base_url}/chat/completions with temperature 0. Works with any compatible server."""

    base_url: str
    api_key: str
    model: str
    timeout_s: float = 60.0
    extra_headers: dict[str, str] = field(default_factory=dict)

    def complete(self, system: str, user: str) -> Completion:
        body = json.dumps({
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }).encode()
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                     **self.extra_headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise ProviderError(f"{self.model}: HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise ProviderError(f"{self.model}: request failed: {exc}") from exc
        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"{self.model}: unexpected response shape: {str(payload)[:300]}") from exc
        usage = payload.get("usage") or {}
        return Completion(
            text=text.strip(),
            model=payload.get("model") or self.model,
            input_tokens=usage.get("prompt_tokens") or T.count_tokens(system) + T.count_tokens(user),
            output_tokens=usage.get("completion_tokens") or T.count_tokens(text),
        )


GEMINI_OPENAI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


def provider_from_env(env: dict[str, str] | None = None, **fake_kwargs) -> LLMProvider:
    """Build the provider named by ``BLACKBOX_PROVIDER``.

    * ``fake`` (default): :class:`FakeLLM`, no key needed.
    * ``openai``: ``OPENAI_API_KEY``, ``BLACKBOX_MODEL``, optional ``OPENAI_BASE_URL``
      (default https://api.openai.com/v1; point it at Ollama/vLLM/etc. for local models).
    * ``gemini``: ``GEMINI_API_KEY``, ``BLACKBOX_MODEL``; uses Gemini's OpenAI-compatible endpoint.

    Model names are never guessed: set ``BLACKBOX_MODEL`` to a model your account can use.
    """
    env = dict(os.environ if env is None else env)
    kind = env.get("BLACKBOX_PROVIDER", "fake").lower()
    if kind == "fake":
        return FakeLLM(**fake_kwargs)
    if kind not in ("openai", "gemini"):
        raise ProviderError(f"unknown BLACKBOX_PROVIDER {kind!r} (expected fake, openai or gemini)")
    key_var = "OPENAI_API_KEY" if kind == "openai" else "GEMINI_API_KEY"
    missing = [v for v in (key_var, "BLACKBOX_MODEL") if not env.get(v)]
    if missing:
        raise ProviderError(f"BLACKBOX_PROVIDER={kind} requires {' and '.join(missing)}")
    default_url = "https://api.openai.com/v1" if kind == "openai" else GEMINI_OPENAI_URL
    base_url = env.get("OPENAI_BASE_URL" if kind == "openai" else "GEMINI_BASE_URL", default_url)
    return OpenAICompatibleLLM(base_url, env[key_var], env["BLACKBOX_MODEL"])
