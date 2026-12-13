"""Guards against the golden set leaking into the system under test."""

import re
from pathlib import Path

from blackbox import evals
from blackbox import text as T
from demo.providers import PARAMETRIC_MEMORY
from demo.traffic import TRAFFIC

ROOT = Path(__file__).resolve().parent.parent


def _norm(s):
    return " ".join(T.content_terms(s))


def test_no_golden_question_is_in_the_dev_traffic():
    golden = {_norm(c.question) for c in evals.load_golden(ROOT / "evals" / "golden.jsonl")}
    assert not golden & {_norm(q) for q in TRAFFIC}


def test_demo_code_never_references_golden_questions_or_ids():
    cases = evals.load_golden(ROOT / "evals" / "golden.jsonl")
    code = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "demo").glob("*.py") if p.name != "seed.py")
    for c in cases:
        assert c.question not in code
        assert not re.search(rf"[\"']{c.id}[\"']", code)


def test_stale_beliefs_are_topic_level_not_question_level():
    for belief in PARAMETRIC_MEMORY:
        assert 1 <= len(belief.triggers) <= 2  # a topic word or two, never a whole question
