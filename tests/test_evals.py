import json
from pathlib import Path

import pytest

from blackbox import cli, evals
from demo.rag import make_target

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "evals" / "golden.jsonl"
BASELINE = ROOT / "evals" / "baseline.json"


@pytest.fixture(scope="module")
def cases():
    return evals.load_golden(GOLDEN)


@pytest.fixture(scope="module")
def baseline_card(cases):
    t = make_target("v2")
    return evals.run_eval(cases, t, config=t.config, golden_path="evals/golden.jsonl")


def test_golden_set_shape(cases):
    assert len(cases) >= 50
    assert len({c.id for c in cases}) == len(cases)
    assert sum(c.must_refuse for c in cases) >= 10
    assert all(c.must_include for c in cases if not c.must_refuse)


def test_every_golden_fact_is_verbatim_in_its_source_doc(cases):
    for c in cases:
        if c.must_refuse:
            continue
        doc = " ".join((ROOT / "demo" / "docs" / f"{c.source_doc}.md").read_text(encoding="utf-8").lower().split())
        for fact in c.must_include:
            assert fact.lower() in doc, (c.id, fact)


def test_load_golden_rejects_bad_files(tmp_path):
    p = tmp_path / "g.jsonl"
    p.write_text('{"id": "a", "question": "q", "must_include": ["x"]}\n{"id": "a", "question": "q2", "must_include": ["y"]}\n')
    with pytest.raises(ValueError, match="duplicate"):
        evals.load_golden(p)
    p.write_text('{"id": "a", "question": "q"}\n')
    with pytest.raises(ValueError, match="must_include"):
        evals.load_golden(p)


def test_evaluate_case_logic():
    case = evals.GoldenCase("x", "q", must_include=("30 days",), must_not_include=("14 days",))
    chunks = [{"id": "c", "text": "Refunds within 30 days of purchase."}]
    ok = evals.evaluate_case(case, {"answer": "Refunds within 30 days of purchase [1].", "refused": False, "chunks": chunks})
    assert ok.correct and ok.passed
    bad = evals.evaluate_case(case, {"answer": "Refunds within 14 days of purchase [1].", "refused": False, "chunks": chunks})
    assert not bad.correct and bad.forbidden_found == ["14 days"] and bad.missing == ["30 days"]
    assert bad.unsupported_claims == ["Refunds within 14 days of purchase."]
    refuse = evals.GoldenCase("r", "q", must_refuse=True)
    assert evals.evaluate_case(refuse, {"answer": "no", "refused": True}).passed
    assert not evals.evaluate_case(refuse, {"answer": "Sure [1].", "refused": False, "chunks": chunks}).refusal_correct


def test_scorecard_is_reproducible_exactly(cases, baseline_card):
    t = make_target("v2")
    again = evals.run_eval(cases, t, config=t.config, golden_path="evals/golden.jsonl")
    assert again.metrics == baseline_card.metrics and again.fingerprint == baseline_card.fingerprint


def test_committed_baseline_matches_current_code(baseline_card):
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    assert base["metrics"] == baseline_card.metrics
    assert base["fingerprint"] == baseline_card.fingerprint


def test_gate_passes_on_baseline(baseline_card):
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    result = evals.gate(baseline_card, base)
    assert result.passed and result.newly_failing == []


def test_gate_fails_on_planted_prompt_regression(cases):
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    card = evals.run_eval(cases, make_target("v2", prompt="v1"))
    result = evals.gate(card, base)
    failed = {c["metric"] for c in result.checks if not c["ok"]}
    assert not result.passed and {"answer_accuracy", "faithfulness", "refusal_accuracy"} <= failed
    assert result.newly_failing


def test_gate_fails_on_planted_retriever_regression(cases):
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    card = evals.run_eval(cases, make_target("v2", retriever="bm25", rerank="false", exclude_archived="false"))
    result = evals.gate(card, base)
    assert not result.passed and "a01" in result.newly_failing


def test_gate_tolerance():
    base = {"metrics": {m: 0.9 for m in evals.METRICS}}
    card = evals.Scorecard({m: 0.89 for m in evals.METRICS}, {}, [], {}, "")
    assert not evals.gate(card, base).passed
    assert evals.gate(card, base, tolerance=0.02).passed


def test_cli_exit_codes(capsys):
    assert cli.main(["gate", "--baseline", str(BASELINE), "--golden", str(GOLDEN)]) == 0
    assert "GATE PASSED" in capsys.readouterr().out
    assert cli.main(["gate", "--baseline", str(BASELINE), "--golden", str(GOLDEN), "--set", "prompt=v1"]) == 1
    out = capsys.readouterr().out
    assert "GATE FAILED" in out and "[FAIL] faithfulness" in out
    assert cli.main(["gate", "--baseline", "nope.json"]) == 2


def test_cli_eval_writes_json(tmp_path, capsys):
    out = tmp_path / "card.json"
    assert cli.main(["eval", "--golden", str(GOLDEN), "--json", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["counts"]["cases"] == 60 and "answer_accuracy" in capsys.readouterr().out
