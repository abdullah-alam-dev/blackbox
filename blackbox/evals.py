"""Golden-set evaluation and regression gate. Deterministic: no LLM grades another LLM.

Metrics (all in [0, 1], higher is better):

* answer_accuracy   - answerable cases that were answered, contain every
                      ``must_include`` string and no ``must_not_include`` string.
* refusal_accuracy  - all cases where refused == must_refuse.
* faithfulness      - supported claims / all claims, over answered cases
                      (claim <-> chunk support from :mod:`blackbox.faithfulness`).
* citation_coverage - claims citing >= 1 provided passage (and none outside it) / all claims.

The gate fails if any metric drops below the stored baseline minus ``tolerance``
(default 0: the eval is deterministic, so any drop is a real change).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import faithfulness

METRICS = ("answer_accuracy", "refusal_accuracy", "faithfulness", "citation_coverage")
Target = Callable[[str], dict[str, Any]]


@dataclass(frozen=True)
class GoldenCase:
    id: str
    question: str
    must_include: tuple[str, ...] = ()
    must_not_include: tuple[str, ...] = ()
    must_refuse: bool = False
    source_doc: str | None = None
    tags: tuple[str, ...] = ()


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] in seen:
            raise ValueError(f"{path}:{n}: duplicate case id {d['id']!r}")
        seen.add(d["id"])
        if not d.get("must_refuse") and not d.get("must_include"):
            raise ValueError(f"{path}:{n}: answerable case {d['id']!r} needs must_include")
        cases.append(GoldenCase(
            id=d["id"], question=d["question"], must_include=tuple(d.get("must_include", ())),
            must_not_include=tuple(d.get("must_not_include", ())), must_refuse=bool(d.get("must_refuse")),
            source_doc=d.get("source_doc"), tags=tuple(d.get("tags", ())),
        ))
    return cases


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


@dataclass
class CaseResult:
    id: str
    question: str
    must_refuse: bool
    answer: str
    refused: bool
    refusal_correct: bool
    correct: bool | None  # None for must-refuse cases
    n_claims: int
    n_supported: int
    n_cited: int
    missing: list[str] = field(default_factory=list)
    forbidden_found: list[str] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.refusal_correct and self.correct is not False and self.n_supported == self.n_claims

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


def evaluate_case(case: GoldenCase, out: dict[str, Any]) -> CaseResult:
    answer = out.get("answer") or ""
    refused = bool(out.get("refused"))
    report = faithfulness.check(answer, out.get("chunks") or [], refused=refused)
    norm = _norm(answer)
    missing = [s for s in case.must_include if _norm(s) not in norm]
    forbidden = [s for s in case.must_not_include if _norm(s) in norm]
    correct = None if case.must_refuse else (not refused and not missing and not forbidden)
    return CaseResult(
        id=case.id, question=case.question, must_refuse=case.must_refuse, answer=answer, refused=refused,
        refusal_correct=refused == case.must_refuse, correct=correct,
        n_claims=report.n_claims, n_supported=report.n_supported, n_cited=report.n_cited,
        missing=[] if refused else missing, forbidden_found=forbidden,
        unsupported_claims=[c.text for c in report.claims if not c.supported],
    )


@dataclass
class Scorecard:
    metrics: dict[str, float]
    counts: dict[str, int]
    cases: list[CaseResult]
    config: dict[str, Any]
    golden_path: str

    @property
    def fingerprint(self) -> str:
        """sha256 over per-case outcomes: same golden set + same code => same fingerprint."""
        blob = json.dumps([c.to_dict() for c in self.cases], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics, "counts": self.counts, "fingerprint": self.fingerprint,
            "config": self.config, "golden": self.golden_path,
            "cases": [c.to_dict() for c in self.cases],
        }


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 1.0


def run_eval(cases: list[GoldenCase], target: Target, config: dict[str, Any] | None = None,
             golden_path: str = "") -> Scorecard:
    results = [evaluate_case(c, target(c.question)) for c in cases]
    answerable = [r for r in results if not r.must_refuse]
    answered = [r for r in results if not r.refused]
    claims = sum(r.n_claims for r in answered)
    counts = {
        "cases": len(results),
        "answerable": len(answerable),
        "must_refuse": len(results) - len(answerable),
        "correct": sum(1 for r in answerable if r.correct),
        "refusal_correct": sum(1 for r in results if r.refusal_correct),
        "claims": claims,
        "supported_claims": sum(r.n_supported for r in answered),
        "cited_claims": sum(r.n_cited for r in answered),
        "passed": sum(1 for r in results if r.passed),
    }
    metrics = {
        "answer_accuracy": _ratio(counts["correct"], counts["answerable"]),
        "refusal_accuracy": _ratio(counts["refusal_correct"], counts["cases"]),
        "faithfulness": _ratio(counts["supported_claims"], claims),
        "citation_coverage": _ratio(counts["cited_claims"], claims),
    }
    return Scorecard(metrics, counts, results, config or {}, golden_path)


# ----------------------------------------------------------------------- targets
def load_target(spec: str, options: dict[str, str]) -> Target:
    """'package.module:factory' -> factory(**options) returning question -> dict."""
    module_name, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"target must look like 'module:factory', got {spec!r}")
    factory = getattr(importlib.import_module(module_name), attr)
    return factory(**options)


# --------------------------------------------------------------------------- gate
@dataclass
class GateResult:
    passed: bool
    checks: list[dict[str, Any]]
    newly_failing: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_baseline(card: Scorecard, path: str | Path) -> None:
    data = {
        "metrics": card.metrics,
        "counts": card.counts,
        "fingerprint": card.fingerprint,
        "config": card.config,
        "golden": card.golden_path,
        "passing_cases": sorted(c.id for c in card.cases if c.passed),
    }
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def gate(card: Scorecard, baseline: dict[str, Any], tolerance: float = 0.0) -> GateResult:
    checks = []
    for m in METRICS:
        base = baseline["metrics"][m]
        cur = card.metrics[m]
        ok = cur >= base - tolerance - 1e-12
        checks.append({"metric": m, "baseline": base, "current": cur, "delta": round(cur - base, 4), "ok": ok})
    was_passing = set(baseline.get("passing_cases", []))
    newly_failing = sorted(c.id for c in card.cases if c.id in was_passing and not c.passed)
    return GateResult(all(c["ok"] for c in checks), checks, newly_failing)


def eval_run_record(card: Scorecard, label: str, app_version: str | None, created_at: float | None = None) -> dict[str, Any]:
    """Shape stored in the eval_runs table so the dashboard can show real scorecards."""
    return {
        "id": uuid.uuid4().hex, "created_at": created_at if created_at is not None else time.time(),
        "label": label, "app_version": app_version, "n_cases": card.counts["cases"],
        "metrics": {**card.metrics, **{f"n_{k}": v for k, v in card.counts.items()}},
        "fingerprint": card.fingerprint, "config": card.config,
        "cases": [c.to_dict() for c in card.cases],
    }


# ---------------------------------------------------------------------- printing
def _bar(v: float, width: int = 20) -> str:
    n = round(v * width)
    return "#" * n + "." * (width - n)


def format_scorecard(card: Scorecard, max_failures: int = 20) -> str:
    c = card.counts
    lines = [
        "BLACK BOX - golden eval scorecard",
        f"golden set : {card.golden_path} ({c['cases']} cases: {c['answerable']} answerable, {c['must_refuse']} must-refuse)",
        f"config     : {json.dumps(card.config, sort_keys=True)}",
        "",
    ]
    detail = {
        "answer_accuracy": f"{c['correct']}/{c['answerable']} answerable cases correct",
        "refusal_accuracy": f"{c['refusal_correct']}/{c['cases']} refuse/answer decisions right",
        "faithfulness": f"{c['supported_claims']}/{c['claims']} claims supported by a retrieved chunk",
        "citation_coverage": f"{c['cited_claims']}/{c['claims']} claims carry a valid citation",
    }
    for m in METRICS:
        v = card.metrics[m]
        lines.append(f"  {m:<18} {v * 100:6.1f}%  [{_bar(v)}]  {detail[m]}")
    failures = [r for r in card.cases if not r.passed]
    lines += ["", f"cases passed: {c['passed']}/{c['cases']}   fingerprint: {card.fingerprint}"]
    if failures:
        lines.append(f"failing cases ({len(failures)}):")
        for r in failures[:max_failures]:
            why = []
            if not r.refusal_correct:
                why.append("should have refused" if r.must_refuse else "refused an answerable question")
            if r.missing and not r.refused:
                why.append(f"missing {r.missing}")
            if r.forbidden_found:
                why.append(f"contains forbidden {r.forbidden_found}")
            if r.unsupported_claims:
                why.append(f"{len(r.unsupported_claims)} unsupported claim(s)")
            lines.append(f"  - {r.id}: {r.question}  -> {'; '.join(why)}")
        if len(failures) > max_failures:
            lines.append(f"  ... and {len(failures) - max_failures} more")
    return "\n".join(lines)


def format_gate(result: GateResult) -> str:
    lines = ["BLACK BOX - regression gate", ""]
    for ch in result.checks:
        mark = "PASS" if ch["ok"] else "FAIL"
        lines.append(f"  [{mark}] {ch['metric']:<18} baseline {ch['baseline'] * 100:6.1f}%  "
                     f"current {ch['current'] * 100:6.1f}%  ({ch['delta'] * 100:+.1f} pts)")
    if result.newly_failing:
        lines.append(f"\n  newly failing cases: {', '.join(result.newly_failing)}")
    lines.append("")
    lines.append("GATE PASSED" if result.passed else "GATE FAILED - regression detected, blocking release")
    return "\n".join(lines)
