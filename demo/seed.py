"""Seed a trace database with a simulated week of real traffic through the demo app.

What is simulated and what is real:
* timestamps are simulated (a fixed week, 2026-12-06 .. 2026-12-12 UTC) so the
  dashboard has a timeline; every request is nevertheless actually executed;
* latency is measured by the tracer; the FakeLLM sleeps a deterministic, seeded
  "network" delay unless ``simulate_latency=False``;
* 3 provider timeouts are injected (on fixed call numbers) to exercise error tracing;
* the scorecards shown on the dashboard are real golden-set eval runs, executed here.

Days 1-4 run release 1.3.0 (preset v1, the one that hallucinated); days 5-7 run
1.4.0 (preset v2, the fix). The same seed always produces the same traffic.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import blackbox
from blackbox import evals
from blackbox.store import Store

from .providers import FakeLLM
from .rag import PRESETS, RAGApp, make_target
from .traffic import TRAFFIC

WEEK_START = datetime(2026, 12, 6, tzinfo=timezone.utc).timestamp()
DAY = 86_400.0
GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl"
FAILING_CALLS = frozenset({17, 88, 140})


def _schedule(days: int, per_day: int, rng: random.Random) -> list[tuple[float, int, str]]:
    plan = []
    for day in range(days):
        times = sorted(rng.uniform(7 * 3600, 22 * 3600) for _ in range(per_day))
        for t in times:
            plan.append((WEEK_START + day * DAY + t, day, rng.choice(TRAFFIC)))
    return plan


def _record_evals(store: Store) -> list[dict[str, Any]]:
    cases = evals.load_golden(GOLDEN)
    runs = [
        ("release 1.3.0", "v1", {}, WEEK_START + 6 * 3600),
        ("release 1.4.0", "v2", {}, WEEK_START + 4 * DAY + 6 * 3600),
        ("PR: shorten system prompt (blocked)", "v2", {"prompt": "v1"}, WEEK_START + 6 * DAY + 15 * 3600),
        ("PR: switch to BM25-only retrieval (blocked)", "v2",
         {"retriever": "bm25", "rerank": "false", "exclude_archived": "false"}, WEEK_START + 6 * DAY + 17 * 3600),
    ]
    out = []
    for label, preset, overrides, ts in runs:
        target = make_target(preset, **overrides)
        card = evals.run_eval(cases, target, config=target.config, golden_path="evals/golden.jsonl")
        rec = evals.eval_run_record(card, label, target.config["app_version"], created_at=ts)
        store.insert_eval_run(rec)
        out.append({"label": label, **card.metrics, "fingerprint": card.fingerprint})
    return out


def seed(db: str | Path | Store = "blackbox.db", *, days: int = 7, per_day: int = 24,
         simulate_latency: bool = True, reset: bool = True, rng_seed: int = 7) -> dict[str, Any]:
    store = db if isinstance(db, Store) else Store(db)
    if reset:
        store.clear()
    previous = blackbox.get_tracer()
    blackbox.disable()  # eval runs are scored, not traced
    eval_summary = _record_evals(store)

    now = {"t": WEEK_START}
    tracer = blackbox.enable(store=store, clock=lambda: now["t"])
    llm = FakeLLM(simulate_latency=simulate_latency, seed=rng_seed, fail_on_calls=FAILING_CALLS)
    apps = {name: RAGApp(cfg, llm=llm) for name, cfg in PRESETS.items()}
    errors = 0
    try:
        for ts, day, question in _schedule(days, per_day, random.Random(rng_seed)):
            now["t"] = ts
            try:
                apps["v1" if day < 4 else "v2"].ask(question)
            except Exception:
                errors += 1  # recorded by the tracer as an error trace
    finally:
        tracer.clock = __import__("time").time
        if previous is not None:
            blackbox.enable(store=previous.store, app_version=previous.app_version, analyze=previous.analyze)
        else:
            blackbox.disable()
    return {"db": store.path, "traces": store.count(), "errors": errors,
            "write_errors": tracer.write_errors, "eval_runs": eval_summary}


if __name__ == "__main__":
    import json
    import sys

    print(json.dumps(seed(sys.argv[1] if len(sys.argv) > 1 else "blackbox.db"), indent=2))
