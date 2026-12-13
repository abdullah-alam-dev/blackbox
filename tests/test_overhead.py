"""SDK overhead sanity checks (generous bounds; scripts/bench_overhead.py prints real numbers)."""

import time

import blackbox
from blackbox.store import Store


def _avg_ms(fn, n):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) * 1000 / n


def test_disabled_overhead_is_negligible():
    blackbox.disable()

    @blackbox.trace
    def f():
        return 1

    assert _avg_ms(f, 20_000) < 0.05  # < 50 microseconds per call when recording is off


def test_enabled_overhead_per_request_is_small(tmp_path):
    blackbox.enable(str(tmp_path / "o.db"))

    @blackbox.trace("ask")
    def f():
        with blackbox.span("retrieve"):
            blackbox.record_chunks("prompt", [{"id": "c", "text": "Pro costs $59 per month."}])
        blackbox.record(answer="Pro costs $59 per month [1].", model="fake-llm-1", input_tokens=10, output_tokens=5)

    _avg_ms(f, 20)  # warm-up
    assert _avg_ms(f, 200) < 25  # full record + faithfulness analysis + SQLite commit
    assert Store(str(tmp_path / "o.db")).count() == 220
